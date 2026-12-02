"""Apply the simulated window's selection rule to the matching GPU replay logs."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from sglang.srt.debug_utils.schedule_simulator.policy_selection import (
    select_window_policy,
)
from sglang.srt.debug_utils.schedule_simulator.ttft import (
    RequestResult,
    WindowComparison,
    _window_metrics,
    load_trace,
)


def measured_metrics(cohort, path, start, end):
    results = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            arrival = row["scheduled_ms"]
            if start <= arrival < end:
                rid = row["rid"]
                if rid in results:
                    raise ValueError(f"{path}: duplicate request {rid}")
                # Shift client-relative durations to the planned arrival timebase.
                results[rid] = RequestResult(
                    rid=rid,
                    arrival_ms=arrival,
                    cached_tokens=0,
                    first_token_ms=arrival + row["ttft_s"] * 1000,
                    finished_ms=arrival + row["e2e_s"] * 1000,
                    output_tokens=row["output_tokens"],
                )
    return _window_metrics(cohort, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("simulation", type=Path, help="CLI output with --select-policy")
    parser.add_argument(
        "--arm",
        nargs=2,
        action="append",
        required=True,
        metavar=("POLICY", "GPU_JSONL"),
    )
    args = parser.parse_args()
    sim = json.loads(args.simulation.read_text())
    start, end = sim["start_ms"], sim["end_ms"]
    cohort = {r.rid: r for r in load_trace(args.trace) if start <= r.arrival_ms < end}
    if len(cohort) != sim["arrival_count"]:
        raise ValueError("Trace and simulated window have different arrival counts")
    metrics = {
        name: measured_metrics(cohort, Path(path), start, end)
        for name, path in args.arm
    }
    measured = WindowComparison(
        start_ms=start,
        end_ms=end,
        arrival_count=len(cohort),
        history_policy=sim["history_policy"],
        baseline_policy=sim["baseline_policy"],
        current_policy=sim["current_policy"],
        candidate_policies=tuple(sim["candidate_policies"]),
        by_policy=metrics,
        input_token_bounds=tuple(sim["input_token_bounds"]),
    )
    decision = select_window_policy(
        measured, min_gain_pct=sim["decision"]["min_gain_pct"]
    )
    simulated = sim["decision"]
    outcomes = {}
    for name in dict.fromkeys(measured.candidate_policies):
        if name == measured.current_policy:
            continue
        predicted = simulated["candidates"][name]["reason"] == "eligible"
        observed = decision.candidates[name].reason == "eligible"
        if predicted == observed:
            outcomes[name] = "correct_accept" if predicted else "correct_reject"
        else:
            outcomes[name] = "false_accept" if predicted else "false_reject"
    print(
        json.dumps(
            {
                **asdict(measured),
                "decision": asdict(decision),
                "selected_policy_matches": decision.selected_policy
                == simulated["selected_policy"],
                "eligibility_check": outcomes,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
