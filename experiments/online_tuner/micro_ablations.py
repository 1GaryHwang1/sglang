"""Matched, single-candidate GPU trials using the production controller's trial path."""

import fcntl
import json
from concurrent.futures import ThreadPoolExecutor
from math import hypot
from pathlib import Path

from experiments.coupled_motivation.traces import sha, write
from .agent import DEFAULT
from .baselines import proposal
from .benchmark_static import CONFIGS, score_run, trace_rows
from .controller import Controller
from .eval_report import rows
from .eval_suite import (
    DATA,
    archive,
    complete,
    frozen,
    require_space,
    runtime_digest,
    seal,
)
from .observation import shift
from .server import Server
from .traffic import Traffic

ROOT = DATA / "micro-ablations-v1"
# Relative to slice start, inject at t=120; the two boundaries fall at t=150.
CASES = {
    "watchdog": (
        720,
        CONFIGS["hrrn"],
        CONFIGS["hrrn"]
        | dict(
            chunked_prefill_size=2048, max_prefill_tokens=4096, enable_mixed_chunk=False
        ),
    ),
    "drift_gate_bc": (
        1290,
        CONFIGS["hrrn"] | dict(chunked_prefill_size=2048),
        DEFAULT | dict(schedule_policy="hrrn"),
    ),
    "drift_gate_cd": (
        2010,
        CONFIGS["hrrn"],
        DEFAULT | dict(max_prefill_tokens=4096, max_running_requests=32),
    ),
}


class FixedAgent:
    mode = "fixed"

    def __init__(self, candidate):
        self.candidate = candidate

    def propose_online(self, context, check_engine):
        check_engine()
        return proposal(self.candidate, "Scheduled single-candidate comparison")


class SingleTrial(Controller):
    def propose(self, base, reflection):
        if reflection:
            return None, None
        return super().propose(base, reflection)


def make_slice(trace, case):
    directory = ROOT / "slices" / case
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "trace.jsonl"
    start = CASES[case][0]
    n = 0
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as out:
        for row in trace_rows(trace):
            if start * 1000 <= row["timestamp"] < (start + 360) * 1000:
                row["timestamp"] -= start * 1000
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
                n += 1
    tmp.replace(path)
    info = dict(
        trace=path.name,
        source=str(trace),
        source_sha256=sha(trace),
        sha256=sha(path),
        source_seconds=[start, start + 360],
        seconds=360,
        requests=n,
    )
    write(directory / "manifest.json", info)
    return path, info


def measure(io, a, b):
    view = io.view(((a, b),))
    return dict(
        start=a,
        end=b,
        **{
            k: view["e"][k]
            for k in (
                "arrivals",
                "itl_p99",
                "ttft_p99",
                "ttft_max",
                "waiting_peak",
                "j2",
            )
        },
    )


def replay(case, enabled, gpu, trace, meta):
    base, candidate = CASES[case][1:]
    path = ROOT / (case + ("_on" if enabled else "_off"))
    spec = dict(
        method="fixed",
        case=case,
        enabled=enabled,
        gpu=gpu,
        base=base,
        candidate=candidate,
        seconds=360,
        planned=meta["requests"],
        max_workers=900,
        slo_ms=120,
        trace_sha256=meta["sha256"],
        source_sha256=meta["source_sha256"],
        source_seconds=meta["source_seconds"],
        runtime_sha256=runtime_digest(),
        experiment_sha256=sha(Path(__file__)),
    )
    if complete(path, spec):
        return
    require_space()
    archive(path)
    path.mkdir()
    (path / "trace.jsonl").symlink_to(trace)
    write(path / "run.json", spec)
    server = Server(path, gpu, 32180 + gpu)
    io = Traffic(server, path, 120, 360, request_timeout=660, max_workers=900)
    is_watchdog = case == "watchdog"
    ctl = SingleTrial(
        io,
        FixedAgent(candidate),
        base,
        path,
        watchdog=is_watchdog and enabled,
        drift_gate=is_watchdog or enabled,
    )
    try:
        server.start()
        ack = server.switch(base)
        io.start(trace)
        try:
            ctl.log("initial", config=base, response=ack)
            io.wait(120)
            anchor = io.view(((0, 120),), 120)["phi"]
            ctl.anchor = anchor
            ctl.episode(((15, 120),), "fixed_injection")
            final_native = ctl.current
            if is_watchdog and ctl.current != base:
                ctl.switch(base, "protocol_restore")
            io.wait(360)
        except BaseException:
            io.stop.set()
            raise
        finally:
            io.finish()
        result = score_run(io, trace, spec)
        events = rows(path / "events.jsonl")
        windows = rows(path / "windows.jsonl")
        (history,) = ctl.history.rows
        injection = next(e["ack"] for e in events if e.get("reason") == "New1")
        rollback = next(
            (
                e["ack"]
                for e in events
                if e["event"] == "switch"
                and e["ack"] > injection
                and e["config"] == base
            ),
            None,
        )
        verdict = next(e for e in events if e["event"] == "trial_result")
        result.update(
            verdict=history["verdict"],
            accepted=history["accepted"],
            after_breaches=history["after_breaches"],
            anchor_before=anchor,
            anchor_after=ctl.anchor,
            anchor_changed=tuple(ctl.anchor) != tuple(anchor),
            native_end_config=final_native,
            injection=injection,
            returned_to_base=rollback,
            trial_result_t=verdict["t"],
            windows=dict(
                baseline=measure(io, 0, 120),
                common_trial=measure(io, 120, 240),
                common_followup=measure(io, 240, 360),
            ),
        )
        if is_watchdog:
            result["windows"]["exposure"] = measure(io, injection, rollback)
            result["windows"]["recovery"] = measure(
                io, rollback, min(360, rollback + 60)
            )
        else:
            scored = [
                next(w for w in windows if w["label"] == label)
                for label in ("baseline", "trial")
            ]
            result["verify_norm"] = hypot(*shift(*(w["phi"] for w in scored)))
            result["history_phi"] = history["W_6d"]
    except BaseException as exc:
        write(
            path / "failure.json",
            dict(error=repr(exc), completed=io.success, failed=io.failed),
        )
        raise
    finally:
        server.stop()
    seal(path, spec, result)
    # Fixed-agent diagnostics are also required to reproduce the verdict.
    from .eval_suite import read

    marker = read(path / "complete.json")
    marker["hashes"].update(
        {
            f: sha(path / f)
            for f in (
                "history.jsonl",
                "windows.jsonl",
                "agent.jsonl",
                "blacklist.jsonl",
            )
        }
    )
    write(path / "complete.json", marker)
    print(
        f"{path.name}: {result['n']} requests, {history['verdict']}, {history['accepted']}",
        flush=True,
    )


def lane(gpu, cases, slices):
    with (DATA / f".online-tuner-gpu{gpu}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for case in cases:
            for enabled in (True, False):
                replay(case, enabled, gpu, *slices[case])


def main():
    require_space()
    ROOT.mkdir(exist_ok=True)
    trace, _ = frozen("suite1_diurnal")
    slices = {case: make_slice(trace, case) for case in CASES}
    with ThreadPoolExecutor(2) as pool:
        tasks = [
            pool.submit(lane, 0, ("watchdog",), slices),
            pool.submit(lane, 1, ("drift_gate_bc", "drift_gate_cd"), slices),
        ]
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
