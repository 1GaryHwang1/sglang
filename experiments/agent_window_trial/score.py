"""Verify both replay logs against the trace and score the held-out arrivals."""

import argparse
import json
import statistics
from pathlib import Path


def metrics(rows):
    ttft = [row["ttft_s"] for row in rows]
    q = statistics.quantiles(ttft, n=100, method="inclusive")
    misses = sum(t > 5 for t in ttft)
    lag = [(row["start_s"] - row["scheduled_ms"] / 1000) * 1000 for row in rows]
    return {
        "n": len(rows), "mean_s": statistics.mean(ttft), "p95_s": q[94],
        "p99_s": q[98], "max_s": max(ttft), "misses": misses,
        "miss_rate": misses / len(rows), "mean_e2e_s": statistics.mean(r["e2e_s"] for r in rows),
        "dispatch_lag_p99_ms": statistics.quantiles(lag, n=100, method="inclusive")[98],
    }


def score(trace, control, candidate):
    with trace.open() as stream:
        expected = {}
        for line in stream:
            row = json.loads(line)
            if row["timestamp"] < 600000:
                expected[row["rid"]] = row["timestamp"], row["output_length"]
    result = {}
    for arm, path in (("control", control), ("candidate", candidate)):
        with path.open() as stream:
            rows = [json.loads(line) for line in stream]
        recorded = {r["rid"]: (r["scheduled_ms"], r["output_tokens"]) for r in rows}
        if len(rows) != len(expected) or recorded != expected:
            raise ValueError(f"{arm}: incomplete or mismatched request log")
        result[arm] = {
            "before": metrics([r for r in rows if r["scheduled_ms"] < 300000]),
            "after": metrics([r for r in rows if r["scheduled_ms"] >= 300000]),
        }
    base = result["control"]["after"]
    trial = result["candidate"]["after"]
    base_ok = base["misses"] * 100 <= base["n"]
    trial_ok = trial["misses"] * 100 <= trial["n"]
    if trial_ok != base_ok:
        win = trial_ok
    elif trial_ok:
        win = trial["mean_s"] <= 0.95 * base["mean_s"]
    else:
        win = (base["misses"] - trial["misses"]) * 100 >= base["n"]
    result["candidate_wins"] = win
    result["mean_ttft_reduction_pct"] = 100 * (1 - trial["mean_s"] / base["mean_s"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("trace", "control", "candidate"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.trace, args.control, args.candidate), indent=2))
