"""Validate every replayed ID and output length before computing window and drained metrics."""

import argparse
import json
import math
import re
from bisect import bisect_right
from pathlib import Path
from statistics import mean

from traces import DURATION, sha, write


def quantile(values, p):
    return sorted_quantile(sorted(values), p)


def sorted_quantile(values, p):
    pos = p * (len(values) - 1)
    low = int(pos)
    return values[low] + (pos - low) * (values[math.ceil(pos)] - values[low])


def load_lines(path):
    return [json.loads(line) for line in path.open()]


def score(folder, root):
    launch = json.loads((folder / "launch.json").read_text())
    trace = root / "traces" / launch["trace"]["trace"]
    assert sha(trace) == launch["trace"]["sha256"]
    expected = {
        r["rid"]: (
            r["timestamp"],
            len(r["input_ids"]),
            r["output_length"],
            r["max_new_tokens"],
        )
        for r in load_lines(trace)
    }
    rows = load_lines(folder / "requests.jsonl")
    if (
        (folder / "failure.json").exists()
        or not (folder / "client.json").exists()
        or len(rows) != len(expected)
    ):
        raise ValueError(f"{folder.name}: incomplete run")
    if {r["rid"] for r in rows} != expected.keys() or any(
        not r["success"] for r in rows
    ):
        raise ValueError(f"{folder.name}: missing or failed requests")
    ratios, full_ratios, ttft, tpot, gaps, near_long, other = [], [], [], [], [], [], []
    missed = 0
    rname = launch["trace"]["regime"]
    long_arrivals = sorted(r["start"] for r in rows if r["input_length"] >= 8192)
    for r in rows:
        assert r["rid"] == r["server_id"]
        assert (
            r["timestamp"],
            r["input_length"],
            r["output_tokens"],
            r["budget"],
        ) == expected[r["rid"]]
        t = r["first"] - r["start"]
        assert t >= 0 and len(r["token_times"]) == r["output_tokens"]
        d = 1 + r["input_length"] / 20000
        ttft.append(1000 * t)
        full_ratios.append(t / d)
        # Window closes relative to the open-loop trace clock. Network dispatch is measured.
        ratios.append(max(0, min(r["first"], DURATION) - r["start"]) / d)
        missed += int(r["first"] > DURATION)
        tpot.append(1000 * (r["last"] - r["first"]) / (r["output_tokens"] - 1))
        for a, b in zip(r["token_times"], r["token_times"][1:]):
            gap = 1000 * (b - a)
            gaps.append(gap)
            if rname == "D" and r["input_length"] < 8192:
                j = bisect_right(long_arrivals, b)
                (near_long if j and a < long_arrivals[j - 1] + 0.5 else other).append(
                    gap
                )
    tele = load_lines(folder / "telemetry.jsonl")
    good = [s for s in tele if "error" not in s]
    assert len(good) > 0 and all(
        key in s
        for key in (
            "token_usage",
            "kv_evictable_tokens",
            "num_running_reqs",
            "num_queue_reqs",
        )
        for s in good
    )
    g = [s for s in good if s["t"] <= DURATION]
    if len(g) < DURATION or max(b["t"] - a["t"] for a, b in zip(g, g[1:])) > 5:
        raise ValueError("insufficient telemetry coverage")
    log = (folder / "server.log").read_text(errors="replace")
    rounds = [
        int(n)
        for n in re.findall(
            r"KV cache pool is full\. Retract requests\. #retracted_reqs: (\d+)", log
        )
    ]
    counter = max(s.get("num_retracted_requests_total", 0) for s in good)
    end = max(r["end"] for r in rows)
    hot = [r for r in rows if r["prefix_group"] is not None]
    hits = sum(r["cached"] for r in rows)
    total = sum(r["input_length"] for r in rows)
    gaps.sort()

    def jp(xs, p):
        return mean(x**p for x in xs) ** (1 / p)

    result = dict(
        regime=rname,
        config=launch["config"],
        gpu=launch["gpu"],
        kv=launch["kv"],
        sha256=launch["trace"]["sha256"],
        n=len(rows),
        J2=jp(ratios, 2),
        J3=jp(ratios, 3),
        drained_J2=jp(full_ratios, 2),
        drained_J3=jp(full_ratios, 3),
        censored=missed,
        ttft_mean=mean(ttft),
        ttft_max=max(ttft),
        tpot_mean=mean(tpot),
        tpot_p95=quantile(tpot, 0.95),
        itl_p95=sorted_quantile(gaps, 0.95),
        itl_p99=sorted_quantile(gaps, 0.99),
        itl_max=gaps[-1],
        elapsed=end,
        drain_after_window=max(0, end - DURATION),
        drain_after_last=end - max(r["timestamp"] / 1000 for r in rows),
        throughput=sum(r["output_tokens"] for r in rows) / end,
        dispatch_p99=quantile([1000 * r["start"] - r["timestamp"] for r in rows], 0.99),
        cache_hit=hits / total,
        hot_prefix_hit=(
            mean(min(r["cached"], 8192) / 8192 for r in hot) if hot else None
        ),
        retract_rounds=len(rounds),
        retract=sum(rounds),
        retract_prom=counter,
        near_itl_p99=quantile(near_long, 0.99) if near_long else None,
        other_itl_p99=quantile(other, 0.99) if other else None,
        near_itl_p95=quantile(near_long, 0.95) if near_long else None,
        other_itl_p95=quantile(other, 0.95) if other else None,
        load_samples=len(g),
        telemetry_errors=len(tele) - len(good),
    )
    if counter != sum(rounds):
        raise ValueError(f"log retract {sum(rounds)} vs counter {counter}")
    for label, p in (("ttft_p50", 0.5), ("ttft_p95", 0.95), ("ttft_p99", 0.99)):
        result[label] = quantile(ttft, p)
    for label, key in (
        ("kv_usage", "token_usage"),
        ("evictable", "kv_evictable_tokens"),
        ("running", "num_running_reqs"),
        ("waiting", "num_queue_reqs"),
    ):
        xs = [s[key] for s in g]
        result.update(
            {
                label: mean(xs),
                label + "_peak": max(xs),
                label + "_p95": quantile(xs, 0.95),
            }
        )
    write(folder / "metrics.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run")
    args = p.parse_args()
    print(json.dumps(score(args.root / args.run, args.root), indent=2))
