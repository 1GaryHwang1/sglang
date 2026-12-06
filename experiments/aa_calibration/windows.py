"""Verify the continuous stream and compute window-level sufficient statistics."""

import argparse
import csv
import json
import math
from bisect import bisect_left
from collections import Counter, deque
from pathlib import Path
from statistics import fmean, pstdev

from prepare import BURN, DURATION, WARM, WIDTHS, starts
from traces import sha, write


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def quantile(sorted_values, q):
    pos = (len(sorted_values) - 1) * q
    low, high = math.floor(pos), math.ceil(pos)
    return sorted_values[low] + (pos - low) * (sorted_values[high] - sorted_values[low])


def percentiles(values, qs=(0.5, 0.9, 0.95, 1)):
    values = sorted(values)
    return [quantile(values, q) for q in qs]


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: (
                        json.dumps(v, separators=(",", ":"))
                        if isinstance(v, (list, dict))
                        else v
                    )
                    for k, v in row.items()
                }
            )


def load_requests(root, regime, info):
    records = {}
    for r in rows(root / regime / "requests.jsonl"):
        rid = r["rid"]
        assert r["success"] and r["server_id"] == rid and rid not in records, r
        assert (
            len(r["token_times"]) == r["output_tokens"]
            and r["finish_reason"]["type"] == "length"
        ), rid
        records[rid] = r
    trace = root / "traces" / info["trace"]
    assert sha(trace) == info["sha256"]
    seen, groups, roots = set(), {}, set()
    for i, row in enumerate(rows(trace)):
        rid = row["rid"]
        assert rid not in seen
        seen.add(rid)
        r = records[rid]
        ids, group = row["input_ids"], row["prefix_group"]
        assert r["prefix_group"] == group and r["timestamp"] == row["timestamp"]
        assert len(ids) == r["input_length"] == row["input_length"]
        assert (
            r["output_tokens"] == row["output_length"]
            and r["budget"] == row["max_new_tokens"]
        )
        # Every cold root and every first token following a shared group path is unique.
        split = 0 if group is None else 8192
        assert ids[split] == 20000 + i
        if group is not None:
            prefix = ids[:split]
            assert prefix[0] == 100 + group and prefix == groups.setdefault(
                group, prefix
            )
            roots.add(prefix[0])
    assert roots.isdisjoint(range(20000, 20000 + len(seen)))
    assert seen == records.keys() and len(records) == info["requests"]
    return records


def prefix_history(requests):
    recent = deque()
    hits = Counter()
    for r in sorted(requests, key=lambda x: x["start"]):
        t, group = r["start"], r["prefix_group"]
        while recent and recent[0][0] < t - 300:
            hits[recent.popleft()[1]] -= 1
        r["reuse"] = 8192 if group is not None and hits[group] else 0
        r["eta"] = 8192 * sum(n >= 2 for n in hits.values()) / 65536
        if group is not None:
            recent.append((t, group))
            hits[group] += 1


def read_engine(folder, records, epoch):
    admitted, disabled, ordinal = {}, {}, Counter()
    retracted = []
    steps = []
    settlement = {}
    pid = None
    for line in (folder / "engine.tsv").open():
        tag, stamp, fields = line.rstrip("\n").split("\t")
        t = float(stamp) - epoch
        if tag == "pid":
            assert pid is None
            pid = int(fields)
        elif tag == "s":
            end, worst, engine_worst = 0, 0, 0
            for item in fields.split():
                rid, index = item.rsplit(":", 1)
                if rid == "aa-flush-observer":
                    continue
                n = int(index)
                # An output increments exactly once; a chunk without a token repeats its count.
                if n == ordinal[rid]:
                    continue
                assert n == ordinal[rid] + 1, (rid, n, ordinal[rid])
                ordinal[rid] = n
                if n > 1:
                    times = records[rid]["token_times"]
                    end = max(end, times[n - 1])
                    worst = max(
                        worst, round(1e6 * times[n - 1]) - round(1e6 * times[n - 2])
                    )
                    engine_worst = max(engine_worst, round(1e6 * (t - settlement[rid])))
                settlement[rid] = t
            if end:
                steps.append((end, worst, t, engine_worst))
        elif fields != "aa-flush-observer":
            if tag == "+":
                assert fields not in admitted
                admitted[fields] = t
            elif tag == "-":
                assert fields not in disabled
                disabled[fields] = t
            elif tag == "r":
                retracted.append((t, fields))
            else:
                raise ValueError(tag)
    assert (
        pid is not None
        and records.keys() == admitted.keys() == disabled.keys() == ordinal.keys()
    )
    assert all(r["output_tokens"] == ordinal[rid] for rid, r in records.items())
    streamed_rets = [r["retractions"] for r in records.values()]
    if all(n is not None for n in streamed_rets):
        assert Counter(dict(zip(records, streamed_rets))) == Counter(
            rid for _, rid in retracted
        )
    return admitted, disabled, retracted, steps, pid


def squash(x):
    return x / (1 + x)


def features(data, duration):
    length = [r["input_length"] for r in data]
    arrival = sorted(r["start"] for r in data)
    iat = [b - a for a, b in zip(arrival, arrival[1:])]
    return [
        math.log(len(data) / duration),
        math.log(fmean(length)),
        squash(pstdev(iat) / fmean(iat)),
        squash(pstdev(length) / fmean(length)),
        sum(r["reuse"] for r in data) / sum(length),
        squash(fmean(r["eta"] for r in data)),
    ]


def window(regime, width, target, begin, close, records, events):
    arrivals, departures, preemptions, steps, pid = events
    values = records.values()
    data = [r for r in values if begin <= r["start"] < close]
    phi = features(data, close - begin)
    norm = [1 + r["input_length"] / 20000 for r in data]
    pending = [r for r in data if r["first"] > close]
    result = dict(
        regime=regime,
        width=width,
        target=target,
        begin=begin,
        close=close,
        arrivals=len(data),
        phi=phi,
        pending_ids=[r["rid"] for r in pending],
    )
    result["frozen"] = [
        [r["rid"], r["start"], r["first"], 1 + r["input_length"] / 20000]
        for r in pending
    ]
    for tag, g in (("close", 0), ("15", 15), ("30", 30), ("full", float("inf"))):
        scores = [
            (min(r["first"], close + g) - r["start"]) / d for r, d in zip(data, norm)
        ]
        result["j_" + tag] = math.sqrt(fmean(s * s for s in scores))
        result["pending_" + tag] = sum(r["first"] > close + g for r in pending)
        result["ttft_k_" + tag] = sum(s > 2 for s in scores)
    itls = []
    bad_r = n_r = 0
    for r in values:
        if r["first"] >= close or r["last"] < begin:
            continue
        ts = r["token_times"]
        lo = max(1, bisect_left(ts, begin))
        hi = bisect_left(ts, close)
        if lo >= hi:
            continue
        gaps = [round(ts[i] * 1e6) - round(ts[i - 1] * 1e6) for i in range(lo, hi)]
        itls.extend(gaps)
        n_r += 1
        bad_r += max(gaps) > 120000
    batch = [worst for end, worst, _, _ in steps if begin <= end < close]
    internal = [worst for _, _, t, worst in steps if begin <= t < close]
    retids = sorted({rid for t, rid in preemptions if begin <= t < close})
    active = {
        rid for rid, t in arrivals.items() if t < close and departures[rid] >= begin
    }
    assert set(retids) <= active
    result.update(
        itl_p99_ms=quantile(sorted(itls), 0.99) / 1000,
        token=[sum(x > 120000 for x in itls), len(itls)],
        step=[sum(x > 120000 for x in batch), len(batch)],
        engine_step=[sum(x > 120000 for x in internal), len(internal)],
        request=[bad_r, n_r],
        ttft=[result["ttft_k_close"], len(data)],
        ret=[len(retids), len(active)],
        preempted_ids=retids,
    )
    return result


def analyze(root, regime):
    folder = root / regime
    launch = json.loads((folder / "launch.json").read_text())
    info = launch["trace"]
    records = load_requests(root, regime, info)
    verified = json.loads((folder / "client.json").read_text())
    assert verified["planned"] == verified["successful"] == len(records)
    prefix_history(records.values())
    clock = json.loads((folder / "clock.json").read_text())
    events = read_engine(folder, records, clock["epoch"])
    controls = list(rows(folder / "switches.jsonl")) + [
        json.loads((folder / "closing_switch.json").read_text())
    ]
    edges = {item["target"]: item for item in controls}
    expected = {t for w in WIDTHS for t in starts(w)} | {DURATION}
    assert len(controls) == len(expected) and edges.keys() == expected
    for c in controls:
        body = c["body"]
        assert (
            body["success"]
            and body["old_config"]
            == body["new_config"]
            == controls[0]["body"]["old_config"]
        )
        assert (
            body["new_schedule_policy"]
            == body["old_schedule_policy"]
            == launch["config"]["policy"]
        )
        assert c["target"] - 0.001 <= c["sent"] <= c["ack"] < c["target"] + BURN
    data = [
        window(
            regime, w, t, edges[t]["ack"] + BURN, edges[t + w]["sent"], records, events
        )
        for w in WIDTHS
        for t in starts(w)
    ]
    reference = window(regime, 0, WARM, WARM, DURATION, records, events)
    audit = dict(
        **info,
        gpu=launch["gpu"],
        scheduler_pid=events[-1],
        config=controls[0]["body"]["old_config"],
        success=len(records),
        total_output_tokens=sum(r["output_tokens"] for r in records.values()),
        switches=len(controls),
        switch_ms=percentiles(1000 * (r["ack"] - r["sent"]) for r in controls),
        send_delay_ms=percentiles(
            1000 * r["start"] - r["timestamp"] for r in records.values()
        ),
        end=max(r["end"] for r in records.values()),
        observed_decode_steps=len(events[3]),
        preemptions=len(events[2])
    )
    telemetry = [t for t in rows(folder / "telemetry.jsonl") if "num_queue_reqs" in t]
    phases = []
    for a in (300, 600, 900):
        b = a + 300
        samples = [t for t in telemetry if a <= t["t"] < b]
        arrivals = [r for r in records.values() if a <= r["start"] < b]
        delays = [r["first"] - r["start"] for r in arrivals]
        phases.append(
            dict(
                start=a,
                end=b,
                n=len(arrivals),
                waiting_mean=fmean(t["num_queue_reqs"] for t in samples),
                waiting_peak=max(t["num_queue_reqs"] for t in samples),
                ttft_mean=fmean(delays),
                ttft_p95=quantile(sorted(delays), 0.95),
                first_pending=sum(r["first"] > b for r in arrivals),
                retract_events=sum(a <= t < b for t, _ in events[2]),
            )
        )
    write(folder / "phases.json", phases)
    write(folder / "audit.json", audit)
    write(folder / "reference.json", reference)
    write(folder / "windows.json", data)
    save_csv(folder / "windows.csv", data)
    print(
        regime,
        "verified",
        audit["success"],
        "requests;",
        len(data),
        "windows",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("regimes", nargs="*", default=list("ABD"))
    a = p.parse_args()
    for r in a.regimes:
        analyze(a.root, r)
