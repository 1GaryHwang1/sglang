"""Reconstruct a 300-second FCFS observation from a historical serving-client log."""

import argparse
import json
from pathlib import Path

from sglang.srt.observability.scheduling_state import (
    PolicySnapshot,
    SchedulingStateCollector,
)


def snapshot(log):
    collector = SchedulingStateCollector(start_time=0)
    collector.record_policy_change(
        PolicySnapshot(
            name="fcfs",
            version="historical-baseline",
            parameters={"enable_priority_scheduling": False},
            code="waiting_queue.sort(key=lambda req: req.time_stats.wait_queue_entry_time)",
        ),
        0,
    )
    events = []
    with log.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["start_s"] >= 300:
                continue
            if not row["success"]:
                raise ValueError("This observation expects a successful FCFS run")
            events.append((row["start_s"], 0, row["rid"], row["input_tokens"]))
            first = row["first_token_s"]
            if first is not None and first < 300:
                events.append((first, 1, row["rid"], row["cached_tokens"]))
    for ts, kind, rid, value in sorted(events):
        if kind == 0:
            collector.record_arrival(rid, value, ts)
        else:
            if value is not None:
                collector.record_prefix_match(rid, value, ts)
            collector.record_first_token(rid, ts)
    return collector.advance_window(300)[0].to_dict()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path)
    args = parser.parse_args()
    print(json.dumps(snapshot(args.requests), indent=2))
