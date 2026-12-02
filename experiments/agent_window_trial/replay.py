"""Replay 0–600s of an exact-token trace, switching at 300s on a dedicated server."""

import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp


def window_collector():
    from sglang.srt.observability.scheduling_state import (
        PolicySnapshot,
        SchedulingStateCollector,
    )

    collector = SchedulingStateCollector(start_time=0)
    collector.record_policy_change(PolicySnapshot(
        name="fcfs", version="worktree", parameters={"enable_priority_scheduling": False},
        code="waiting_queue.sort(key=lambda req: req.time_stats.wait_queue_entry_time)",
    ), 0)
    return collector


async def replay(args):
    with args.trace.open() as stream:
        rows = [row for line in stream if (row := json.loads(line))["timestamp"] < 600000]
    rows.sort(key=lambda row: row["timestamp"])
    timeout = aiohttp.ClientTimeout(total=240)
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(args.url, timeout=timeout, connector=connector) as session:
        async def control(path, payload):
            async with session.post(path, json=payload) as response:
                response.raise_for_status()
                data = await response.json()
                if not data["success"]:
                    raise RuntimeError(data)
                return data

        async def state():
            async with session.get("/server_info") as response:
                response.raise_for_status()
                return (await response.json())["internal_states"][0]["schedule_policy"]

        policy = "window_candidate" if args.candidate else args.builtin_policy
        assert await state() == "fcfs"
        if args.candidate:
            await control("/schedule_policy_register", {
                "policy_name": policy, "rank_fn_name": "rank",
                "register_path": str(args.candidate),
            })
        for n in (16, 64, 256):
            async with session.post("/generate", json={
                "input_ids": [100] * n, "sampling_params": {"max_new_tokens": 4, "ignore_eos": True}
            }) as response:
                response.raise_for_status()
                await response.read()
        async with session.post("/flush_cache") as response:
            response.raise_for_status()
            await response.read()

        with args.output.open("x", buffering=1) as stream:
            collector = window_collector() if args.live_dir else None
            epoch = time.monotonic()

            async def submit(row):
                start = time.monotonic()
                rid = row["rid"]
                if collector and start - epoch < 300:
                    collector.record_arrival(rid, len(row["input_ids"]), start - epoch)
                first = None
                tokens = 0
                completed = False
                async with session.post("/generate", json={
                    "rid": rid, "input_ids": row["input_ids"], "stream": True,
                    "sampling_params": {"temperature": 0, "ignore_eos": True,
                                        "max_new_tokens": row["output_length"]},
                }) as response:
                    response.raise_for_status()
                    async for line in response.content:
                        if not line.startswith(b"data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == b"[DONE]":
                            break
                        event = json.loads(payload)
                        meta = event["meta_info"]
                        tokens = meta["completion_tokens"]
                        if first is None and tokens > 0:
                            first = time.monotonic()
                            if collector and first - epoch < 300:
                                cached = meta.get("cached_tokens")
                                if cached is not None:
                                    collector.record_prefix_match(rid, cached, first - epoch)
                                collector.record_first_token(rid, first - epoch)
                        finish = meta.get("finish_reason")
                        if finish and finish.get("type") == "length":
                            completed = True
                if first is None or tokens != row["output_length"] or not completed:
                    raise RuntimeError((rid, first, tokens, completed))
                record = {"rid": rid, "scheduled_ms": row["timestamp"],
                          "start_s": start - epoch, "ttft_s": first - start,
                          "e2e_s": time.monotonic() - start, "output_tokens": tokens}
                stream.write(json.dumps(record) + "\n")

            async def switch():
                await asyncio.sleep(max(0, epoch + 300 - time.monotonic()))
                chosen = policy
                if args.live_dir:
                    observation = collector.advance_window(300)[0].to_dict()
                    snapshot = args.live_dir / "agent_input.json"
                    tmp = snapshot.with_suffix(".tmp")
                    tmp.write_text(json.dumps(observation, indent=2) + "\n")
                    tmp.replace(snapshot)
                    decision = args.live_dir / "decision.json"
                    while not decision.exists():
                        if time.monotonic() - epoch >= 600:
                            raise TimeoutError("No policy decision during the evaluation window")
                        await asyncio.sleep(0.1)
                    chosen = json.loads(decision.read_text())["policy"]
                    if chosen != "fcfs":
                        await control("/schedule_policy_register", {
                            "policy_name": chosen, "rank_fn_name": "rank",
                            "register_path": str(args.live_dir / "candidate.py"),
                        })
                before = time.monotonic() - epoch
                result = await control("/schedule_policy_switch", {"new_schedule_policy": chosen})
                assert await state() == chosen
                print(json.dumps({"switch_started_s": before, "confirmed_s": time.monotonic() - epoch,
                                  "result": result}), flush=True)

            async with asyncio.TaskGroup() as group:
                change = group.create_task(switch())
                for row in rows:
                    await asyncio.sleep(max(0, epoch + row["timestamp"] / 1000 - time.monotonic()))
                    if row["timestamp"] >= 300000 and not args.live_dir:
                        await change
                    group.create_task(submit(row))
            print(f"Completed {len(rows)} requests", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument("--builtin-policy", default="fcfs",
                          help="Switch to this built-in policy at 300s (default: fcfs)")
    strategy.add_argument("--candidate", type=Path)
    strategy.add_argument("--live-dir", type=Path,
                          help="Publish the observation at 300s and read a decision while traffic continues")
    asyncio.run(replay(parser.parse_args()))
