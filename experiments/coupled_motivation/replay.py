"""Exact-token SSE replay and native telemetry collected on a common monotonic clock."""

import asyncio
import json
import re
import sys
import time
from pathlib import Path

import aiohttp

from traces import DURATION, write

GAUGES = {
    "num_running_reqs",
    "num_queue_reqs",
    "cache_hit_rate",
    "token_usage",
    "kv_evictable_tokens",
    "num_retracted_requests_total",
    "num_used_tokens",
}
METRIC = re.compile(r"^sglang:([a-z_]+)(?:\{[^}]*\})? (\S+)")


def sampling(row):
    budget = row["max_new_tokens"]
    target = row["output_length"]
    params = dict(temperature=0, ignore_eos=True, max_new_tokens=budget)
    if budget > target:
        # Qwen maps digit "1" to one token. A bounded stop regex counts
        # generated tokens across a retract and never buffers a partial stop string.
        params.update(
            stop_regex=f"1{{{target}}}", logit_bias={"16": 100}, no_stop_trim=True
        )
    return params


async def replay(trace, folder):
    rows = [json.loads(line) for line in trace.open()]
    assert len({r["rid"] for r in rows}) == len(rows)
    async with aiohttp.ClientSession(
        "http://127.0.0.1:30000",
        timeout=aiohttp.ClientTimeout(total=800),
        connector=aiohttp.TCPConnector(limit=0),
    ) as client:
        for i, size in enumerate((128, 1024, 8192)):
            test = dict(output_length=8, max_new_tokens=12 if i == 1 else 8)
            async with client.post(
                "/generate",
                json=dict(input_ids=[1000 + i] * size, sampling_params=sampling(test)),
            ) as res:
                res.raise_for_status()
                meta = (await res.json())["meta_info"]
                if meta["completion_tokens"] != 8:
                    raise ValueError(
                        f"Warmup termination at {meta['completion_tokens']} tokens"
                    )
        async with client.post("/flush_cache") as res:
            res.raise_for_status()
            body = await res.text()
            if "false" in body.lower() or "failed" in body.lower():
                raise RuntimeError(body)
        epoch = time.perf_counter()
        done = asyncio.Event()

        def elapsed():
            return time.perf_counter() - epoch

        async def measure():
            with (folder / "telemetry.jsonl").open("x", buffering=1) as out:
                while True:
                    t = elapsed()
                    try:
                        async with client.get(
                            "/metrics", timeout=aiohttp.ClientTimeout(total=5)
                        ) as res:
                            res.raise_for_status()
                            payload = await res.text()
                        sample = {}
                        for line in payload.splitlines():
                            m = METRIC.match(line)
                            if m and m[1] in GAUGES:
                                sample[m[1]] = float(m[2])
                        if "token_usage" not in sample:
                            raise ValueError("Metrics missing token_usage")
                        async with client.get(
                            "/v1/loads",
                            params={"include": "core,memory,queues"},
                            timeout=aiohttp.ClientTimeout(total=5),
                        ) as res:
                            res.raise_for_status()
                            live = (await res.json())["loads"][0]
                        sample.update(
                            token_usage=live["token_usage"],
                            num_running_reqs=live["num_running_reqs"],
                            num_queue_reqs=live["num_waiting_reqs"],
                        )
                        sample["t"] = t
                    except Exception as exc:
                        sample = dict(t=t, error=repr(exc))
                    out.write(json.dumps(sample) + "\n")
                    if done.is_set():
                        return
                    try:
                        await asyncio.wait_for(
                            done.wait(), max(0.01, t + 0.5 - elapsed())
                        )
                    except asyncio.TimeoutError:
                        pass

        async def send(r):
            start = elapsed()
            result = dict(
                rid=r["rid"],
                timestamp=r["timestamp"],
                start=start,
                input_length=r["input_length"],
                target=r["output_length"],
                budget=r["max_new_tokens"],
                prefix_group=r.get("prefix_group"),
            )
            try:
                times = []
                count = 0
                async with client.post(
                    "/generate",
                    json=dict(
                        rid=r["rid"],
                        input_ids=r["input_ids"],
                        stream=True,
                        sampling_params=sampling(r),
                    ),
                ) as res:
                    res.raise_for_status()
                    async for line in res.content:
                        if not line.startswith(b"data:"):
                            continue
                        data = line[5:].strip()
                        if data == b"[DONE]":
                            break
                        meta = json.loads(data)["meta_info"]
                        if meta["id"] != r["rid"]:
                            raise ValueError("server response RID mismatch")
                        new_count = meta["completion_tokens"]
                        if new_count == count + 1:
                            times.append(round(elapsed(), 6))
                        elif new_count != count:
                            raise ValueError(
                                f"stream skipped token {count}->{new_count}"
                            )
                        count = new_count
                if (
                    count != r["output_length"]
                    or meta["prompt_tokens"] != r["input_length"]
                    or not meta.get("finish_reason")
                ):
                    raise ValueError(
                        f"incomplete generation: got {count}, expected {r['output_length']}, meta={meta}"
                    )
                result.update(
                    first=times[0],
                    last=times[-1],
                    output_tokens=count,
                    cached=meta.get("cached_tokens"),
                    token_times=times,
                    server_id=meta["id"],
                    finish_reason=meta["finish_reason"],
                    retractions=meta.get("num_retractions"),
                    queue_s=meta.get("queue_time"),
                    success=True,
                )
            except Exception as exc:
                result.update(success=False, error=repr(exc))
            result["end"] = elapsed()
            return result

        monitor = asyncio.create_task(measure())
        tasks = []
        with (folder / "requests.jsonl").open("x", buffering=1) as out:

            async def recorded(r):
                result = await send(r)
                out.write(json.dumps(result, separators=(",", ":")) + "\n")
                return result["success"]

            try:
                for row in rows:
                    await asyncio.sleep(max(0, row["timestamp"] / 1000 - elapsed()))
                    tasks.append(asyncio.create_task(recorded(row)))
                ok = await asyncio.gather(*tasks)
                await asyncio.sleep(max(0, DURATION - elapsed()))
            finally:
                done.set()
                await monitor
        write(
            folder / "client.json",
            dict(planned=len(rows), successful=sum(ok), duration=DURATION),
        )
        if not all(ok):
            raise ValueError(f"{sum(ok)}/{len(rows)} successful")


if __name__ == "__main__":
    asyncio.run(replay(*map(Path, sys.argv[1:])))
