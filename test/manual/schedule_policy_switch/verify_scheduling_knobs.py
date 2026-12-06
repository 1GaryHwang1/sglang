"""Run inside the single-GPU server container against a dedicated Qwen3-0.6B instance.

Use the Python Unified Radix Tree, overlap and breakable CUDA graphs. Start with
--chunked-prefill-size 8192 --max-prefill-tokens 16384 --max-running-requests 64.
The observer only records real extend batches that contain this test's requests.
"""

import argparse
import json
import os
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

OBSERVER = "manual_scheduling_knob_observer"


def rank(waiting_queue):
    pass


def initialize_policy():
    return Path(tempfile.gettempdir()) / f"sglang-knobs-{os.getpid()}.jsonl"


def on_batch(batch, policy_data):
    if not batch.forward_mode.is_extend():
        return
    if not any(r.rid.startswith("knobs-") for r in batch.reqs):
        return
    from sglang.srt.runtime_context import get_schedule

    config = get_schedule()
    row = {
        "pid": os.getpid(),
        "chunk": config.chunked_prefill_size,
        "budget": config.max_prefill_tokens,
        "mixed": config.enable_mixed_chunk,
        "cap": config.max_running_requests,
        "decode": len(batch.decoding_reqs or ()),
        "tokens": dict(
            zip([r.rid for r in batch.reqs], batch.extend_lens, strict=True)
        ),
    }
    with policy_data.open("a") as f:
        f.write(json.dumps(row) + "\n")


def wait_for(read, predicate, description):
    deadline = time.monotonic() + 30
    while True:
        value = read()
        if predicate(value):
            return value
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"Timeout waiting for {description}: {str(value)[-500:]}"
            )
        time.sleep(0.01)


def run(url):
    prefix = "knobs-" + uuid.uuid4().hex[:10] + "-"
    token_base = 1000 + int(prefix[6:12], 16) % 60000

    def post(path, body):
        resp = requests.post(url + path, json=body, timeout=120)
        assert resp.ok, (resp.status_code, resp.text)
        return resp.json()

    def state():
        resp = requests.get(url + "/server_info", timeout=10)
        resp.raise_for_status()
        return resp.json()["internal_states"][0]

    def switch(**fields):
        result = post("/schedule_policy_switch", fields)
        assert result["success"], result
        live = state()
        for k, v in result["new_config"].items():
            assert live["schedule_policy" if k == "new_schedule_policy" else k] == v, (
                k,
                v,
            )
        return result

    def load():
        resp = requests.get(url + "/v1/loads?include=core", timeout=10)
        resp.raise_for_status()
        return resp.json()["loads"][0]

    def generate(index, length, output):
        rid = prefix + str(index)
        result = post(
            "/generate",
            {
                "rid": rid,
                "input_ids": [token_base + index] * length,
                "sampling_params": {
                    "temperature": 0,
                    "ignore_eos": True,
                    "max_new_tokens": output,
                },
            },
        )
        meta = result["meta_info"]
        assert meta["id"] == rid and meta["completion_tokens"] == output, meta
        assert len(result["output_ids"]) == output, meta
        return rid

    def batches():
        rows = []
        for path in Path(tempfile.gettempdir()).glob("sglang-knobs-*.jsonl"):
            for line in path.read_text().splitlines(keepends=True):
                if line.endswith("\n") and prefix in line:
                    rows.append(json.loads(line))
        return rows

    seed = state()
    assert not seed["disable_overlap_schedule"] and not seed["disable_cuda_graph"]
    original = switch(new_schedule_policy=seed["schedule_policy"])["old_config"]
    observer = post(
        "/schedule_policy_register",
        {
            "policy_name": OBSERVER,
            "register_path": str(Path(__file__).resolve()),
            "rank_fn_name": "rank",
        },
    )
    assert observer["success"], observer
    try:
        switch(
            new_schedule_policy="fcfs",
            chunked_prefill_size=512,
            max_prefill_tokens=4096,
            max_running_requests=4,
            enable_mixed_chunk=True,
            radix_eviction_policy="lru",
        )
        with ThreadPoolExecutor(max_workers=16) as pool:
            futures = [pool.submit(generate, i, 32, 768) for i in range(4)]
            wait_for(
                load, lambda v: v["num_running_reqs"] == 4, "four decoding requests"
            )
            switch(new_schedule_policy="fcfs", max_running_requests=2)
            long_id = prefix + "4"
            futures.append(pool.submit(generate, 4, 16384, 32))
            wait_for(
                load,
                lambda v: v["num_running_reqs"] == 4 and v["num_waiting_reqs"] == 1,
                "old requests running above the lowered admission cap",
            )
            assert not any(long_id in row["tokens"] for row in batches())
            switch(
                new_schedule_policy="hrrn",
                max_running_requests=8,
                radix_eviction_policy="lfu",
            )

            def long_chunks():
                return [row for row in batches() if long_id in row["tokens"]]

            wait_for(
                long_chunks,
                lambda rows: any(r["decode"] > 0 and r["chunk"] == 512 for r in rows),
                "the long request sharing a prefill with decoding requests",
            )
            # Decode rows consume the entire proposed chunk. The same long request
            # must make forward progress in a pure prefill before we grow it again.
            page = seed["page_size"]
            switch(chunked_prefill_size=page)
            wait_for(
                long_chunks,
                lambda rows: any(
                    r["chunk"] == page
                    and r["decode"] == 0
                    and r["tokens"][long_id] == page
                    for r in rows
                ),
                "a positive continuation",
            )
            switch(chunked_prefill_size=1024, enable_mixed_chunk=False)
            rows = wait_for(
                long_chunks,
                lambda rows: any(
                    r["tokens"][long_id] == 1024 and r["decode"] == 0 for r in rows
                ),
                "resized pure prefill",
            )
            assert all(r["tokens"][long_id] > 0 for r in rows)
            assert len({f.result() for f in futures}) == 5
            assert sum(r["tokens"][long_id] for r in long_chunks()) == 16384

            # Hold the only slot until six cold 64-token prompts are queued. Then
            # open the slots together so both budget settings see the same backlog.
            for wave, budget in enumerate((64, 4096)):
                switch(max_running_requests=1, max_prefill_tokens=budget)
                blocker = pool.submit(generate, 5 + wave, 32, 512)
                wait_for(load, lambda v: v["num_running_reqs"] == 1, "budget blocker")
                ids = range(10 + wave * 6, 16 + wave * 6)
                queued = [pool.submit(generate, i, 64, 16) for i in ids]
                wait_for(load, lambda v: v["num_waiting_reqs"] == 6, "budget backlog")
                switch(max_running_requests=8)
                rid_set = {f.result() for f in queued}
                blocker.result()
                groups = [
                    len(rid_set.intersection(r["tokens"]))
                    for r in batches()
                    if rid_set.intersection(r["tokens"])
                ]
                assert sum(groups) == 6 and (
                    max(groups) == 1 if wave == 0 else max(groups) > 1
                ), groups
                print(f"prefill budget {budget}: requests per batch {groups}")
        before = switch(new_schedule_policy="hrrn")["new_config"]
        for invalid in (
            {},
            {"new_schedule_policy": "unknown", "max_running_requests": 1},
            {"new_schedule_policy": "fcfs", "max_running_requests": 0},
            {"enable_mixed_chunk": True, "radix_eviction_policy": "fifo"},
            {"chunked_prefill_size": 1 << 30},
            {"max_prefill_tokens": 1 << 30},
            {"enable_mixed_chunk": "yes"},
            {"max_running_request": 2},
        ):
            resp = requests.post(
                url + "/schedule_policy_switch", json=invalid, timeout=10
            )
            assert resp.status_code in (400, 422), (invalid, resp.text)
            assert switch(new_schedule_policy="hrrn")["new_config"] == before
        pids = {r["pid"] for r in batches()}
        assert len(pids) == 1 and state()["startup_time"] == seed["startup_time"]
        print(
            f"PASS: 19 request IDs and output lengths verified, scheduler PID {pids.pop()}"
        )
    finally:
        try:
            assert switch(**original)["new_config"] == original
        finally:
            assert post("/schedule_policy_unregister", {"policy_name": OBSERVER})[
                "success"
            ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    run(parser.parse_args().url.rstrip("/"))
