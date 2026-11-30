"""Record a fixed-policy Mooncake or exact-token trace using the serving client.

Run once against a freshly started server for each policy. This wrapper adds
trace identities, per-request results and load snapshots without changing engine
code or the benchmark's request generation and streaming measurements.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

POLICIES = ("lpm", "lof", "fcfs", "shortest-prefill-first", "hrrn", "uniboost-ada")


def policy_name(value):
    return "shortest-prefill-first" if value == "shortest_prefill_first" else value


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_trace(path, num_prompts, trace_format="mooncake"):
    with path.open() as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if num_prompts is not None:
        rows = rows[:num_prompts]
    if not rows or any("timestamp" not in row for row in rows):
        raise ValueError("The trace must contain requests with millisecond timestamps")
    if trace_format == "mooncake" and any("input_ids" in row for row in rows):
        raise ValueError("This trace contains exact input IDs; pass --trace-format token-ids")
    if trace_format == "token-ids":
        for index, row in enumerate(rows):
            ids = row.get("input_ids")
            if (
                not isinstance(ids, list)
                or not ids
                or any(type(token) is not int or token < 0 for token in ids)
                or row.get("input_length") != len(ids)
                or type(row.get("output_length")) is not int
                or row["output_length"] <= 0
                or row["timestamp"] < 0
            ):
                raise ValueError(f"Invalid exact-token trace row {index}")
    return sorted(rows, key=lambda row: row["timestamp"])


async def token_id_requests(input_requests, tokenizer, factor, rounds):
    """Bypass Mooncake text synthesis and preserve the exact prompt IDs."""
    from sglang.benchmark.datasets.common import DatasetRow

    assert rounds == 1
    started = time.perf_counter()
    first_timestamp = input_requests[0]["timestamp"]
    for row in input_requests:
        target = (row["timestamp"] - first_timestamp) / 1000 * factor
        delay = started + target - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        yield DatasetRow(
            prompt=row["input_ids"],
            prompt_len=len(row["input_ids"]),
            output_len=row["output_length"],
            timestamp=row["timestamp"],
        )


class Recorder:
    def __init__(self, args, rows, serving):
        self.args = args
        self.rows = rows
        self.serving = serving
        self.epoch = None
        self.monitor_task = None
        self.stop_monitor = asyncio.Event()
        self.completed = 0
        self.succeeded = 0
        self.last_finish = 0.0
        self.last_start = 0.0
        self.metadata = {
            "status": "starting",
            "policy": args.policy,
            "model": args.model,
            "tokenizer": args.tokenizer or args.model,
            "base_url": args.base_url,
            "trace_path": str(args.trace.resolve()),
            "trace_format": args.trace_format,
            "trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
            "selected_trace_sha256": hashlib.sha256(
                json.dumps(rows, sort_keys=True).encode()
            ).hexdigest(),
            "planned_requests": len(rows),
            "trace_start_ms": rows[0]["timestamp"],
            "trace_span_s": (rows[-1]["timestamp"] - rows[0]["timestamp"]) / 1000,
            "slowdown_factor": args.slowdown_factor,
            "window_seconds": args.window_seconds,
            "load_sample_interval_s": args.load_sample_interval,
            "seed": 42,
            "warmup_requests": 3,
            "created_at": datetime.now(UTC).isoformat(),
        }
        self.requests_file = (args.output_dir / "requests.jsonl").open("w")
        self.loads_file = (args.output_dir / "loads.jsonl").open("w")
        self.save_metadata()

    def save_metadata(self):
        write_json(self.args.output_dir / "run.json", self.metadata)

    async def trace_requests(self, original, input_requests, tokenizer, factor, rounds):
        assert rounds == 1
        self.epoch = time.perf_counter()
        self.metadata["measurement_started_at"] = datetime.now(UTC).isoformat()
        self.metadata["status"] = "running"
        self.save_metadata()
        self.monitor_task = asyncio.create_task(self.sample_loads())
        index = 0
        async for request in original(input_requests, tokenizer, factor, rounds):
            # Carry the original arrival timestamp and a stable identity through
            # RequestFuncInput; warmup requests have no such identity.
            request.timestamp = self.rows[index]["timestamp"]
            request.extra_request_body["rid"] = f"trace-{index:06d}"
            yield request
            index += 1
        assert index == len(self.rows)
        self.metadata["arrivals_finished_s"] = time.perf_counter() - self.epoch
        self.save_metadata()

    async def request(self, original, request_func_input, pbar=None):
        rid = request_func_input.extra_request_body.get("rid")
        if rid is None:
            return await original(request_func_input=request_func_input, pbar=pbar)

        index = int(rid.removeprefix("trace-"))
        trace = self.rows[index]
        started = time.perf_counter()
        output = await original(request_func_input=request_func_input, pbar=pbar)
        returned = time.perf_counter()
        start = (output.start_time or started) - self.epoch
        trace_time = (trace["timestamp"] - self.rows[0]["timestamp"]) / 1000
        output_length_matches = output.output_len == request_func_input.output_len
        # ignore_eos=True requests a fixed output length. Incomplete HTTP-200
        # results must not silently enter successful-request percentiles.
        input_length_matches = (
            self.args.trace_format != "token-ids"
            or output.prompt_len == trace["input_length"]
        )
        success = output.success and output_length_matches and input_length_matches
        error = output.error
        if output.success and not output_length_matches:
            error = f"Expected {request_func_input.output_len} output tokens, got {output.output_len}"
        if output.success and not input_length_matches:
            error = f"Expected {trace['input_length']} input tokens, got {output.prompt_len}"
        end = start + output.latency if success else returned - self.epoch
        row = {
            "trace_index": index,
            "rid": rid,
            "trace_timestamp_ms": trace["timestamp"],
            "trace_elapsed_s": trace_time,
            "phase": trace.get("phase"),
            "request_class": trace.get("request_class"),
            "prefix_group": trace.get("prefix_group"),
            "scheduled_arrival_s": trace_time * self.args.slowdown_factor,
            "start_s": start,
            "end_s": end,
            "client_return_s": returned - self.epoch,
            "dispatch_lag_s": start - trace_time * self.args.slowdown_factor,
            "first_token_s": start + output.ttft
            if success and output.ttft > 0
            else None,
            "success": success,
            "http_success": output.success,
            "error": error,
            "trace_input_tokens": trace.get("input_length"),
            "input_tokens": output.prompt_len,
            "expected_output_tokens": request_func_input.output_len,
            "output_tokens": output.output_len,
            "ttft_s": output.ttft if success else None,
            "e2e_s": output.latency if success else None,
            "tpot_s": (
                (output.latency - output.ttft) / (output.output_len - 1)
                if success and output.output_len > 1
                else None
            ),
            "itl_s": output.itl,
            "cached_tokens": output.cached_tokens,
            "cached_tokens_details": output.cached_tokens_details,
        }
        self.requests_file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.requests_file.flush()
        self.completed += 1
        self.succeeded += success
        self.last_finish = max(self.last_finish, end)
        self.last_start = max(self.last_start, start)
        if self.completed % 100 == 0 or self.completed == len(self.rows):
            print(
                f"Recorded {self.completed}/{len(self.rows)} requests; "
                f"successful={self.succeeded}, elapsed={returned - self.epoch:.1f}s",
                flush=True,
            )
        return output

    async def sample_loads(self):
        import aiohttp

        timeout = aiohttp.ClientTimeout(total=5)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            while not self.stop_monitor.is_set():
                sample = {"time_s": time.perf_counter() - self.epoch}
                try:
                    async with session.get(
                        self.args.base_url + "/v1/loads",
                        params={"include": "core,memory,queues"},
                        headers=self.serving.get_auth_headers(),
                    ) as response:
                        response.raise_for_status()
                        sample["data"] = await response.json()
                except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
                    sample["error"] = str(exc)
                self.loads_file.write(json.dumps(sample) + "\n")
                self.loads_file.flush()
                try:
                    await asyncio.wait_for(
                        self.stop_monitor.wait(), self.args.load_sample_interval
                    )
                except TimeoutError:
                    pass

    async def benchmark(self, original, *args, **kwargs):
        try:
            return await original(*args, **kwargs)
        finally:
            self.stop_monitor.set()
            if self.monitor_task is not None:
                await self.monitor_task

    def close(self):
        self.metadata.update(
            recorded_requests=self.completed,
            successful_requests=self.succeeded,
            failed_requests=self.completed - self.succeeded,
            last_request_finish_s=self.last_finish,
            drain_after_last_actual_arrival_s=max(
                0, self.last_finish - self.last_start
            ),
            drain_after_last_scheduled_arrival_s=max(
                0,
                self.last_finish
                - self.metadata["trace_span_s"] * self.args.slowdown_factor,
            ),
        )
        self.save_metadata()
        self.requests_file.close()
        self.loads_file.close()


def get_server_info(serving, args):
    import requests

    response = requests.get(
        args.base_url + "/server_info", headers=serving.get_auth_headers(), timeout=15
    )
    response.raise_for_status()
    info = response.json()
    states = info["internal_states"]
    expected_policy = "uniboost" if args.policy == "uniboost-ada" else args.policy
    if len(states) != 1 or states[0]["schedule_policy"] != expected_policy:
        raise ValueError(f"Expected a single DP replica using {args.policy}")
    if args.policy == "uniboost-ada" and not info.get("enable_uniboost_gamma_ada"):
        raise ValueError("uniboost-ada requires enable_uniboost_gamma_ada=True")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=policy_name, choices=POLICIES, required=True)
    parser.add_argument("--model", default="/models/Qwen3-0.6B")
    parser.add_argument("--tokenizer")
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("/datasets/mooncake/conversation_trace.jsonl"),
    )
    parser.add_argument("--trace-format", choices=("mooncake", "token-ids"), default="mooncake")
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-prompts", type=int, help="Default: the complete trace")
    parser.add_argument("--slowdown-factor", type=float, default=1.0)
    parser.add_argument("--window-seconds", type=float, default=600)
    parser.add_argument("--load-sample-interval", type=float, default=5)
    args = parser.parse_args()
    if min(args.slowdown_factor, args.window_seconds, args.load_sample_interval) <= 0:
        parser.error("Factors and intervals must be positive")
    if args.num_prompts is not None and args.num_prompts < 1:
        parser.error("--num-prompts must be positive")
    rows = read_trace(args.trace, args.num_prompts, args.trace_format)
    args.base_url = args.base_url.rstrip("/")

    # Import only when running a benchmark; --help needs no serving dependencies.
    from sglang.benchmark import serving

    info = get_server_info(serving, args)
    import requests

    response = requests.get(
        args.base_url + "/v1/loads",
        params={"include": "core"},
        headers=serving.get_auth_headers(),
        timeout=15,
    )
    response.raise_for_status()
    if any(
        load["num_running_reqs"] or load["num_waiting_reqs"]
        for load in response.json()["loads"]
    ):
        raise ValueError("The server must be idle before starting a replay")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "server-before.json", info)
    recorder = Recorder(args, rows, serving)
    original_generator = serving.get_mooncake_request_over_time
    original_request = serving.ASYNC_REQUEST_FUNCS["sglang"]
    original_benchmark = serving.benchmark
    source_generator = token_id_requests if args.trace_format == "token-ids" else original_generator

    async def generator(*a, **kw):
        async for row in recorder.trace_requests(source_generator, *a, **kw):
            yield row

    async def request(*a, **kw):
        return await recorder.request(original_request, *a, **kw)

    async def benchmark(*a, **kw):
        return await recorder.benchmark(original_benchmark, *a, **kw)

    serving.get_mooncake_request_over_time = generator
    serving.ASYNC_REQUEST_FUNCS["sglang"] = request
    serving.benchmark = benchmark
    benchmark_args = [
        "--backend",
        "sglang",
        "--base-url",
        args.base_url,
        "--model",
        args.model,
        "--tokenizer",
        args.tokenizer or args.model,
        "--dataset-name",
        "mooncake",
        "--dataset-path",
        str(args.trace),
        "--mooncake-workload",
        "conversation",
        "--num-prompts",
        str(len(rows)),
        "--use-trace-timestamps",
        "--mooncake-slowdown-factor",
        str(args.slowdown_factor),
        "--mooncake-num-rounds",
        "1",
        "--warmup-requests",
        "3",
        "--flush-cache",
        "--cache-report",
        "--seed",
        "42",
        "--disable-tqdm",
        "--output-file",
        str(args.output_dir / "benchmark.jsonl"),
        "--tag",
        args.policy,
    ]
    old_argv = sys.argv
    sys.argv = [__file__, *benchmark_args]
    recorder.metadata["benchmark_args"] = benchmark_args
    print(
        f"Policy={args.policy}, requests={len(rows)}, "
        f"scheduled arrival span={recorder.metadata['trace_span_s'] * args.slowdown_factor:.1f}s, "
        f"results={args.output_dir}",
        flush=True,
    )
    try:
        serving.cli_main()
        write_json(
            args.output_dir / "server-after.json", get_server_info(serving, args)
        )
        if recorder.completed != len(rows) or recorder.succeeded != len(rows):
            raise RuntimeError(
                "Some requests failed or are missing; inspect requests.jsonl"
            )
        recorder.metadata["status"] = "complete"
    except BaseException as exc:
        recorder.metadata["status"] = "incomplete"
        recorder.metadata["error"] = str(exc)
        raise
    finally:
        sys.argv = old_argv
        serving.get_mooncake_request_over_time = original_generator
        serving.ASYNC_REQUEST_FUNCS["sglang"] = original_request
        serving.benchmark = original_benchmark
        recorder.close()


if __name__ == "__main__":
    main()
