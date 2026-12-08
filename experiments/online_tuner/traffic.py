"""Exact-ID open-loop SSE replay and clock-aligned engine telemetry."""

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .agent import append
from .observation import Observation

NAMES = {
    "num_running_reqs": "running",
    "num_queue_reqs": "waiting",
    "token_usage": "kv",
    "kv_evictable_tokens": "evictable",
    "num_retracted_requests_total": "retract",
    "eviction_duration_seconds_count": "evictions",
    "evicted_tokens_total": "evicted",
}
METRIC = re.compile(r"^sglang:(\w+)(?:\{([^}]*)\})? (\S+)")


class EngineError(RuntimeError):
    def __init__(self, reason, config=None):
        super().__init__(reason)
        self.config = config


class Horizon(Exception):
    pass


class Traffic:
    def __init__(
        self, server, root, slo, seconds, *, request_timeout=180, max_workers=256
    ):
        self.server = server
        self.root = root
        self.obs = Observation(slo_ms=slo)
        self.stop = threading.Event()
        self.fault = threading.Event()
        self.reason = ""
        self.seconds = seconds
        self.request_timeout = request_timeout
        self.max_workers = max_workers
        self.epoch = 0
        self.success = 0
        self.failed = 0
        self.file_offset = 0
        self.lock = threading.Lock()

    def now(self):
        return time.monotonic() - self.epoch

    def fail(self, reason):
        self.reason = str(reason)
        self.fault.set()

    def send(self, row, request):
        while not self.server.ready.wait(0.25):
            if self.stop.is_set():
                return
        generation = self.server.generation
        try:
            count = 0
            finished = False
            body = dict(
                rid=row["rid"],
                input_ids=row["input_ids"],
                stream=True,
                sampling_params=dict(
                    max_new_tokens=row["max_new_tokens"], temperature=0, ignore_eos=True
                ),
            )
            with self.server.http(
                "/generate", body, timeout=self.request_timeout
            ) as res:
                for line in res:
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    meta = json.loads(data)["meta_info"]
                    n = meta["completion_tokens"]
                    if meta["id"] != request.rid or n not in (count, count + 1):
                        raise ValueError("invalid RID or token ordinal")
                    if n > count:
                        request.times.append(self.now())
                    count = n
                    if meta.get("finish_reason"):
                        finished = (
                            meta["finish_reason"]["type"] == "length"
                            and meta["prompt_tokens"] == request.length
                        )
            if not finished or count != row["output_length"]:
                raise ValueError(f"incomplete {request.rid}, {count}")
            request.end = self.now()
            request.out = count
            with self.lock:
                self.success += 1
                append(
                    self.root / "responses.jsonl",
                    dict(
                        rid=request.rid,
                        start=request.start,
                        end=request.end,
                        tokens=request.times,
                        out=count,
                    ),
                )
        except Exception as exc:
            with self.lock:
                self.failed += 1
                append(
                    self.root / "errors.jsonl",
                    dict(t=self.now(), rid=request.rid, error=repr(exc)),
                )
            if self.server.ready.is_set() and generation == self.server.generation:
                self.fail(exc)

    def stream(self, trace):
        with (
            ThreadPoolExecutor(max_workers=self.max_workers) as pool,
            trace.open() as stream,
        ):
            for line in stream:
                row = json.loads(line)
                if self.stop.wait(max(0, row["timestamp"] / 1000 - self.now())):
                    break
                r = self.obs.arrive(row["rid"], self.now(), row["input_ids"])
                pool.submit(self.send, row, r)

    def metrics(self):
        # Prometheus omits labelled counter children until their first increment.
        result = dict(hit=0.0, miss=0.0, retract=0.0, evictions=0.0, evicted=0.0)
        with self.server.http("/metrics", timeout=4) as res:
            for line in res.read().decode().splitlines():
                m = METRIC.match(line)
                if not m:
                    continue
                name, labels, value = m.groups()
                if name in NAMES:
                    result[NAMES[name]] = float(value)
                if name == "prefill_effective_tokens_total":
                    result["miss" if 'mode="input"' in labels else "hit"] += float(
                        value
                    )
        # Native gauges can lag between log intervals. Load snapshots give live queues.
        live = self.server.call("/v1/loads?include=core,memory,queues")["loads"][0]
        result.update(
            waiting=live["num_waiting_reqs"],
            running=live["num_running_reqs"],
            kv=live["token_usage"],
            t=self.now(),
            generation=self.server.generation,
        )
        return result

    def sample(self):
        while not self.stop.is_set():
            try:
                s = self.metrics()
                self.obs.samples.append(s)
                append(self.root / "telemetry.jsonl", s)
            except Exception as e:
                append(
                    self.root / "telemetry_errors.jsonl",
                    dict(t=self.now(), error=repr(e)),
                )
                if self.server.ready.is_set():
                    try:
                        with self.server.http("/health", timeout=2):
                            pass
                    except OSError:
                        self.fail(f"engine health check failed: {e}")
            self.stop.wait(1)

    def lifecycle(self):
        path = self.root / "lifecycle.tsv"
        if not path.exists():
            return
        with path.open() as f:
            f.seek(self.file_offset)
            for line in f:
                if not line.endswith("\n"):
                    break
                tag, t, rid = line.strip().split(" ", 2)
                self.file_offset += len(line)
                at = float(t) - self.epoch
                if tag == "+":
                    self.obs.admitted[rid] = at
                elif tag == "-":
                    self.obs.finished[rid] = at
                elif tag == "r":
                    self.obs.preempts.append((at, rid))

    def view(self, parts, asof=None):
        self.lifecycle()
        return self.obs.view(parts, self.now() if asof is None else asof)

    def wait(self, t):
        if self.fault.wait(max(0, min(t, self.seconds) - self.now())):
            raise EngineError(self.reason)
        if t > self.seconds:
            raise Horizon()

    def start(self, trace):
        self.epoch = time.monotonic()
        self.server.watch(self.fail)
        self.obs.samples.append(self.metrics() | {"t": 0.0})
        self.producer = threading.Thread(target=self.stream, args=(trace,))
        self.sampler = threading.Thread(target=self.sample)
        self.sampler.start()
        self.producer.start()

    def finish(self):
        self.producer.join()
        self.stop.set()
        self.sampler.join()
        self.lifecycle()
