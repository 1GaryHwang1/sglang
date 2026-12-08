"""Run one clean, static GPU configuration and measure the drained arrival cohorts."""

import argparse
import json
from pathlib import Path

from experiments.coupled_motivation.traces import sha, write
from .agent import DEFAULT
from .observation import q
from .server import Server
from .traffic import Traffic

CONFIGS = {
    "default": DEFAULT,
    "hrrn": DEFAULT
    | dict(schedule_policy="hrrn", chunked_prefill_size=1024, max_prefill_tokens=8192),
    "spf": DEFAULT | dict(schedule_policy="spf", chunked_prefill_size=1024),
    "spf16": DEFAULT
    | dict(
        schedule_policy="spf",
        chunked_prefill_size=2048,
        max_prefill_tokens=8192,
        max_running_requests=16,
        radix_eviction_policy="lfu",
    ),
    "spf32": DEFAULT
    | dict(
        schedule_policy="spf",
        chunked_prefill_size=2048,
        max_prefill_tokens=8192,
        max_running_requests=32,
        radix_eviction_policy="lfu",
    ),
}
for cap in (32, 64, 2048):
    CONFIGS[f"d{cap}"] = DEFAULT | dict(
        chunked_prefill_size=512,
        max_prefill_tokens=4096,
        max_running_requests=cap,
        enable_mixed_chunk=False,
    )


def client_load(intervals, workers):
    # Count requests still outstanding at each offered arrival, including
    # requests waiting for a free HTTP worker.
    active = peak = queued = 0
    for _, change in sorted(
        (t, sign) for start, end in intervals for t, sign in ((start, 1), (end, -1))
    ):
        if change > 0 and active >= workers:
            queued += 1
        active += change
        peak = max(peak, active)
    return dict(
        peak_outstanding=peak, arrivals_above_worker_limit=queued, max_workers=workers
    )


def trace_rows(trace):
    with trace.open() as stream:
        yield from map(json.loads, stream)


def score_run(traffic, trace, info):
    seconds, workers = info["seconds"], info["max_workers"]
    expected = {}
    arrival_lag = []
    for row in trace_rows(trace):
        if row["rid"] in expected:
            raise ValueError("duplicate RID")
        expected[row["rid"]] = row["output_length"]
        if row["rid"] in traffic.obs.admitted:
            arrival_lag.append(
                traffic.obs.admitted[row["rid"]] - row["timestamp"] / 1000
            )
    if (
        traffic.failed
        or traffic.success != len(expected)
        or traffic.fault.is_set()
        or expected.keys() != traffic.obs.finished.keys()
        or expected.keys() != traffic.obs.admitted.keys()
        or any(traffic.obs.requests[r].out != n for r, n in expected.items())
    ):
        raise ValueError(
            f"request integrity failure: {traffic.success}/{len(expected)}: {traffic.reason}"
        )

    def measure(a, b, asof=None):
        v = traffic.view(((a, b),), asof)
        return dict(
            start=a,
            end=b,
            phi=v["phi"],
            **v["e"],
            breaches=sorted(v["score"].flags()),
            severity=v["score"].severity(),
        )

    result = dict(
        **info,
        n=len(expected),
        failed=traffic.failed,
        client=client_load(
            ((r.start, r.end) for r in traffic.obs.requests.values()), workers
        ),
        admission_lag_p99_s=q(arrival_lag, 0.99),
        admission_lag_max_s=max(arrival_lag),
        drain=max(0, max(r.end for r in traffic.obs.requests.values()) - seconds),
        overall=measure(0, seconds),
        segments=[measure(a, min(seconds, a + 300)) for a in range(0, seconds, 300)],
        guards=[measure(b - 120, b, b) for b in range(120, seconds + 1, 120)],
    )
    manifest = trace.with_name("manifest.json")
    if manifest.exists():
        meta = json.loads(manifest.read_text())
        result["stages"] = {
            stage["name"]: measure(*stage["seconds"])
            for stage in meta.get("stages", ())
        }
        if spike := meta.get("spike"):
            a, b = spike["seconds"]
            span = b - a
            result["spike_windows"] = [
                measure(a - span, a),
                measure(a, b),
                measure(b, b + span),
            ]
    return result


def run(trace, output, config, gpu, seconds, workers=256):
    output.mkdir(parents=True, exist_ok=False)
    server = Server(output, gpu, 32180 + gpu)
    traffic = Traffic(
        server, output, 120, seconds, request_timeout=seconds + 300, max_workers=workers
    )
    info = dict(
        trace=str(trace.resolve()),
        trace_sha256=sha(trace),
        config=CONFIGS[config],
        config_name=config,
        gpu=gpu,
        seconds=seconds,
        max_workers=workers,
    )
    write(output / "run.json", info)
    try:
        server.start()
        write(output / "static_config.json", server.switch(CONFIGS[config]))
        traffic.start(trace)
        try:
            traffic.wait(seconds)
        except Exception:
            traffic.stop.set()
            raise
        finally:
            traffic.finish()
        result = score_run(traffic, trace, info)
        write(output / "result.json", result)
    except Exception as exc:
        write(
            output / "failure.json",
            dict(
                **info, completed=traffic.success, failed=traffic.failed, error=str(exc)
            ),
        )
        raise
    finally:
        server.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("config", choices=CONFIGS)
    p.add_argument("gpu", type=int)
    p.add_argument("seconds", type=int)
    p.add_argument(
        "--workers", type=int, default=256, help="maximum simultaneous client streams"
    )
    a = p.parse_args()
    run(a.trace, a.output, a.config, a.gpu, a.seconds, a.workers)
