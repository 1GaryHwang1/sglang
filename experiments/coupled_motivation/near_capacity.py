"""Compare the C policies at roughly 90% of the measured decode throughput."""

import argparse
import json
from pathlib import Path

from metrics import score
from run import DEFAULT, run
from sweep import label
from traces import generate, sha, write

C_RATE = 1.32
C_TUNED = dict(chunk=2048, running=16, conservative=1.5)
C_CONFIGS = [
    DEFAULT | {"policy": policy} | knobs
    for knobs in ({}, C_TUNED)
    for policy in ("fcfs", "hrrn")
]


def benchmark(root):
    near = root / "C-near-capacity"
    trace = near / "traces" / "C-v3.jsonl"
    if not trace.exists():
        generate(trace.parent, "C", C_RATE, version=3)
    info = json.loads(trace.with_suffix(".json").read_text())
    assert info["rate"] == C_RATE and sha(trace) == info["sha256"]
    original = json.loads((root / "frozen.json").read_text())
    kv = original["kv"]
    manifest = {"kv": kv, "traces": {"C": info}}
    frozen = near / "frozen.json"
    if frozen.exists():
        assert json.loads(frozen.read_text()) == manifest
    else:
        write(frozen, manifest)
        trace.chmod(0o444)
        trace.with_suffix(".json").chmod(0o444)

    for config in C_CONFIGS:
        folder = near / "runs" / label(config)
        if not folder.exists():
            print(f"C at {C_RATE} req/s: {folder.name}", flush=True)
            run(near, trace, folder, kv, config)
        result = score(folder, near)
        assert (
            result["sha256"] == info["sha256"]
            and result["gpu"] == original["gpu"]["C"]
            and result["kv"] == kv
            and result["config"] == config
        )
        print(f"{folder.name}: {result['n']}/{info['requests']} validated", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    benchmark(parser.parse_args().root)
