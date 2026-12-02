"""Resume a two-GPU sweep from a calibrated immutable trace manifest."""

import argparse
import fcntl
import json
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from metrics import score
from run import DEFAULT, run
from traces import GPU, sha, write

POLICIES = ["fcfs", "hrrn", "shortest-prefill-first", "lpm", "lof"]
# Each row changes one bundle. Its FCFS control and both named policies share
# all knob values. Six measured configurations per regime, in addition to defaults.
DESIGN = {
    "A": [
        (dict(chunk=1024), ["shortest-prefill-first", "hrrn"]),
        (dict(chunk=8192, prefill=8192, running=64), ["shortest-prefill-first", "lpm"]),
    ],
    "B": [
        (dict(eviction="lfu"), ["lpm", "hrrn"]),
        (
            dict(running=16, chunk=2048, prefill=8192, eviction="lfu"),
            ["lpm", "shortest-prefill-first"],
        ),
    ],
    "C": [
        (dict(conservative=2.0), ["hrrn", "shortest-prefill-first"]),
        (dict(running=16, conservative=1.5, chunk=2048), ["hrrn", "lof"]),
    ],
    "D": [
        (dict(chunk=512, prefill=4096), ["shortest-prefill-first", "hrrn"]),
        (
            dict(chunk=512, prefill=4096, running=32, conservative=0.5, mixed=False),
            ["shortest-prefill-first", "lof"],
        ),
    ],
}
ROLES = ("Default-FCFS", "Default-HRRN", "Policy-Only", "Knobs-Only", "Coupled")
# Additional D interventions after selection disentangle the multi-knob D bundles.
D_SMALL = DEFAULT | dict(chunk=512, prefill=4096)
D_ABLATIONS = {
    "prefill": D_SMALL | dict(prefill=16384),
    "running": D_SMALL | dict(running=32),
    "mixed": D_SMALL | dict(mixed=False),
}


def configs(regime):
    rows = [DEFAULT | dict(policy=name) for name in POLICIES]
    for knobs, names in DESIGN[regime]:
        rows.extend(DEFAULT | knobs | dict(policy=name) for name in ["fcfs", *names])
    return rows


def label(c):
    return "-".join(
        map(
            str,
            [
                c["policy"],
                c["chunk"],
                c["prefill"],
                c["running"] or "auto",
                c["conservative"],
                c["eviction"],
                "mix" if c["mixed"] else "separate",
            ],
        )
    )


def checked(root, regime, c, repeat=False, ablation=False):
    # Local confirmations can start as soon as a single card finishes its scan.
    with (root / f"gpu-{GPU[regime]}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return checked_on_gpu(root, regime, c, repeat, ablation)


def checked_on_gpu(root, regime, c, repeat, ablation):
    f = json.loads((root / "frozen.json").read_text())
    folder = (
        root
        / ("confirm" if repeat else "ablation" if ablation else "runs")
        / regime
        / label(c)
    )
    if c == DEFAULT and not repeat:
        folder = root / f["baselines"][regime]
    if not folder.exists():
        try:
            run(
                root, root / "traces" / f["traces"][regime]["trace"], folder, f["kv"], c
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if not (folder / "failure.json").exists():
                raise
    if (folder / "failure.json").exists():
        log = (folder / "server.log").read_text(errors="replace")
        if "Scheduler watchdog timeout" in log:
            write(folder / "infeasible.json", dict(reason="Scheduler watchdog timeout"))
            print("watchdog timeout", regime, label(c), flush=True)
            return None
        reason = re.search(
            r"RuntimeError: Out of memory\. Try to lower your batch size\.\s*Try to allocate (\d+) tokens\.\s*Available full tokens: (\d+)",
            log,
        )
        if reason:
            write(
                folder / "infeasible.json",
                dict(
                    reason="KV allocation failed",
                    requested=int(reason[1]),
                    available=int(reason[2]),
                ),
            )
            print("infeasible", regime, label(c), reason.groups(), flush=True)
            return None
        raise RuntimeError(f"Inspect failed run {folder}")
    m = (
        score(folder, root)
        if not (folder / "metrics.json").exists()
        else json.loads((folder / "metrics.json").read_text())
    )
    assert (
        m["gpu"] == GPU[regime]
        and m["config"] == c
        and m["sha256"] == f["traces"][regime]["sha256"]
        and m["kv"] == f["kv"]
    )
    return m


def select(root, regime):
    candidates = configs(regime)
    return choose(candidates, [checked(root, regime, c) for c in candidates])


def choose(candidates, results):
    base = results[0]
    eligible = [
        m for m in results if m and m["throughput"] >= 0.95 * base["throughput"]
    ]

    def best(items):
        return min(items, key=lambda m: m["J2"])

    policy = best(
        [m for m in eligible if m["config"] in candidates[: len(POLICIES)]]
    )
    knobs = best([m for m in eligible if m["config"]["policy"] == "fcfs"])
    return dict(
        zip(
            ROLES,
            [
                DEFAULT,
                DEFAULT | {"policy": "hrrn"},
                policy["config"],
                knobs["config"],
                best(eligible)["config"],
            ],
        )
    )


def parallel(argv, fn):
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(fn, block) for block in argv]
        for t in tasks:
            t.result()


def scan(root, block):
    tasks = [(r, c) for r in block for c in configs(r) if c != DEFAULT]
    random.Random(42).shuffle(tasks)
    for r, c in tasks:
        print("scan", r, label(c), flush=True)
        checked(root, r, c)


def sweep(root):
    frozen = json.loads((root / "frozen.json").read_text())
    for r, info in frozen["traces"].items():
        assert sha(root / "traces" / info["trace"]) == info["sha256"]

    parallel(("AB", "CD"), lambda block: scan(root, block))
    winners = {r: select(root, r) for r in GPU}
    write(root / "selected.json", winners)

    def validate(block):
        for r in block:
            for table in winners.values():
                checked(root, r, table["Coupled"])
            seen = set()
            for k in ("Coupled", "Policy-Only", "Default-FCFS"):
                c = winners[r][k]
                if label(c) not in seen:
                    print("confirmation", r, label(c), flush=True)
                    checked(root, r, c, repeat=True)
                    seen.add(label(c))
            if r == "D":
                for c in D_ABLATIONS.values():
                    print("single-knob ablation", r, label(c), flush=True)
                    checked(root, r, c, ablation=True)

    parallel(("AB", "CD"), validate)
    write(root / "validation_complete.json", {"regimes": list(GPU), "kv": frozen["kv"]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--scan-block",
        choices=("AB", "CD"),
        help="Resume one GPU's calibration-frozen scan",
    )
    args = p.parse_args()
    if args.scan_block:
        scan(args.root, args.scan_block)
    else:
        sweep(args.root)
