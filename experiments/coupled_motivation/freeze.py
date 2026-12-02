"""Verify completed calibration runs and freeze their exact request streams."""

import argparse
import json
from pathlib import Path
from metrics import score
from traces import GPU, sha, write


def freeze(root, folders):
    manifest = root / "frozen.json"
    results = {}
    info = {}
    paths = {}
    for regime, folder in zip(GPU, folders, strict=True):
        run = root / "calibration" / folder
        launch = json.loads((run / "launch.json").read_text())
        m = score(run, root)
        assert m["regime"] == regime and m["gpu"] == GPU[regime]
        results[regime] = m
        info[regime] = launch["trace"]
        paths[regime] = str(run.relative_to(root))
    a, b, c, d = results.values()
    kv = a["kv"]
    assert all(r["kv"] == kv for r in results.values())
    other = 131072 if kv == 65536 else 65536
    big = score(root / "calibration" / f"B-{other}-v{info['B']['version']}", root)
    checks = {
        "A_prefill_queue_without_retract": a["waiting_peak"] >= 5
        and a["kv_usage"] < 0.70
        and a["kv_usage_peak"] < 0.90
        and a["retract"] == 0,
        "B_resident_prefix_capacity": b["hot_prefix_hit"] + 0.10 < big["hot_prefix_hit"]
        and b["hot_prefix_hit"] < 0.90,
        "C_decode_retract": c["kv_usage_peak"] >= 0.90 and c["retract_rounds"] >= 2,
        "D_decode_interference": d["running_p95"] >= 8
        and d["near_itl_p99"] > 1.20 * d["other_itl_p99"],
    }
    if not all(checks.values()):
        raise ValueError(checks)
    f = dict(kv=kv, traces=info, baselines=paths, gpu=GPU, calibration_checks=checks)
    if manifest.exists() and json.loads(manifest.read_text()) != f:
        raise ValueError("Conflicting freeze")
    write(manifest, f)
    for t in info.values():
        path = root / "traces" / t["trace"]
        assert sha(path) == t["sha256"]
        path.chmod(0o444)
        path.with_suffix(".json").chmod(0o444)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("baselines", nargs=4, metavar="CALIBRATION_DIRECTORY")
    a = p.parse_args()
    freeze(a.root, a.baselines)
