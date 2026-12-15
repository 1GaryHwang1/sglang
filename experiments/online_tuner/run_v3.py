"""Reproduce the active-prefix audit, four long replays, and fixed-candidate pairs."""

import fcntl
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from math import hypot

from experiments.coupled_motivation.traces import write
from .benchmark_drift import scan
from .eval_report import rows
from .eval_suite import DATA, frozen, require_space
from .observation import shift

ROOT = DATA / "suite1-v3"
MICRO = DATA / "micro-ablations-v1"


def audit():
    old = rows(DATA / "suite1-v2/ours/windows.jsonl")
    pair = [
        next(w for w in old if w["label"] == label and 1945 < w["t"] < 1947)
        for label in ("baseline", "trial")
    ]
    for suite in ("suite1_diurnal", "suite2_bailian"):
        trace, manifest = frozen(suite)
        parts = [w["parts"][0] for w in pair] if suite == "suite1_diurnal" else []
        path = ROOT / (suite + "-drift.json")
        result = scan(trace.parent, path, parts)
        result["trace_sha256"] = manifest["sha256"]
        if parts:
            # Keep all five other v2 measured coordinates fixed to isolate eta's contribution.
            result["v2_pair"] = [w["phi"] for w in pair]
            corrected = [
                w["phi"][:5] + [new["phi"][-1]]
                for w, new in zip(pair, result["additional_windows"], strict=True)
            ]
            result["old_verify_norm"] = hypot(*shift(*(w["phi"] for w in pair)))
            result["corrected_verify_norm"] = hypot(*shift(*corrected))
        write(path, result)
        print(
            suite, "trigger seconds", [w["end"] for w in result["triggers"]], flush=True
        )


def run_module(module, *args):
    subprocess.run(
        [sys.executable, "-m", "experiments.online_tuner." + module, *args], check=True
    )


def long_lane(gpu, options):
    for option in options:
        for attempt in (1, 2):
            require_space()
            try:
                run_module(
                    "eval_suite",
                    "--gpu",
                    str(gpu),
                    "--method",
                    "ours",
                    "--root",
                    str(ROOT),
                    *option,
                )
                break
            except subprocess.CalledProcessError:
                if attempt == 2:
                    raise


def main():
    ROOT.mkdir(exist_ok=True)
    with (DATA / ".online-tuner-v3.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require_space()
        with (ROOT / "unit-tests.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "-v",
                    "experiments.online_tuner.test_online_tuner",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        audit()
        with ThreadPoolExecutor(2) as pool:
            tasks = [
                pool.submit(long_lane, 0, [("--replicate", "1"), ("--replicate", "2")]),
                pool.submit(long_lane, 1, [("--no-whitebox",), ("--no-history",)]),
            ]
            for task in tasks:
                task.result()
        run_module("micro_ablations")
        run_module("v3_report")


if __name__ == "__main__":
    main()
