"""Run one lane of the Suite 1 main comparison, preserving runs across reconnects."""

import argparse
import subprocess
import sys

from .eval_suite import DATA, ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, choices=[0, 1], required=True)
    gpu = p.parse_args().gpu
    lanes = [
        [
            ("ours",),
            ("policy_only",),
            ("static_cfg", "--static-name", "hrrn"),
            ("per_stage_oracle",),
        ],
        [
            (
                "static_default",
                "--reuse-default",
                str(DATA / "benchmarks-v1/runs/diurnal-default"),
            ),
            ("heuristic",),
            ("bandit",),
            ("static_cfg", "--static-name", "spf32"),
            ("static_cfg", "--static-name", "d64"),
        ],
    ]
    failed = []
    for method, *options in lanes[gpu]:
        cmd = [
            sys.executable,
            "-m",
            "experiments.online_tuner.eval_suite",
            "--gpu",
            str(gpu),
            "--root",
            str(ROOT),
            "--method",
            method,
            *options,
        ]
        print(" ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode:
            failed.append([method, *options])
    subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.online_tuner.eval_report",
            "--root",
            str(ROOT),
        ],
        check=True,
    )
    if failed:
        raise SystemExit(f"Unfinished runs: {failed}")


if __name__ == "__main__":
    main()
