"""Run the two GPU lanes with a barrier and an updated report after each batch."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import subprocess
import sys

from .eval_suite import DATA, require_space

BATCHES = [
    (
        "suite1_diurnal",
        "suite1-v2",
        (
            ("ours", "ours:no_history", "ours:no_drift_gate"),
            ("ours:no_whitebox", "ours:no_watchdog"),
        ),
    ),
    (
        "suite2_bailian",
        "suite2-main-v1",
        (("ours", "heuristic"), ("policy_only", "bandit")),
    ),
    ("suite1_diurnal", "suite1-v2", (("policy_only", "bandit"), ("heuristic",))),
]


def lane(suite, root, gpu, methods):
    for item in methods:
        method, _, ablation = item.partition(":")
        args = [
            sys.executable,
            "-m",
            "experiments.online_tuner.eval_suite",
            "--suite",
            suite,
            "--root",
            str(root),
            "--gpu",
            str(gpu),
            "--method",
            method,
        ]
        if ablation:
            args.append("--" + ablation.replace("_", "-"))
        for attempt in (1, 2):
            free = require_space()
            print(
                f"GPU {gpu} · {suite}/{item} · attempt {attempt} · {free / 1024**3:.1f} GiB free",
                flush=True,
            )
            status = subprocess.run(args).returncode
            if status == 0:
                break
        if status:
            raise RuntimeError(f"{suite}/{item} exited {status} twice")


def main():
    with (DATA / ".online-tuner-final.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for suite, name, lanes in BATCHES:
            root = DATA / name
            with ThreadPoolExecutor(2) as pool:
                workers = [
                    pool.submit(lane, suite, root, gpu, methods)
                    for gpu, methods in enumerate(lanes)
                ]
                try:
                    for worker in workers:
                        worker.result()
                finally:
                    pool.shutdown(wait=True)
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "experiments.online_tuner.final_report",
                            "--suite",
                            suite,
                        ],
                        check=True,
                    )


if __name__ == "__main__":
    main()
