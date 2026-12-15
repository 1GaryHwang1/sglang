"""Run the Score30 offline gate and the five frozen-trace v4 GPU replays."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import subprocess
import sys

from .deb import ACCEPT
from .eval_suite import DATA, read, require_space

ROOT = DATA / "suite1-v4"
BAILIAN = DATA / "suite2-v4"
CALIBRATION = DATA / "aa-calibration-20261205-202508"
LANES = (
    (
        (ROOT, "--replicate", "1"),
        (ROOT, "--no-whitebox"),
        (BAILIAN, "--replicate", "1"),
    ),
    ((ROOT, "--replicate", "2"), (ROOT, "--no-history")),
)


def offline():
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
    out = ROOT / "aa-replay"
    subprocess.run(
        [
            sys.executable,
            "experiments/aa_calibration/decisions.py",
            str(CALIBRATION),
            "--output",
            str(out),
        ],
        check=True,
    )
    pairs = [
        w
        for w in read(out / "decisions.json")
        if (w["width"], w["unit"], w["delta"], w["margin"])
        == (120, "token", 0.01, 0.10)
    ]
    if len(pairs) != 18 or any(
        w["decision"] in ACCEPT or w["decision"] in ("incomparable", "inconclusive")
        for w in pairs
    ):
        raise ValueError("A/A calibration gate failed")
    print("18/18 A/A pairs comparable; zero false acceptances", flush=True)


def run_lane(gpu, schedule):
    for root, *flags in schedule:
        require_space()
        suite = "suite1_diurnal" if root == ROOT else "suite2_bailian"
        args = [
            sys.executable,
            "-m",
            "experiments.online_tuner.eval_suite",
            "--gpu",
            str(gpu),
            "--suite",
            suite,
            "--root",
            str(root),
            "--method",
            "ours",
            "--temperature",
            "0",
            "--model",
            "gpt-6.2-sol",
            *flags,
        ]
        print(f"GPU {gpu} {suite} {flags}", flush=True)
        for attempt in (1, 2):
            if subprocess.run(args).returncode == 0:
                break
            if attempt == 2:
                raise RuntimeError(f"GPU {gpu} {suite} {flags}: two failed attempts")


def main():
    ROOT.mkdir(exist_ok=True)
    with (ROOT / ".batch.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline()
        with ThreadPoolExecutor(2) as pool:
            workers = [
                pool.submit(run_lane, gpu, lane) for gpu, lane in enumerate(LANES)
            ]
            for worker in workers:
                worker.result()
        subprocess.run(
            [sys.executable, "-m", "experiments.online_tuner.v4_report"], check=True
        )


if __name__ == "__main__":
    main()
