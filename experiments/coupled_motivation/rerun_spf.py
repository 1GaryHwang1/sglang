"""Replay the SPF arms that exhausted KV, with the newer engine checkout."""

import argparse
import json
import subprocess
import time
from pathlib import Path

from metrics import score
from run import IMAGE, run
from traces import GPU, write


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def rerun(root, engine, regime):
    revision = output("git", "-C", engine, "rev-parse", "HEAD")
    env = json.loads((root / "environment.json").read_text())
    assert output("docker", "image", "inspect", "--format", "{{.Id}}", IMAGE) == env["image"]
    for fix in ("00752f2600", "c7e8a6ea18"):
        subprocess.run(["git", "-C", engine, "merge-base", "--is-ancestor", fix, revision], check=True)
    gpu = str(GPU[regime])
    uuid = output("nvidia-smi", "-i", gpu, "--query-gpu=uuid", "--format=csv,noheader")
    assert uuid == env["gpu"][int(gpu)].split(", ")[1]
    dest = root / f"spf-rerun-{revision[:10]}" / regime
    dest.mkdir(parents=True, exist_ok=True)
    cases = sorted((root / "runs" / regime).glob("shortest-prefill-first-*/infeasible.json"))
    assert len(cases) == {"B": 2, "D": 1}[regime]
    outcomes = {}
    for failure in cases:
        old = failure.parent
        folder = dest / old.name
        prior = json.loads((old / "launch.json").read_text())
        settings = json.loads((old / "server_info.json").read_text())
        if not folder.exists():
            print(f"{old.name}: waiting for GPU {gpu}", flush=True)
            while output("nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits"):
                time.sleep(30)
            print(f"{old.name}: starting", flush=True)
        try:
            if not folder.exists():
                run(root, root / "traces" / prior["trace"]["trace"], folder, prior["kv"],
                    prior["config"], engine_repo=engine, reference_settings=settings)
            result = score(folder, root)
            outcomes[old.name] = {"status": "validated", "requests": result["n"]}
        except Exception as exc:
            outcomes[old.name] = {"status": "failed", "error": str(exc)}
        print(old.name, outcomes[old.name], flush=True)
        write(dest / "outcomes.json", outcomes)
    return all(row["status"] == "validated" for row in outcomes.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("regime", choices=["B", "D"])
    p.add_argument("--engine", type=Path, default=Path("/home/hrx/sglang-baseline"))
    args = p.parse_args()
    raise SystemExit(0 if rerun(args.root, args.engine, args.regime) else 1)
