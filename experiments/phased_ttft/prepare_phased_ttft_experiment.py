"""Prepare an isolated baseline experiment for known-time policy switching."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import tempfile


TOOLS = Path(__file__).resolve().parent


def prepare(reference, baseline, results):
    original = json.loads((reference / "experiment-plan.json").read_text())
    for name, expected in original["source_hashes"].items():
        assert hashlib.sha256((baseline / name).read_bytes()).hexdigest() == expected, name
    root = Path(tempfile.mkdtemp(prefix="ttft-phased-gpu0-", dir=results))
    shutil.copytree(baseline / "python", root / "source/python", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(reference / "tools", root / "tools", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(TOOLS / "run_phased_ttft.py", root / "tools/run_phased_ttft.py")
    helper = root / "source/python/sglang/srt/managers/phased_ttft_policy.py"
    shutil.copy2(TOOLS / "phased_ttft_policy.py", helper)
    scheduler = root / "source/python/sglang/srt/managers/scheduler.py"
    text = scheduler.read_text()
    needle = "    ) -> NextBatchPlan:\n        self.process_pending_chunked_abort()"
    assert text.count(needle) == 1
    text = text.replace(needle, "    ) -> NextBatchPlan:\n        from sglang.srt.managers.phased_ttft_policy import maybe_switch_phase\n\n        maybe_switch_phase(self, running_batch, last_batch)\n        self.process_pending_chunked_abort()")
    ast.parse(text)
    scheduler.write_text(text)
    client = root / "tools/run_trace_benchmark.py"
    text = client.read_text().replace('"hrrn", "uniboost-ada")', '"hrrn", "uniboost-ada", "phased-ttft")')
    needle = "        self.save_metadata()\n        self.monitor_task = asyncio.create_task(self.sample_loads())"
    assert text.count(needle) == 1
    text = text.replace(needle, '''        self.save_metadata()
        import os
        clock_name = os.environ.get("SGLANG_TTFT_MEASUREMENT_CLOCK")
        if clock_name:
            clock = Path(clock_name)
            temporary = clock.with_suffix(".tmp")
            write_json(temporary, {"monotonic": self.epoch, "time_utc": self.metadata["measurement_started_at"]})
            temporary.replace(clock)
        self.monitor_task = asyncio.create_task(self.sample_loads())''')
    needle = '    expected_policy = "uniboost" if args.policy == "uniboost-ada" else args.policy'
    assert text.count(needle) == 1
    text = text.replace(needle, '''    if args.policy == "phased-ttft":
        if len(states) != 1 or states[0]["schedule_policy"] not in ("shortest-prefill-first", "hrrn", "uniboost"):
            raise ValueError("Unexpected active policy for phased-ttft")
        return info
''' + needle)
    ast.parse(text)
    client.write_text(text)
    assert '"phased-ttft"' in text.split("def policy_name", 1)[0]

    plan = dict(original)
    plan.update(
        source_kind="baseline snapshot with experiment-only phase switch before batch planning",
        base_source_hashes=original["source_hashes"],
        source_hashes={name: hashlib.sha256((root / "source" / name).read_bytes()).hexdigest() for name in original["source_hashes"]},
        reference_directory=str(reference), policies=["phased-ttft"],
        tools_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (root / "tools").glob("*.py")},
        phase_schedule=[{"at_s": 0, "policy": "shortest-prefill-first"}, {"at_s": 120, "policy": "hrrn"}, {"at_s": 240, "policy": "uniboost-ada"}],
        uniboost_state="initialized at entry to high; gamma=10, gamma-Ada enabled",
    )
    plan["source_hashes"][str(helper.relative_to(root / "source"))] = hashlib.sha256(helper.read_bytes()).hexdigest()
    (root / "experiment-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    smoke = root / "smoke"
    smoke.mkdir()
    smoke_plan = dict(plan)
    # Source is mounted at the same /experiment/source path in each container.
    (smoke / "experiment-plan.json").write_text(json.dumps(smoke_plan, indent=2) + "\n")
    container = "sglang-" + root.name
    for label, output, extra in (("start", root, []), ("start_smoke", smoke, ["--smoke"])):
        command = [
            "docker", "run", "-d", "--name", container + ("-smoke" if extra else ""),
            "--gpus", "device=0", "--ipc=host", "--cap-add", "SYS_PTRACE", "--ulimit", "core=0",
            "--security-opt", "seccomp=unconfined", "--security-opt", "apparmor=unconfined",
            "-e", "PYTHONPATH=/experiment/source/python", "-e", "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python",
            "-e", "SGLANG_RUST_BUILD_MODE=never",
            "-v", f"{output}:/experiment", "-v", f"{root / 'source'}:/experiment/source:ro",
            "-v", f"{root / 'tools'}:/experiment/tools:ro", "-v", f"{reference}:/reference:ro",
            "-v", "/home/hrx/huggingface/Qwen3-0.6B:/models/Qwen3-0.6B:ro",
            "-w", "/experiment", original["image"], "python", "-u", "/experiment/tools/run_phased_ttft.py", *extra,
        ]
        (root / f"{label}.sh").write_text("#!/usr/bin/env bash\nset -e\n" + shlex.join(command) + "\n")
    (results / "ttft-phased-latest.txt").write_text(str(root) + "\n")
    print(root)
    print(container)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("/home/hrx/sglang-trace-results/ttft-baseline-gpu0-wib9csnt"))
    parser.add_argument("--baseline", type=Path, default=Path("/home/hrx/sglang-trace-results/regime-baseline-gpu1-496ao0tp/source"))
    parser.add_argument("--results", type=Path, default=Path("/home/hrx/sglang-trace-results"))
    args = parser.parse_args()
    prepare(args.reference, args.baseline, args.results)


if __name__ == "__main__":
    main()
