"""Run SPF -> HRRN -> UniBoost gamma-Ada on the existing TTFT trace.

Use the isolated baseline copy prepared by prepare_phased_ttft_experiment.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading

from run_ttft_suite import Suite, write_json
from summarize_ttft_benchmark import summarize


LABEL = "phased-ttft"


class PhasedSuite(Suite):
    def launch(self, policy):
        self.state["current_policy"] = LABEL
        return super().launch(policy)

    def replay(self, policy, trace, destination, server):
        clock = self.root / "measurement-epoch.json"
        clock.unlink(missing_ok=True)
        (self.root / "switch-events.jsonl").unlink(missing_ok=True)
        return super().replay(LABEL, trace, destination, server)


def validate_switches(path, phase_seconds):
    events = [json.loads(line) for line in path.open() if line.strip()]
    assert [event["policy"] for event in events] == ["shortest-prefill-first", "hrrn", "uniboost-ada"], events
    for index, event in enumerate(events):
        assert event["target_elapsed_s"] == index * phase_seconds
        assert 0 <= event["actual_elapsed_s"] - event["target_elapsed_s"] < 5, event
    assert all(a["processed_tokens"] <= b["processed_tokens"] for a, b in zip(events, events[1:]))
    return events


def main():
    import sglang

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/experiment"))
    parser.add_argument("--reference-dir", type=Path, default=Path("/reference"))
    parser.add_argument("--smoke", action="store_true")
    cli = parser.parse_args()
    root, reference = cli.output_dir, cli.reference_dir
    plan = json.loads((root / "experiment-plan.json").read_text())
    assert str(root / "source/python") in str(Path(sglang.__file__).resolve())
    for name, expected in plan["source_hashes"].items():
        assert hashlib.sha256((root / "source" / name).read_bytes()).hexdigest() == expected, name
    manifest = json.loads((reference / "workload/manifest.json").read_text())
    trace = reference / "workload/trace.jsonl"
    assert hashlib.sha256(trace.read_bytes()).hexdigest() == manifest["trace_sha256"]
    phase_seconds = manifest["phase_seconds"]
    if cli.smoke:
        # Exercise real overlap switching with exact prompt IDs and a short run.
        rows = [json.loads(line) for line in trace.open()]
        selected = [next(row for row in rows if row["request_class"] == kind)
                    for kind in ("cold-short", "shared-short", "cold-long", "shared-long")]
        smoke = []
        for index in range(12):
            row = dict(selected[index % 4], timestamp=index * 700, output_length=64)
            smoke.append(row)
        trace = root / "smoke-trace.jsonl"
        trace.write_text("".join(json.dumps(row) + "\n" for row in smoke))
        phase_seconds = 3
    config = {
        "clock_path": str(root / "measurement-epoch.json"),
        "events_path": str(root / "switch-events.jsonl"), "phase_seconds": phase_seconds,
    }
    write_json(root / "phase-config.json", config)
    os.environ["SGLANG_TTFT_PHASE_CONFIG"] = str(root / "phase-config.json")
    os.environ["SGLANG_TTFT_MEASUREMENT_CLOCK"] = config["clock_path"]
    args = argparse.Namespace(
        model=Path("/models/Qwen3-0.6B"), engine_source=root / "source/python",
        output_dir=root, gpu_uuid=plan["gpu_uuid"], physical_gpu=0,
        phase_seconds=phase_seconds, base_url="http://127.0.0.1:30000",
    )
    suite = PhasedSuite(args)
    suite.state.update(status="running", current_policy=LABEL)
    monitor = threading.Thread(target=suite.monitor, daemon=True)
    monitor.start()
    try:
        result = suite.run("shortest-prefill-first", trace, root / "runs" / LABEL)
        metadata_path = root / "runs" / LABEL / "run.json"
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        if result["status"] == "complete":
            events = validate_switches(root / "switch-events.jsonl", phase_seconds)
            assert metadata["successful_requests"] == (12 if cli.smoke else manifest["requests"])
            metadata.update(policy_schedule=events, experiment_kind="known-time phase switching", engine_source_kind="baseline with phase-switch hook")
            write_json(metadata_path, metadata)
            suite.emit("switches_verified", events=events)
        else:
            events = []
        if not cli.smoke:
            comparison_runs = root / "comparison-runs"
            comparison_runs.mkdir()
            for run in sorted((reference / "runs").iterdir()):
                if (run / "run.json").exists():
                    shutil.copytree(run, comparison_runs / run.name)
            if metadata_path.exists():
                shutil.copytree(metadata_path.parent, comparison_runs / LABEL)
            combined = root / "comparison-gpu-samples.jsonl"
            with combined.open("w") as output:
                output.write((reference / "gpu-samples.jsonl").read_text())
                output.write((root / "gpu-samples.jsonl").read_text())
            summarize(comparison_runs, root / "comparison", reference / "workload/manifest.json", combined)
            report_path = root / "comparison/ttft-comparison.md"
            report = report_path.read_text()
            note = [
                "## 分阶段策略实验", "",
                "phased-ttft：0–120 秒 SPF；120–240 秒 HRRN；240 秒起 UniBoost gamma-Ada。",
                "使用与固定策略相同的 1140 条轨迹，GPU 0、seed 42、CUDA Graph 和 overlap 开启。",
                "在构建下一批次前切换；保留 waiting、running、chunk、KV 缓存和在途计算，阶段之间不重启或 flush。",
                "UniBoost 进入 high 阶段时从 gamma=10 开始自适应，完成于此后的请求贡献样本。",
                "这是已知阶段边界的实验，尚不是根据在线观测自主决策的 agent。", "",
                "| 阶段 | 策略 | 目标时间 s | 实际时间 s | waiting | running | 在途结果数 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
            for event in events:
                note.append(f"| {event['phase']} | {event['policy']} | {event['target_elapsed_s']} | {event['actual_elapsed_s']:.3f} | {event['waiting']} | {event['running']} | {event['pending_results']} |")
            report_path.write_text(report + "\n" + "\n".join(note) + "\n")
        status = "complete" if result["status"] == "complete" else "failed"
        if status == "complete" and result.get("quality_status") == "host_oom":
            status = "complete_with_quality_warnings"
        suite.state.update(status=status, phase="finished")
        suite.emit("suite_finished")
        if result["status"] != "complete":
            raise RuntimeError(result["reason"])
    except BaseException as error:
        suite.state.update(status="failed", phase="finished")
        suite.emit("suite_failed", reason=str(error))
        raise
    finally:
        suite.done.set()
        monitor.join(timeout=10)
        suite.nvml.nvmlShutdown()
        for directory, subdirs, files in os.walk(root):
            if Path(directory) == root:
                subdirs[:] = [name for name in subdirs if name not in ("source", "tools")]
            os.chown(directory, 1012, 1012)
            for name in files:
                os.chown(Path(directory) / name, 1012, 1012)


if __name__ == "__main__":
    main()
