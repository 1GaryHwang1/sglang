"""Report TTFT by load, request class, prompt length and uncached-token count."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import summarize_trace_benchmark as base


def length_bucket(tokens):
    if tokens <= 1024:
        return "<=1024"
    if tokens <= 8192:
        return "1025-8192"
    return ">8192"


def ttft_table(rows):
    lines = [
        "| 策略 | 成功数 | 平均 TTFT ms | P95 TTFT ms | P99 TTFT ms | 最大 TTFT ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        values = [base.formatted(row[f"ttft_ms_{stat}"]) for stat in ("mean", "p95", "p99", "max")]
        lines.append(f"| {row['policy']} | {row['successful_requests']} | " + " | ".join(values) + " |")
    return lines + [""]


def summarize(result_root, output, manifest_path, gpu_samples=None):
    manifest = json.loads(manifest_path.read_text())
    run_dirs = sorted(path.parent for path in result_root.glob("*/run.json"))
    complete = []
    statuses, groups, pressure, hardware = [], [], [], []
    for run in run_dirs:
        metadata = json.loads((run / "run.json").read_text())
        rows = base.read_jsonl(run / "requests.jsonl")
        base.validate_records(rows, metadata)
        statuses.append({
            "policy": metadata["policy"], "status": metadata["status"],
            "quality_status": metadata.get("quality_status", "not_recorded"),
            "planned": metadata["planned_requests"],
            "successful": sum(row["success"] for row in rows),
            "failed": sum(not row["success"] for row in rows),
            "unrecorded": metadata["planned_requests"] - len(rows),
        })
        if metadata["status"] != "complete" or metadata.get("quality_status") == "host_oom":
            continue
        complete.append(run)
        buckets = defaultdict(list)
        for row in rows:
            phase = row["phase"]
            for scope in ("all", phase):
                buckets[(scope, "all", "all")].append(row)
                buckets[(scope, "request_class", row["request_class"])].append(row)
                buckets[(scope, "input_tokens", length_bucket(row["input_tokens"]))].append(row)
                uncached = max(0, row["input_tokens"] - (row["cached_tokens"] or 0))
                buckets[(scope, "uncached_tokens", length_bucket(uncached))].append(row)
        for (phase, dimension, cohort), members in buckets.items():
            groups.append({
                "policy": metadata["policy"], "phase": phase,
                "dimension": dimension, "cohort": cohort,
                **base.request_metrics(members),
            })
        samples = base.read_jsonl(run / "loads.jsonl")
        for phase in manifest["phases"]:
            selected = [s for s in samples if phase["start_s"] <= s["time_s"] < phase["end_s"]]
            loads = [load for s in selected for load in s.get("data", {}).get("loads", [])]
            pressure.append({
                "policy": metadata["policy"], "phase": phase["phase"],
                "target_rps": phase["actual_rps"], "samples": len(selected),
                "sample_errors": sum("error" in s for s in selected),
                "waiting_nonempty_ratio": sum(load["num_waiting_reqs"] > 0 for load in loads) / len(loads) if loads else None,
                **base.distribution((load["num_waiting_reqs"] for load in loads), "waiting"),
                **base.distribution((load["token_usage"] for load in loads), "kv_usage"),
            })
    output.mkdir(parents=True, exist_ok=True)
    if complete:
        base.summarize(complete, output, window_override=manifest["phase_seconds"])
    base.write_csv(output / "ttft_cohorts.csv", groups)
    base.write_csv(output / "queue_pressure.csv", pressure)
    if gpu_samples and gpu_samples.exists():
        by_policy = defaultdict(list)
        for sample in base.read_jsonl(gpu_samples):
            if sample["phase"] == "replay":
                by_policy[sample["policy"]].append(sample)
        for policy, samples in by_policy.items():
            hardware.append({
                "policy": policy, "physical_gpu": samples[0]["physical_gpu"],
                "gpu_uuid": samples[0]["gpu_uuid"], "samples": len(samples),
                "mean_temperature": sum(s["temperature"] for s in samples) / len(samples),
                "mean_sm_clock": sum(s["sm_clock"] for s in samples) / len(samples),
                "thermal_samples": sum(s["thermal_slowdown"] for s in samples),
            })
    report = [
        "# TTFT 调度对照", "",
        "主指标：平均 TTFT、P95/P99 TTFT、最大 TTFT；同时检查长输入请求。", "",
        "每策略一次，CUDA Graph 和 overlap 开启，同一张 GPU、同一份 trace。",
        "low/medium/high 表示到达率相对 FCFS 校准吞吐的 0.5/0.9/1.25 倍；实际拥塞程度以队列观测为准。",
        "持续回放三档负载，保留缓存和在途请求；高负载阶段结束后继续等待全部请求完成。",
        "小于 100 条的组，其 P99 接近最大值，作为初步观察；每表都列出样本数。",
        "uncached_tokens 是客户端 input_tokens-cached_tokens 的分组近似，不是引擎精确计算时长。",
        "原生 SPF 包含 chunk prefill 预算预留，因此策略比较也包含这部分行为。", "",
        "## 完整性", "",
        "| 策略 | 状态 | 环境标记 | 成功/计划 | 失败 | 未记录 |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in statuses:
        report.append(f"| {row['policy']} | {row['status']} | {row['quality_status']} | {row['successful']}/{row['planned']} | {row['failed']} | {row['unrecorded']} |")
    report += ["", "仅完整成功且未标记 host_oom 的运行进入以下对比。host_oom 表示回放期间宿主机 OOM 计数增加，原始数据保留。", "", "## 总体", ""]
    report += ttft_table([r for r in groups if r["phase"] == "all" and r["dimension"] == "all"])
    for phase in ["all", *[p["phase"] for p in manifest["phases"]]]:
        if phase != "all":
            report += [f"## 到达负载：{phase}", ""]
            report += ttft_table([r for r in groups if r["phase"] == phase and r["dimension"] == "all"])
        for dimension in ("request_class", "input_tokens", "uncached_tokens"):
            cohorts = sorted({r["cohort"] for r in groups if r["phase"] == phase and r["dimension"] == dimension})
            for cohort in cohorts:
                report += [f"### {phase} / {dimension}: {cohort}", ""]
                report += ttft_table([r for r in groups if r["phase"] == phase and r["dimension"] == dimension and r["cohort"] == cohort])
    report += [
        "## 实际队列与 KV 压力", "",
        "| 策略 | 到达档位 | 请求/s | waiting>0 采样占比 | waiting P95 | waiting 最大值 | KV 使用率最大值 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in pressure:
        values = [base.formatted(row[k]) for k in ("target_rps", "waiting_nonempty_ratio", "waiting_p95", "waiting_max", "kv_usage_max")]
        report.append(f"| {row['policy']} | {row['phase']} | " + " | ".join(values) + " |")
    report += ["", "## GPU 观测", "", "| 策略 | GPU | 平均温度 ℃ | 平均 SM MHz | 热降频样本/采样数 |", "| --- | ---: | ---: | ---: | ---: |"]
    for row in hardware:
        report.append(f"| {row['policy']} | {row['physical_gpu']} | {row['mean_temperature']:.1f} | {row['mean_sm_clock']:.0f} | {row['thermal_samples']}/{row['samples']} |")
    report += ["", "TPOT、E2E、ITL 及逐时间段活动统计见 comparison.md 和对应 CSV；ttft_cohorts.csv 保留各组完整指标。", ""]
    (output / "ttft-comparison.md").write_text("\n".join(report))
    (output / "ttft-summary.json").write_text(json.dumps({"manifest": manifest, "statuses": statuses, "cohorts": groups, "pressure": pressure, "hardware": hardware}, indent=2) + "\n")
    print("Wrote", output / "ttft-comparison.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--gpu-samples", type=Path)
    args = parser.parse_args()
    summarize(args.result_root, args.output_dir or args.result_root / "comparison", args.manifest, args.gpu_samples)


if __name__ == "__main__":
    main()
