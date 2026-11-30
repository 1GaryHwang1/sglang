"""Summarize full-run metrics, trace-arrival cohorts and wall-clock activity.

Only the Python standard library is required. Request latencies are grouped by
original trace arrival time; requests completing later remain in their cohort.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def read_jsonl(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def percentile(values, percent):
    position = (len(values) - 1) * percent / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def distribution(values, prefix):
    values = sorted(values)
    keys = ("mean", "median", "std", "p90", "p95", "p99", "max")
    result = {f"{prefix}_{key}": None for key in keys}
    result[f"{prefix}_samples"] = len(values)
    if values:
        mean = math.fsum(values) / len(values)
        result.update(
            {
                f"{prefix}_mean": mean,
                f"{prefix}_median": percentile(values, 50),
                f"{prefix}_std": math.sqrt(
                    math.fsum((x - mean) ** 2 for x in values) / len(values)
                ),
                f"{prefix}_p90": percentile(values, 90),
                f"{prefix}_p95": percentile(values, 95),
                f"{prefix}_p99": percentile(values, 99),
                f"{prefix}_max": values[-1],
            }
        )
    return result


def request_metrics(rows):
    successful = [row for row in rows if row["success"]]
    result = {
        "recorded_requests": len(rows),
        "successful_requests": len(successful),
        "failed_requests": len(rows) - len(successful),
        "success_rate": len(successful) / len(rows) if rows else None,
        "total_input_tokens": sum(row["input_tokens"] for row in successful),
        "total_output_tokens": sum(row["output_tokens"] for row in successful),
        "total_cached_tokens": sum(row["cached_tokens"] for row in successful),
    }
    result["cache_hit_ratio"] = (
        result["total_cached_tokens"] / result["total_input_tokens"]
        if result["total_input_tokens"]
        else None
    )
    for name in ("ttft", "tpot", "e2e"):
        result.update(
            distribution(
                (
                    row[f"{name}_s"] * 1000
                    for row in successful
                    if row[f"{name}_s"] is not None
                ),
                f"{name}_ms",
            )
        )
    result.update(
        distribution(
            (itl * 1000 for row in successful for itl in row["itl_s"]), "itl_ms"
        )
    )
    result.update(
        distribution((row["dispatch_lag_s"] * 1000 for row in rows), "dispatch_lag_ms")
    )
    for name in ("input_tokens", "output_tokens"):
        result.update(distribution((row[name] for row in successful), name))
    return result


def arrival_windows(rows, metadata, window):
    groups = defaultdict(list)
    for row in rows:
        groups[math.floor(row["trace_elapsed_s"] / window)].append(row)
    count = math.floor(metadata["trace_span_s"] / window) + 1
    result = []
    for index in range(count):
        result.append(
            {
                "policy": metadata["policy"],
                "window_index": index,
                "trace_start_s": index * window,
                "trace_end_s": min(
                    (index + 1) * window, metadata["trace_span_s"] + 1e-6
                ),
                **request_metrics(groups[index]),
            }
        )
    return result


def activity_windows(rows, samples, window):
    if not rows:
        return []
    # Streaming chunks may contain multiple tokens. Reconstruct adjusted token
    # times exactly as the benchmark does, then preserve each request's total
    # token count with weights. Window token throughput is an estimate.
    token_buckets = defaultdict(float)
    for row in rows:
        if not row["success"] or row["first_token_s"] is None:
            continue
        token_time = row["first_token_s"]
        weight = row["output_tokens"] / (1 + len(row["itl_s"]))
        token_buckets[math.floor(token_time / window)] += weight
        for itl in row["itl_s"]:
            token_time += itl
            token_buckets[math.floor(token_time / window)] += weight

    starts = sorted(row["start_s"] for row in rows)
    ends = sorted(row["end_s"] for row in rows)
    horizon = max(ends) + 1e-6
    result = []
    for index in range(math.floor(horizon / window) + 1):
        begin, end = index * window, min((index + 1) * window, horizon)
        duration = end - begin
        if duration <= 0:
            continue
        finished = [row for row in rows if begin <= row["end_s"] < end]
        successful = [row for row in finished if row["success"]]
        active_time = math.fsum(
            max(0, min(row["end_s"], end) - max(row["start_s"], begin)) for row in rows
        )
        loads = [sample for sample in samples if begin <= sample["time_s"] < end]
        load_values = [
            load for sample in loads for load in sample.get("data", {}).get("loads", [])
        ]
        result.append(
            {
                "window_index": index,
                "wall_start_s": begin,
                "wall_end_s": end,
                "duration_s": duration,
                "started_requests": sum(begin <= row["start_s"] < end for row in rows),
                "completed_requests": len(successful),
                "failed_requests": len(finished) - len(successful),
                "completion_throughput_req_s": len(successful) / duration,
                "completed_requests_output_tokens": sum(
                    row["output_tokens"] for row in successful
                ),
                "estimated_output_tokens": token_buckets[index],
                "estimated_output_throughput_tok_s": token_buckets[index] / duration,
                "client_active_mean": active_time / duration,
                "client_outstanding_at_end": bisect.bisect_left(starts, end)
                - bisect.bisect_left(ends, end),
                "load_samples": len(loads),
                "load_sample_errors": sum("error" in sample for sample in loads),
                **distribution(
                    (load["num_running_reqs"] for load in load_values), "running_reqs"
                ),
                **distribution(
                    (load["num_waiting_reqs"] for load in load_values), "waiting_reqs"
                ),
            }
        )
    return result


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def formatted(value):
    return "—" if value is None else f"{value:.2f}"


def metric_table(rows, metric):
    result = [
        f"| 策略 | 平均 | 中位数 | P90 | P95 | P99 {metric.upper()} | 最大 {metric.upper()} |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        values = " | ".join(
            formatted(row[f"{metric}_ms_{stat}"])
            for stat in ("mean", "median", "p90", "p95", "p99", "max")
        )
        result.append(f"| {row['policy']} | {values} |")
    return result + [""]


def maximum_table(rows):
    result = [
        "| 策略 | 最大 TTFT | 最大 TPOT | 最大 E2E | 最大 ITL |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        values = " | ".join(
            formatted(row[f"{metric}_ms_max"])
            for metric in ("ttft", "tpot", "e2e", "itl")
        )
        result.append(f"| {row['policy']} | {values} |")
    return result + [""]


def validate_records(rows, metadata):
    indices = [row["trace_index"] for row in rows]
    if len(indices) != len(set(indices)):
        raise ValueError("Duplicate trace indices in requests.jsonl")
    if any(index < 0 or index >= metadata["planned_requests"] for index in indices):
        raise ValueError("Out-of-range trace indices in requests.jsonl")
    if metadata["status"] == "complete" and (
        len(rows) != metadata["planned_requests"]
        or not all(row["success"] for row in rows)
    ):
        raise ValueError("A completed run must contain every successful trace request")


def summarize(run_dirs, output_dir, window_override=None):
    all_overall, all_arrivals, all_activity = [], [], []
    reference = None
    fingerprints = None
    for run_dir in run_dirs:
        metadata = json.loads((run_dir / "run.json").read_text())
        rows = read_jsonl(run_dir / "requests.jsonl")
        validate_records(rows, metadata)
        if any(row["policy"] == metadata["policy"] for row in all_overall):
            raise ValueError(
                "Use one run per policy per comparison; keep repetitions in separate directories"
            )
        keys = (
            "selected_trace_sha256",
            "planned_requests",
            "slowdown_factor",
            "seed",
            "warmup_requests",
            "model",
            "tokenizer",
        )
        settings = {key: metadata[key] for key in keys}
        settings["window_seconds"] = window_override or metadata["window_seconds"]
        if reference is None:
            reference = settings
        elif settings != reference:
            raise ValueError(f"Workload settings differ: {run_dir}")
        if metadata["status"] == "complete":
            fingerprint = [
                (row["trace_index"], row["input_tokens"], row["output_tokens"])
                for row in sorted(rows, key=lambda row: row["trace_index"])
            ]
            if fingerprints is None:
                fingerprints = fingerprint
            elif fingerprint != fingerprints:
                raise ValueError(f"Per-request token counts differ: {run_dir}")

        benchmark_path = run_dir / "benchmark.jsonl"
        benchmark = read_jsonl(benchmark_path)[-1] if benchmark_path.exists() else {}
        duration = benchmark.get("duration", metadata.get("last_request_finish_s", 0))
        metrics = request_metrics(rows)
        overall = {
            "policy": metadata["policy"],
            "status": metadata["status"],
            "planned_requests": metadata["planned_requests"],
            "unrecorded_requests": metadata["planned_requests"] - len(rows),
            "duration_s": duration,
            "trace_span_s": metadata["trace_span_s"],
            "last_request_finish_s": metadata.get("last_request_finish_s"),
            "drain_after_last_actual_arrival_s": metadata.get(
                "drain_after_last_actual_arrival_s"
            ),
            "drain_after_last_scheduled_arrival_s": metadata.get(
                "drain_after_last_scheduled_arrival_s"
            ),
            **metrics,
            "request_throughput_req_s": metrics["successful_requests"] / duration
            if duration
            else None,
            "input_throughput_tok_s": metrics["total_input_tokens"] / duration
            if duration
            else None,
            "output_throughput_tok_s": metrics["total_output_tokens"] / duration
            if duration
            else None,
            "total_throughput_tok_s": (
                metrics["total_input_tokens"] + metrics["total_output_tokens"]
            )
            / duration
            if duration
            else None,
        }
        all_overall.append(overall)
        window = settings["window_seconds"]
        all_arrivals.extend(arrival_windows(rows, metadata, window))
        for activity in activity_windows(
            rows, read_jsonl(run_dir / "loads.jsonl"), window
        ):
            all_activity.append({"policy": metadata["policy"], **activity})

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "overall.csv", all_overall)
    write_csv(output_dir / "arrival_windows.csv", all_arrivals)
    write_csv(output_dir / "activity_windows.csv", all_activity)
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "workload": reference,
                "overall": all_overall,
                "arrival_windows": all_arrivals,
                "activity_windows": all_activity,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )

    report = [
        "# 固定调度策略的完整轨迹对照",
        "",
        f"请求数：{reference['planned_requests']}；到达间隔倍率：{reference['slowdown_factor']}。",
        "",
        "到达分组按原 trace 的时间归属；跨窗口完成的请求保留在原到达组。时延单位均为 ms。",
        "成功请求进入时延分位数，失败及未记录请求单独统计。TPOT 排除输出不超过 1 token 的请求。ITL 对各请求的 token 间隔合并统计。",
        "",
        "## 总体",
        "",
        "| 策略 | 状态 | 成功/计划 | 失败 | 未记录 | 输出 tok/s | 最后实际到达后的清空时间 s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in all_overall:
        report.append(
            f"| {row['policy']} | {row['status']} | {row['successful_requests']}/{row['planned_requests']} | "
            f"{row['failed_requests']} | {row['unrecorded_requests']} | {formatted(row['output_throughput_tok_s'])} | "
            f"{formatted(row['drain_after_last_actual_arrival_s'])} |"
        )
    for name in ("e2e", "ttft", "tpot", "itl"):
        report += ["", f"### {name.upper()}", "", *metric_table(all_overall, name)]
    report += ["## 按 trace 到达时间分组", ""]
    for index in sorted({row["window_index"] for row in all_arrivals}):
        group = [row for row in all_arrivals if row["window_index"] == index]
        begin, end = group[0]["trace_start_s"] / 60, group[0]["trace_end_s"] / 60
        report += [
            f"### {begin:g}–{end:.2f} 分钟到达的请求",
            "",
            "| 策略 | 请求数 | 平均 E2E | P95 E2E | P99 E2E | 平均 TTFT | P95 TTFT | P99 TTFT | 平均 TPOT | P95 TPOT | P99 TPOT |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in group:
            values = " | ".join(
                formatted(row[key])
                for key in (
                    "e2e_ms_mean",
                    "e2e_ms_p95",
                    "e2e_ms_p99",
                    "ttft_ms_mean",
                    "ttft_ms_p95",
                    "ttft_ms_p99",
                    "tpot_ms_mean",
                    "tpot_ms_p95",
                    "tpot_ms_p99",
                )
            )
            report.append(
                f"| {row['policy']} | {row['recorded_requests']} | {values} |"
            )
        report += ["", "各指标最大值（ms）：", "", *maximum_table(group)]
        complete_policies = {
            row["policy"] for row in all_overall if row["status"] == "complete"
        }
        eligible = [
            row
            for row in group
            if row["policy"] in complete_policies and row["successful_requests"] > 0
        ]
        if len(eligible) >= 2:
            winners = []
            for key, label in (
                ("e2e_ms_mean", "平均 E2E"),
                ("e2e_ms_p95", "P95 E2E"),
                ("e2e_ms_p99", "P99 E2E"),
                ("ttft_ms_mean", "平均 TTFT"),
                ("ttft_ms_p99", "P99 TTFT"),
                ("tpot_ms_mean", "平均 TPOT"),
                ("tpot_ms_p99", "P99 TPOT"),
            ):
                candidates = [row for row in eligible if row[key] is not None]
                if candidates:
                    winner = min(candidates, key=lambda row: row[key])
                    winners.append(f"{label}：{winner['policy']}")
            report += ["", "本次观测最低值：" + "；".join(winners) + "。"]
        report += [""]

    report += [
        "## 读取结果",
        "",
        "- `overall.csv`：总体统计，包含各指标的平均、中位数、标准差、P90/P95/P99、最大值和样本数，以及 token 总量、成功率和吞吐。",
        "- `arrival_windows.csv`：每个到达时间组的完整统计，包含均值、中位数、标准差、P90/P95/P99 和最大值。",
        "- `activity_windows.csv`：实际运行时间窗口内的完成数、完成吞吐、估计输出 token 吞吐、客户端在途数，以及采样得到的 running/waiting 均值与分位数。该表与到达分组的含义不同。",
        "- 窗口输出 token 数根据客户端调整后的 ITL 重建并加权，属于估计；流式合并返回和最后的协议开销会影响时间定位。不能把整条已完成请求的输出都算作该窗口内生成的 token。",
        "- `requests.jsonl`、`loads.jsonl` 和 `benchmark.jsonl` 保留在各策略原目录，可用于进一步分析。服务端负载是离散快照，采样失败也保留记录。",
        "- 客户端 dispatch_lag 是实际发起时间相对计划时间的偏移，不能解释为服务端排队时间。",
        "- 每个策略一次只是初步对照；窗口内最低值不代表显著优势，也不能直接推断按这些时间点热切换一定获益。",
        "",
    ]
    (output_dir / "comparison.md").write_text("\n".join(report))
    print(f"Wrote {output_dir / 'comparison.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "result_root",
        type=Path,
        help="Directory containing one subdirectory per policy",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--window-seconds", type=float)
    args = parser.parse_args()
    if args.window_seconds is not None and args.window_seconds <= 0:
        parser.error("--window-seconds must be positive")
    run_dirs = sorted(path.parent for path in args.result_root.glob("*/run.json"))
    if not run_dirs:
        parser.error("No */run.json files found")
    summarize(
        run_dirs,
        args.output_dir or args.result_root / "comparison",
        args.window_seconds,
    )


if __name__ == "__main__":
    main()
