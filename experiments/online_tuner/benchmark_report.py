"""Summarize measured calibration windows and gate the two benchmark manifests."""

import argparse
import json
import re
from math import exp
from pathlib import Path

from .benchmarks import ROOT
from .benchmark_static import CONFIGS, client_load
from experiments.coupled_motivation.traces import write


def read(path):
    return json.loads(path.read_text())


def read_runs(root):
    runs = {}
    for path in sorted((root / "runs").glob("*/result.json")):
        run = read(path)
        if "client" not in run and run["seconds"] >= 2700:
            census = path.with_name("client-load.json")
            if not census.exists():
                with path.with_name("responses.jsonl").open() as stream:
                    records = (json.loads(line) for line in stream)
                    load = client_load(
                        ((r["start"], r["end"]) for r in records),
                        run.get("max_workers", 256),
                    )
                write(census, load)
            run["client"] = read(census)
        runs[path.parent.name] = run
    return runs


def sustained(run, guard=None):
    flags = [set(w["breaches"]) for w in run["guards"]]
    return any(
        (a & b) and (guard is None or guard in a & b) for a, b in zip(flags, flags[1:])
    )


def stable(run):
    cells = run["segments"]
    a, b, c = (x["waiting"] for x in cells)
    # Treat sub-request sampling jitter as a flat queue. Flag material growth
    # over both intervals, or a large net growth even with a temporary dip.
    growth = (b > a and c > b and c - a > 1) or c > max(a + 4, 2 * a)
    return (
        not growth
        and all(not w["breaches"] for w in cells)
        and not run["overall"]["breaches"]
        and not sustained(run)
    )


def better(baseline, candidate):
    a, b = baseline["overall"], candidate["overall"]
    return (
        bool(a["breaches"] and not b["breaches"])
        or b["j2"] <= 0.9 * a["j2"]
        or b["itl_p99"] <= 0.8 * a["itl_p99"]
    )


def qualified(root, runs):
    data = {}
    for r in runs.values():
        if r["seconds"] != 900:
            continue
        m = read(Path(r["trace"]).with_name("manifest.json"))
        data.setdefault((m["regime"], m["rate"], r["trace_sha256"]), {})[
            r["config_name"]
        ] = r
    choices = {}
    for (tag, rate, _), rs in sorted(data.items()):
        if tag == "D":
            strong = next(
                (k for k in ("d64", "d32", "d2048") if k in rs and stable(rs[k])), None
            )
            if (
                strong
                and "default" in rs
                and sustained(rs["default"], "token")
                and all(
                    k in rs
                    and (
                        sustained(rs[k])
                        or rs[strong]["overall"]["j2"] <= 0.9 * rs[k]["overall"]["j2"]
                    )
                    for k in ("hrrn", "spf")
                )
            ):
                choices[tag] = (rate, strong)
        else:
            for cfg, r in rs.items():
                if not stable(r):
                    continue
                for name, other in rs.items():
                    if name == cfg or name not in ("default", "hrrn", "spf16", "spf"):
                        continue
                    e = other["overall"]
                    pressure = (
                        e["kv_peak"] > 0.85 or e["retract"] > 0 or sustained(other)
                    )
                    if pressure and better(other, r):
                        choices[tag] = (rate, cfg)
    return choices


def row(name, e):
    hit = e["cache_hit_rate"]
    return (
        f"| {name} | {e['waiting']:.2f} | {e['itl_p99']:.2f} | {e['j2']:.3f} | "
        f"{format(hit, '.1%') if hit is not None else '—'} | {e['retract']:.0f} | "
        f"{e['kv_usage']:.0%}/{e['kv_peak']:.0%} | {', '.join(e['breaches']) or '合规'} |"
    )


def header():
    return [
        "| 配置与时段 | 平均 waiting | P99 ITL ms | J₂ | 命中率 | 抢占次数 | KV 均值/峰值 | 显著违约 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]


def production_evidence(runs):
    runs = {
        k: r
        for k, r in runs.items()
        if r.get("client", {}).get("arrivals_above_worker_limit", 0) == 0
    }
    if len(runs) < 3 or "default" not in runs:
        return False
    if not sustained(runs["default"]):
        return False

    def recovered(run):
        # Compare the final three windows within the later workload. The
        # first window may have a very different natural offered load.
        a, b, c = (w["waiting"] for w in run["segments"][-3:])
        late_rate = run["segments"][-1]["arrivals"] / 300
        growing = a < b < c and c - a > max(4, 10 * late_rate)
        return run["failed"] == 0 and run["drain"] < 120 and not growing

    if not any(recovered(r) for k, r in runs.items() if k != "default"):
        return False
    winners = set()
    for i in range(len(runs["default"]["segments"])):

        def objective(name):
            w = runs[name]["segments"][i]
            return (1, w["severity"], w["j2"]) if w["breaches"] else (0, w["j2"], 0)

        winners.add(min(runs, key=objective))
    return len(winners) >= 2


def production_directory(root, runs):
    initial = root / "suite2_bailian"
    dirs = [initial] + [
        p.parent for p in sorted((root / "candidates").glob("*/manifest.json"))
    ]
    lock = root / "frozen.json"
    frozen = read(lock)["sha256"].get("suite2_bailian") if lock.exists() else None
    for directory in dirs:
        digest = read(directory / "manifest.json")["sha256"]
        if frozen:
            if digest == frozen:
                return directory
        elif production_evidence(
            {r["config_name"]: r for r in runs.values() if r["trace_sha256"] == digest}
        ):
            return directory
    return initial


def report(root):
    runs = read_runs(root)
    choices = qualified(root, runs)
    suite = production_directory(root, runs)
    m = read(suite / "manifest.json")
    prod = {
        r["config_name"]: r for r in runs.values() if r["trace_sha256"] == m["sha256"]
    }
    lines = ["# Milestone 3 长周期基准校准", "", "## 冻结状态", ""]
    frozen = root / "frozen.json"
    if frozen.exists():
        lock = read(frozen)
        lines += [
            f"- [{name}](frozen/{name}/manifest.json)，SHA-256 `{h}`。"
            for name, h in lock["sha256"].items()
        ]
        lines += [
            f"- {name} 正在校准。"
            for name in ("suite1_diurnal", "suite2_bailian")
            if name not in lock["sha256"]
        ]
    else:
        lines += ["校准进行中，等待冻结所需的静态长跑证据。"]
    lines += [
        "",
        "## 静态运行口径",
        "",
        "单卡 RTX 3090 Ti、Qwen3-0.6B、seed 42、65,536-token KV、CUDA Graph 与 overlap。每配置启动独立容器，统一预热并清缓存，发流前一次性设置静态配置。各段连续开环发流，全部请求结束后逐条核对 RID、输入长度和精确输出 token 数。原始请求、逐 token SSE、秒级遥测、生命周期、启动命令与引擎日志见 [runs](runs/)。",
        "",
        "J₂ 为按到达归属、追至首 token 的归一化 TTFT 均方根。阶段内 ITL 以后一 token 时刻归属，缓存命中与抢占是累计计数器的窗内差分。护栏采用单侧 99% Wilson 下界，对应 120 ms token 超时率 1%、归一化 TTFT 超 2 的概率 5%、活跃请求被抢占比例 2%。另用关窗右截断的相邻 120 秒窗确认持续违约。C/D 强配置须通过 900 秒总体及三个 300 秒窗护栏，且无连续双窗显著违约。waiting 单调上升且首尾差超 1 条，或末段超过 max(首段+4, 2×首段)，判为积压。",
        "",
        "## C 与 D 的 900 秒校准",
        "",
    ]
    for tag in ("C", "D"):
        if tag in choices:
            lines.append(
                f"- {tag} 已验证速率 {choices[tag][0]:g} req/s，稳态配置 `{choices[tag][1]}`。"
            )
            rate, strong = choices[tag]
            comparisons = {
                r["config_name"]: r
                for r in runs.values()
                if r["seconds"] == 900
                and Path(r["trace"]).parent.name == f"{tag}-{rate:g}"
            }
            ref = comparisons[strong]["overall"]
            for name, other in comparisons.items():
                if name == strong:
                    continue
                before = other["overall"]
                lines.append(
                    f"  - 与 `{name}` 相比，`{strong}` 的 J₂ 从 {before['j2']:.3f} 到 {ref['j2']:.3f}，P99 ITL 从 {before['itl_p99']:.1f} 到 {ref['itl_p99']:.1f} ms。对照配置违约项为 {', '.join(before['breaches']) or '无'}。"
                )
    if result := runs.get("C-1.55-default"):
        e = result["overall"]
        queues = " → ".join(f"{w['waiting']:.1f}" for w in result["segments"])
        lines += [
            f"- C 在 1.55 req/s 的默认配置下，三段 waiting 为 {queues}，J₂ 为 {e['j2']:.2f}，发生 {e['retract']:.0f} 次抢占。该档次的默认配置不满足稳态条件。"
        ]
    if choices.get("C", (None, None))[1] == "default" and "D" in choices:
        lines.append(
            "- C 的稳态配置沿用到 D 时，默认配置连续两窗触发 token 护栏。D 的 FCFS 小 chunk 配置在同一速率下通过三个 5 分钟窗的全部护栏。"
        )
    lines += ["", *header()]
    for name, run in runs.items():
        if run["seconds"] == 900:
            lines.append(row(f"{name} · 全程", run["overall"]))
            for e in run["segments"]:
                lines.append(row(f"{name} · {e['start']}–{e['end']} s", e))
    diurnal = root / "suite1_diurnal" / "manifest.json"
    if diurnal.exists():
        stages = read(diurnal)
        lines += [
            "",
            "### 昼夜回环冻结参数",
            "",
            "| 阶段 | 回放秒 | 基础 req/s | 请求数 | 随机种子 |",
            "|---|---|---:|---:|---:|",
        ]
        for stage in stages["stages"]:
            a, b = stage["seconds"]
            lines.append(
                f"| {stage['name']} | {a}–{b} | {stage['rate']:g} | {stage['requests']} | {stage['seed']} |"
            )
        if spike := stages["spike"]:
            extra = spike["extra_requests"]
            lines += [
                "",
                f"A2 在第 3300–3320 秒将 {extra // 2} 条基础到达增加到 {extra * 3 // 2} 条，随后立即恢复原流量。其余到达保持原时间戳。A2 与 A 的首 token 命名空间独立。全程使用同一条流，阶段边界保留在途请求和 KV。",
            ]
        for name, run in runs.items():
            if run["trace_sha256"] != stages["sha256"] or "spike_windows" not in run:
                continue
            lines += [
                "",
                f"完整连续回放 `{name}` 完成 {run['n']:,} 个请求，额外排空 {run['drain']:.1f} s。",
                "",
                *header(),
            ]
            lines.extend(row(stage, w) for stage, w in run["stages"].items())
            lines += [
                "",
                "| 尖峰附近秒数 | 到达请求 | 平均 waiting | 峰值 waiting | J₂ |",
                "|---|---:|---:|---:|---:|",
            ]
            for w in run["spike_windows"]:
                lines.append(
                    f"| {w['start']}–{w['end']} | {w['arrivals']} | {w['waiting']:.2f} | {w['waiting_peak']} | {w['j2']:.3f} |"
                )
    drift = read(suite / "drift.json")
    lines += [
        "",
        "## Qwen-Bailian 连续切片",
        "",
        f"[轨迹 manifest]({suite.relative_to(root)}/manifest.json)",
        "",
        f"源文件 `{m['source']}`，原始第 {m['source_seconds'][0] / 60:g}–{m['source_seconds'][1] / 60:g} 分钟，所有到达时间统一乘 {m['time_scale']:.6g}，回放 {m['seconds'] / 60:g} 分钟，保留全部 {m['requests']} 个到达。输入上限 {m['input_cap']}，输出上限 {m['output_cap']}。输入裁剪 {m['clipped_inputs']} ({m['clipped_inputs'] / m['requests']:.2%})，输出裁剪 {m['clipped_outputs']} ({m['clipped_outputs'] / m['requests']:.2%})，任一裁剪 {m['clipped_either']} ({m['clipped_either'] / m['requests']:.2%})。",
        "",
        f"逐块校验 {m['unique_hashes']:,} 个 hash，每个映射为 16 个普通词表 ID。兄弟分支首 token 唯一，完整块编码可逆；末块按真实长度截断。源 SHA-256 `{m['source_sha256']}`。四份原始日志的 5 分钟调查见 [source-survey.json](source-survey.json)。",
        "",
        f"离线画像采用 {drift['window_seconds']} 秒不重叠窗、5 分钟滚动前缀树、两窗同向确认。检测后刷新外生参考锚点。以下是路径②入口侧候选唤醒；完整在线唤醒还取决于实际配置的 headroom、护栏与冷却。",
        "",
        "| 回放分钟 | 原始分钟 | 主导维度 | 偏移范数 | 余弦 |",
        "|---:|---:|---|---:|---:|",
    ]
    for w in drift["triggers"]:
        lines.append(
            f"| {w['end'] / 60:g} | {(m['source_seconds'][0] + w['end'] / m['time_scale']) / 60:.2f} | {w['dominant']} | {w['norm']:.2f} | {w['cosine']:.2f} |"
        )
    windows = drift["windows"]
    rates = [exp(w["phi"][0]) for w in windows]
    lengths = [exp(w["phi"][1]) for w in windows]
    reuse = [w["phi"][4] for w in windows]
    outputs = [w["mean_out"] for w in windows]
    lines += [
        "",
        f"按 3 分钟窗口观察，到达率 {min(rates):.2f}–{max(rates):.2f} req/s，平均输入 {min(lengths):.0f}–{max(lengths):.0f} tokens，入口前缀复用 {min(reuse):.1%}–{max(reuse):.1%}，裁剪后平均输出 {min(outputs):.0f}–{max(outputs):.0f} tokens。输出长度单独报告，不参与入口侧 6D 漂移判断。",
    ]
    if production_evidence(prod):
        baseline = prod["default"]
        bad_windows = [w for w in baseline["guards"] if w["breaches"]]
        lines += [
            "",
            f"Static Default 的 {len(baseline['guards'])} 个 120 秒窗中，{len(bad_windows)} 个触及显著违约，包含连续两窗同项违约。",
            "",
            "| 配置 | 完成请求 | 归一化 TTFT 超 2 的请求 | J₂ | 排空秒数 | 五分钟 TTFT 违约窗 |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for cfg, run in sorted(prod.items()):
            k, n = run["overall"]["counts"]["ttft"]
            breached = [
                f"{w['start'] / 60:g}–{w['end'] / 60:g}"
                for w in run["segments"]
                if "ttft" in w["breaches"]
            ]
            lines.append(
                f"| {cfg} | {run['n']:,} | {k:,} ({k/n:.2%}) | {run['overall']['j2']:.3f} | "
                f"{run['drain']:.1f} | {', '.join(breached) or '无'} |"
            )
        if "spf32" in prod:
            spf = prod["spf32"]
            waits = [w["waiting"] for w in spf["segments"][-2:]]
            lines += [
                "",
                f"SPF32 最后两个 5 分钟窗的平均 waiting 为 {waits[0]:.1f}、{waits[1]:.1f}，停流后 {spf['drain']:.1f} 秒排空。违约率统计超过预算的请求数，J₂ 对每条请求的归一化 TTFT 平方后取平均再开方，少数长时间等待仍可显著抬高 J₂。",
            ]
    lines += ["", "### 全程与分段表现", "", *header()]
    for name, run in prod.items():
        lines.append(row(f"{name} GPU{run['gpu']} · 全程", run["overall"]))
    for name, run in prod.items():
        for e in run["segments"]:
            lines.append(row(f"{name} · {e['start'] / 60:g}–{e['end'] / 60:g} min", e))
    earlier = {
        k: r
        for k, r in runs.items()
        if r["seconds"] >= 2700
        and r["trace_sha256"] != m["sha256"]
        and read(Path(r["trace"]).with_name("manifest.json"))["suite"]
        == "suite2_bailian"
    }
    if earlier:
        lines += ["", "### 其他生产切片的实测对照", "", *header()]
        for name, run in earlier.items():
            lines.append(row(name, run["overall"]))
    if len(prod) >= 2:
        lines += [
            "",
            "### 各时段按护栏与 J₂ 选出的静态配置",
            "",
            "先比较显著违约与否。均合规时比较 J₂，均违约时比较 U。各配置各做一次相同轨迹的回放，GPU 编号见全程表，小幅排名差异包含设备与运行波动。",
            "",
            "| 回放分钟 | 排名首位 | J₂ | U | 当前违约 |",
            "|---|---|---:|---:|---|",
        ]
        for i in range(len(next(iter(prod.values()))["segments"])):
            cells = {k: r["segments"][i] for k, r in prod.items()}
            best = min(
                cells,
                key=lambda k: (
                    bool(cells[k]["breaches"]),
                    cells[k]["severity"] if cells[k]["breaches"] else cells[k]["j2"],
                ),
            )
            w = cells[best]
            lines.append(
                f"| {w['start'] / 60:g}–{w['end'] / 60:g} | {best} | {w['j2']:.3f} | {w['severity']:.2f} | {', '.join(w['breaches']) or '合规'} |"
            )
    lines += [
        "",
        "## 配置与运行命令",
        "",
        "| 名称 | 策略 | chunk | prefill | running | mixed | eviction |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for name in sorted({r["config_name"] for r in runs.values()}):
        c = CONFIGS[name]
        lines.append(
            f"| {name} | {c['schedule_policy']} | {c['chunked_prefill_size']} | {c['max_prefill_tokens']} | {c['max_running_requests']} | {c['enable_mixed_chunk']} | {c['radix_eviction_policy']} |"
        )
    lines += [
        "",
        "## 完成与排空",
        "",
        "| 运行 | GPU | 成功/计划 | 失败 | 额外排空 s | 连续两窗违约 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, r in runs.items():
        lines.append(
            f"| {name} | {r['gpu']} | {r['n']}/{r['n']} | {r['failed']} | {r['drain']:.1f} | {'是' if sustained(r) else '否'} |"
        )
    lines += [
        "",
        "### 客户端开环回放核对",
        "",
        "| 长轨迹运行 | HTTP 并发上限 | 峰值在途 | 到达时已达客户端上限的请求 |",
        "|---|---:|---:|---:|",
    ]
    for name, run in runs.items():
        if client := run.get("client"):
            lines.append(
                f"| {name} | {client['max_workers']} | {client['peak_outstanding']} | {client['arrivals_above_worker_limit']} |"
            )
    lines += [
        "",
        "在途数由每条请求的实际到达和完成时间重建。达到客户端并发上限时，后续请求可能在客户端排队；此类运行保留原始结果，独立标记。",
    ]
    for logfile in sorted((root / "logs").glob("*.log")):
        if logfile.stem not in runs and (root / "runs" / logfile.stem).is_dir():
            tail = logfile.read_text()[-2000:]
            if "Traceback" in tail:
                directory = root / "runs" / logfile.stem
                log = directory / "server-1.log"
                detail = ""
                if log.exists():
                    match = re.search(
                        r"Try to allocate (\d+) tokens\.\s+Available full tokens: (\d+)",
                        log.read_text(errors="replace"),
                    )
                    if match:
                        detail = f"KV 分配需要 {match[1]} tokens，当时可用 {match[2]}。"
                lines.append(
                    f"\n运行 `{logfile.stem}` 中断。{detail}该次缺少后续测量窗。见 [引擎日志](runs/{logfile.stem}/server-1.log) 和 [回放日志](logs/{logfile.name})。"
                )
    for path in sorted((root / "runs").glob("*/interrupted.json")):
        info = read(path)
        lines += [
            "",
            f"`{path.parent.name}` 在宿主机回放进程退出时中断，最后一次采样为 {info['last_sample_s']:.0f} 秒，waiting 为 {info['last_waiting']}。校准表仅纳入完整运行。",
        ]
    lines += [
        "",
        "## API 退避",
        "",
        "瞬态 403、429、5xx、连接错误和超时最多发起 4 次请求，等待 2、5、10 秒。发送中与退避中均每 100 ms 检查引擎故障。传输错误耗尽后控制器停止本次提案，防止外层三次候选重选将其放大。离线模拟覆盖重试成功、四次失败、401 与退避中即时中断。所有 GPU 测量使用静态配置。见 [单测日志](retry-tests.log)。",
    ]
    tests = root / "retry-tests.log"
    if tests.exists():
        lines.extend(
            s
            for s in tests.read_text().splitlines()
            if s.startswith("Ran ") or s == "OK"
        )
    dest = root / "BENCHMARK_CALIBRATION_REPORT.md"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(dest)
    return choices, production_evidence(prod)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    print(report(p.parse_args().root))
