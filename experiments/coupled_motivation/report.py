"""Rebuild all measured headroom tables from the validated per-run metrics."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from metrics import score
from sweep import DEFAULT, DESIGN, D_ABLATIONS, D_SMALL, choose, configs, label
from traces import GPU, write


def gain(base, new):
    return 100 * (1 - new / base)


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *["| " + " | ".join(str(x) for x in row) + " |" for row in rows],
        ]
    )


def config_str(c):
    options = [f"{k}={v}" for k, v in c.items() if k != "policy" and v != DEFAULT[k]]
    return c["policy"] + (" · " + ", ".join(options) if options else "")


def get(root):
    f = json.loads((root / "frozen.json").read_text())
    normal = {r: {} for r in GPU}
    repeats = {r: {} for r in GPU}
    groups = [
        ([root / d / "metrics.json" for d in f["baselines"].values()], normal),
        ((root / "runs").glob("*/*/metrics.json"), normal),
        (root.glob("spf-rerun-*/*/*/metrics.json"), normal),
        ((root / "confirm").glob("*/*/metrics.json"), repeats),
    ]
    for files, out in groups:
        for file in sorted(files):
            m = json.loads(file.read_text())
            r = m["regime"]
            assert (
                m["gpu"] == GPU[r]
                and m["sha256"] == f["traces"][r]["sha256"]
                and m["kv"] == f["kv"]
                and m["n"] == f["traces"][r]["requests"]
            )
            m["run_dir"] = str(file.parent.relative_to(root))
            out[r][label(m["config"])] = m
    return f, normal, repeats


def pareto_summary(normal, repeats, ablations):
    def objectives(row):
        return row["J2"], row["itl_p99"], -row["throughput"]

    def dominates(a, b):
        x, y = objectives(a), objectives(b)
        return x != y and all(left <= right for left, right in zip(x, y))

    rows, details = [], {}
    for regime in GPU:
        grouped = {}
        for runs in (normal[regime], repeats[regime]):
            for key, m in runs.items():
                grouped.setdefault(key, []).append(m)
        if regime == "D":
            for key, m in ablations.items():
                grouped.setdefault(key, []).append(m)
        summaries = [
            {
                "config": samples[0]["config"],
                "runs": len(samples),
                **{k: mean(m[k] for m in samples) for k in ("J2", "J3", "throughput")},
                "itl_p99": max(m["itl_p99"] for m in samples),
            }
            for samples in grouped.values()
        ]
        base = mean(m["throughput"] for m in grouped[label(DEFAULT)])
        throughput_ok = [m for m in summaries if m["throughput"] >= 0.95 * base]
        floor = min(m["itl_p99"] for m in throughput_ok)
        details[regime] = {}
        for cap in (60, 120):
            feasible = [m for m in throughput_ok if m["itl_p99"] <= cap]
            frontier = sorted(
                (m for m in feasible if not any(dominates(other, m) for other in feasible)),
                key=objectives,
            )
            winner = frontier[0] if frontier else None
            config_name = (
                config_str(winner["config"]) if winner else f"无达标配置（最低 {floor:.1f} ms）"
            )
            rows.append(
                [
                    regime,
                    cap,
                    f"{len(feasible)}/{len(summaries)}",
                    len(frontier),
                    config_name,
                    f"{winner['J2']:.3f} / {winner['J3']:.3f}" if winner else "—",
                    f"{winner['itl_p99']:.1f}" if winner else "—",
                    (
                        f"{winner['throughput']:.1f} ({winner['throughput']/base-1:+.1%})"
                        if winner
                        else "—"
                    ),
                ]
            )
            details[regime][cap] = {
                "baseline_throughput": base,
                "configurations": len(summaries),
                "feasible": len(feasible),
                "frontier": frontier,
            }
    return (
        table(
            [
                "阶段",
                "ITL 上限 ms",
                "达标/配置数",
                "Pareto 点数",
                "最低 J₂ 配置",
                "J₂ / J₃",
                "P99 ITL ms",
                "输出 tok/s（相对 FCFS）",
            ],
            rows,
        ),
        details,
    )


def near_capacity_results(root, frozen, baseline):
    near = root / "C-near-capacity"
    manifest = near / "frozen.json"
    if not manifest.exists():
        return [], {}
    info = json.loads(manifest.read_text())["traces"]["C"]
    files = sorted((near / "runs").glob("*/metrics.json"))
    if not files:
        return [], {}
    measurements = []
    for file in files:
        m = json.loads(file.read_text())
        assert m["sha256"] == info["sha256"] and m["gpu"] == GPU["C"]
        assert m["kv"] == frozen["kv"] and m["n"] == info["requests"]
        measurements.append(m)
    fcfs = next(m for m in measurements if m["config"] == DEFAULT)
    calibration = root / frozen["baselines"]["C"]
    with (calibration / "requests.jsonl").open() as src:
        token_count = sum(
            30 <= t < 180 for line in src for t in json.loads(line)["token_times"]
        )
    reference_rate = token_count / 150
    offered = info["requests"] * info["output_mean"] / info["seconds"]
    original_rate = frozen["traces"]["C"]["rate"]
    comparisons = [(baseline, original_rate), *((m, info["rate"]) for m in measurements)]
    table_rows = [
        [
            config_str(m["config"]),
            f"{rate:.2f} req/s",
            f"{m['J2']:.3f} / {m['J3']:.3f}",
            f"{m['ttft_p99']:.1f}",
            f"{m['tpot_p95']:.2f}",
            f"{m['itl_p99']:.2f}",
            f"{m['throughput']:.1f}",
            f"{m['waiting_p95']:.1f}",
            f"{m['kv_usage']:.1%} / {m['kv_usage_peak']:.1%}",
            m["retract"],
            m["censored"],
            f"{m['drain_after_window']:.2f}",
        ]
        for m, rate in comparisons
    ]
    return [
        "## Regime C 临界负载",
        f"到达率由 {original_rate:.2f} 调到 {info['rate']:.2f} req/s。默认 FCFS 在原负载第 30–180 秒实测输出 {reference_rate:.0f} tok/s。临界负载每 180 秒到达 {info['requests']} 条，输出需求为 {offered:.0f} tok/s，约为该参考吞吐的 {offered/reference_rate:.1%}。两组在同一张 GPU、65,536-token KV 池运行。",
        f"默认 FCFS 的 waiting P95 从 {baseline['waiting_p95']:.0f} 降到 {fcfs['waiting_p95']:.0f}，窗口结束后清空耗时从 {baseline['drain_after_window']:.2f} s 降到 {fcfs['drain_after_window']:.2f} s。",
        table(
            [
                "配置",
                "到达率",
                "J₂ / J₃",
                "P99 TTFT ms",
                "P95 TPOT ms",
                "P99 ITL ms",
                "输出 tok/s",
                "waiting P95",
                "KV 均值 / 峰值",
                "抢占",
                "截断数",
                "窗后排空 s",
            ],
            table_rows,
        ),
        f"该 180 秒 trace 的 SHA-256 为 `{info['sha256']}`。",
    ], {
        "trace": info,
        "offered_output_tokens_per_second": offered,
        "reference_busy_output_tokens_per_second": reference_rate,
        "runs": measurements,
    }


def failure_text(path):
    info = json.loads(path.read_text())
    if info["reason"] == "KV allocation failed":
        return f"KV 池申请 {info['requested']} tokens，可用 {info['available']}"
    return info["reason"]


def calibration_findings(root, base):
    a, b, c, d = (base[r] for r in GPU)
    larger = {
        r: json.loads(
            next((root / "calibration").glob(f"{r}-131072-*/metrics.json")).read_text()
        )
        for r in "BC"
    }
    frozen = json.loads((root / "frozen.json").read_text())
    with (root / frozen["baselines"]["C"] / "requests.jsonl").open() as src:
        cohort = [json.loads(line) for line in src]
    by_retract = [
        [
            1000 * (r["last"] - r["first"]) / (r["output_tokens"] - 1)
            for r in cohort
            if bool(r["retractions"]) == state
        ]
        for state in (True, False)
    ]
    association = ""
    if all(by_retract):
        x, y = by_retract
        association = f"小池中，曾抢占的 {len(x)} 条和其余 {len(y)} 条的平均 TPOT 分别为 {mean(x):.1f} 和 {mean(y):.1f} ms。"
    early = [r for r in cohort if r["start"] < 10]
    pressure = [r for r in cohort if 30 <= r["start"] < 180]
    for caption, group in (("前 10 秒", early), ("30–180 秒", pressure)):
        ttft = mean(r["first"] - r["start"] for r in group)
        tpot = mean(1000 * (r["last"] - r["first"]) / (r["output_tokens"] - 1) for r in group)
        association += f"按同次运行的到达时刻分组，{caption}的 {len(group)} 条请求平均 TTFT {ttft:.2f} s、TPOT {tpot:.1f} ms。"
    return [
        "### 负载与实测校准信号",
        f"- A 每 6 秒突发一组冷请求，约 80% 为短输入。默认队列峰值 {a['waiting_peak']:.0f}、P95 {a['waiting_p95']:.0f}，活跃 KV 水位均值 {a['kv_usage']:.1%}、峰值 {a['kv_usage_peak']:.1%}，抢占 {a['retract']} 次。\n"
        f"- B 每秒到达 5 条请求。相同 trace 和 GPU 上，KV 池从 131,072 减半后，总输入 token 命中率从 {larger['B']['cache_hit']:.1%} 降到 {b['cache_hit']:.1%}，热前缀自身命中比例从 {larger['B']['hot_prefix_hit']:.1%} 降到 {b['hot_prefix_hit']:.1%}。此处有直接的容量干预对照。\n"
        f"- C 每秒 2.3 条，输入中等且输出长尾。65,536 池的 KV 峰值 {c['kv_usage_peak']:.1%}，{c['retract_rounds']} 轮抢占。与 131,072 的 J₂ {larger['C']['J2']:.2f} 相比，小池 J₂ 为 {c['J2']:.2f}。小池/大池的平均 TPOT 为 {c['tpot_mean']:.1f}/{larger['C']['tpot_mean']:.1f} ms、P95 为 {c['tpot_p95']:.1f}/{larger['C']['tpot_p95']:.1f} ms。TTFT 和 TPOT 同向恶化的假设在这组容量对照中未成立。\n"
        f"- D 每秒 8 条，每 2 秒插入一条长输入。默认 running P95 为 {d['running_p95']:.0f}。普通请求在长输入到达附近/其余时刻的 ITL P95 分别为 {d['near_itl_p95']:.1f}/{d['other_itl_p95']:.1f} ms，P99 为 {d['near_itl_p99']:.1f}/{d['other_itl_p99']:.1f} ms。TPOT 是请求级均值，会稀释短时尖刺。",
        association,
        "所有正式候选固定使用 65,536-token 池。两张 RTX 3090 Ti 各固定两种负载。各次服务的完整 CLI、实际生效参数及 GPU UUID 均可从结果目录追溯。",
    ]


def conclusions(normal, repeats, wins, common, fixed):
    def pooled(rows):
        return (
            sum(m["n"] * m["J2"] ** 2 for m in rows) / sum(m["n"] for m in rows)
        ) ** 0.5

    scores = {k: pooled([normal[r][k] for r in GPU]) for k in common}
    pooled_fixed = min(scores, key=scores.get)
    oracle = pooled([wins[r]["Coupled"] for r in GPU])
    policy_oracle = pooled([wins[r]["Policy-Only"] for r in GPU])
    squared = {r: w["Coupled"]["n"] * w["Coupled"]["J2"] ** 2 for r, w in wins.items()}
    largest = max(squared, key=squared.get)
    regret = {
        r: 100 * (normal[r][fixed]["J2"] / wins[r]["Coupled"]["J2"] - 1) for r in GPU
    }
    scan_gain, confirmed, weak = {}, [], []
    for r, w in wins.items():
        p, c = w["Policy-Only"], w["Coupled"]
        scan_gain[r] = gain(p["J2"], c["J2"])
        hold = repeats[r]
        pr, cr, br = (
            hold.get(label(cfg)) for cfg in (p["config"], c["config"], DEFAULT)
        )
        if (
            cr
            and pr
            and br
            and min(cr["throughput"], pr["throughput"]) >= 0.95 * br["throughput"]
            and min(scan_gain[r], gain(pr["J2"], cr["J2"])) >= 5
        ):
            confirmed.append(r)
        else:
            weak.append(r)
    findings = [
        "## Go / No-Go",
        f"**静态配置是否必然失败？** 共有 {len(common)} 个配置在四个阶段均实测且满足吞吐护栏。按最坏阶段 J₂ 损失选择最稳健的固定配置为 {config_str(normal['A'][fixed]['config'])}，相对对应阶段预选最优的最大损失为 {max(regret.values()):.1f}%（{max(regret,key=regret.get)}）。按请求数合并四段，最小合并 J₂ 的固定配置为 {config_str(normal['A'][pooled_fixed]['config'])}，J₂ 为 {scores[pooled_fixed]:.3f}，使用四个阶段预选最优为 {oracle:.3f}，相对收益 {gain(scores[pooled_fixed],oracle):+.1f}%。这是四段独立冷启动结果的加权汇总。连续昼夜切换时的旧队列、热缓存与切换开销还需在线检验。有限候选不能证明静态配置必然失败。",
        "**联合调优能否超过只换策略？** 扫描中相对只切策略的 J₂ 降幅为 "
        + "、".join(f"{r} {scan_gain[r]:+.1f}%" for r in GPU)
        + "。把筛选和复跑均改善至少 5%、两组复跑都守住输出吞吐作为实际效果判据，达到的阶段为 "
        + ("、".join(confirmed) or "无")
        + "。其他阶段为 "
        + ("、".join(weak) or "无")
        + "。",
        f"按全部请求合并，只换策略的 J₂ 为 {policy_oracle:.5f}，联合调优为 {oracle:.5f}，额外改善 {gain(policy_oracle, oracle):.4f}%。在联合配置下，{largest} 占全部归一化 TTFT 平方和的 {squared[largest]/sum(squared.values()):.2%}，因此汇总值主要反映该阶段。各阶段的独立收益见下表。",
        "**白盒信号能否定位根因？** A 的短时排队伴随低平均 KV、零抢占，B 对池容量的命中率响应强，C 有直接的多轮 retract 日志和个体 TPOT 长尾，D 的长输入到达与普通流式请求 ITL 尖刺有时间关联。这些信号足以给在线诊断排序候选原因。B、D 同样可能发生抢占，仅凭单个高水位或 ITL 尖刺无法识别唯一根因。人工构造流量与阶段边界只用于评估，原生排序策略没有收到业务类别。这次测得的是可搜索空间中的静态配置上限，尚未测量 Agent 的识别与决策效果。",
    ]
    for r, w in wins.items():
        local = w["Coupled"]
        alt = min(
            (
                m
                for m in normal[r].values()
                if m["throughput"] >= 0.95 * w["Default-FCFS"]["throughput"]
            ),
            key=lambda m: m["J2"],
        )
        if alt["J2"] < local["J2"]:
            findings.append(
                f"{r} 的交叉验证另发现 {config_str(alt['config'])}，J₂ {alt['J2']:.3f}，比预选赢家又低 {gain(local['J2'],alt['J2']):.1f}%。主表保留交叉测试前的选项。"
            )
    return findings


def report(root, dest):
    f, normal, repeats = get(root)

    def pct(x):
        return f"{x:+.1f}%"

    out = [
        "# SGLang 分阶段联合调优的实测上限",
        f"原始记录与全部扫描结果位于 `{root}`。每阶段 180 秒开环到达，随后排空。`J₂` 和 `J₃` 越低越好。",
        "## 轨迹与校准",
        table(
            [
                "阶段/GPU",
                "请求数",
                "输入 min–max / 均值",
                "输出 min–max / 均值",
                "SHA-256",
            ],
            [
                [
                    f"{r}/{GPU[r]}",
                    s["requests"],
                    f"{s['input_range']} / {s['input_mean']:.1f}",
                    f"{s['output_range']} / {s['output_mean']:.1f}",
                    f"`{s['sha256']}`",
                ]
                for r, s in f["traces"].items()
            ],
        ),
    ]
    cal = []
    for d in sorted((root / "calibration").iterdir()):
        if not d.is_dir():
            continue
        if (
            (d / "client.json").exists()
            and not (d / "failure.json").exists()
            and not (d / "metrics.json").exists()
        ):
            score(d, root)
        if (d / "metrics.json").exists():
            m = json.loads((d / "metrics.json").read_text())
            cal.append(
                [
                    d.name,
                    m["n"],
                    f"{100*m['kv_usage']:.1f}/{100*m['kv_usage_peak']:.1f}",
                    f"{100*m['cache_hit']:.1f}",
                    m["retract_rounds"],
                    m["retract"],
                    f"{m['waiting_p95']:.1f}",
                ]
            )
        else:
            cal.append([d.name, "未通过", "—", "—", "—", "—", "—"])
    out.extend(
        [
            table(
                [
                    "默认 CLI 校准",
                    "成功请求",
                    "KV 均值/峰值 %",
                    "前缀命中 %",
                    "retract 轮",
                    "被抢占次数",
                    "waiting P95",
                ],
                cal,
            ),
            "B 含八组 8,192-token 热前缀，每五次到达有三次访问热前缀。其余请求使用独立首 token。C 的预算比实际输出多 64 tokens。第一轮 C 在抢占恢复后，基于最小生成长度的停机无法保证精确长度，提前中止并保留失败日志。最终 C 用原生采样参数强制生成单 token 数字，并在指定次数的有界正则命中时结束。额外的采样与字符串匹配开销贯穿 C 的所有对照。A 第一版突发下峰值接近满池，缩小单次突发后再冻结。",
            "服务逐次全新启动，Qwen3-0.6B、CUDA Graph、overlap、seed 42、同一 KV 容量、半秒采样、相同三次 warmup 和 flush。缺省旋钮为 chunk 4096、prefill 16384、running auto、保守系数 1、LRU、mixed 开启。当前检出的原生 CLI 支持 FCFS、HRRN、SPF、LPM、LOF。此版本的 mixed 开关为显式传入或省略 `--enable-mixed-chunk`。",
        ]
    )
    base = {r: normal[r][label(DEFAULT)] for r in GPU}
    out.extend(calibration_findings(root, base))
    issue_files = sorted(
        p
        for stage in ("runs", "confirm", "ablation")
        for p in (root / stage).glob("*/*/infeasible.json")
    )
    if issue_files:
        out.extend(
            [
                "## 运行中止记录",
                table(
                    ["阶段", "配置", "阶段/轮次", "首个服务错误"],
                    [
                        [
                            p.parent.parent.name,
                            p.parent.name,
                            p.relative_to(root).parts[0],
                            failure_text(p),
                        ]
                        for p in issue_files
                    ],
                ),
            ]
        )
    selection = root / "selected.json"
    if not selection.exists() or not (root / "validation_complete.json").exists():
        out.extend(
            [
                "## 执行进度",
                "当前为阶段性报告。候选扫描、交叉验证或独立复跑仍在进行。",
                table(
                    [
                        "阶段",
                        "11 个预设候选中有效",
                        "已知无法完整服务",
                        "已完成独立复跑",
                    ],
                    [
                        [
                            r,
                            sum(label(c) in normal[r] for c in configs(r)),
                            sum(
                                (
                                    root / "runs" / r / label(c) / "infeasible.json"
                                ).exists()
                                for c in configs(r)
                            ),
                            len(repeats[r]),
                        ]
                        for r in GPU
                    ],
                ),
            ]
        )
        dest.write_text("\n\n".join(out) + "\n")
        return
    cross_configs = {
        r: roles["Coupled"] for r, roles in json.loads(selection.read_text()).items()
    }
    selected = {}
    for r in GPU:
        candidates = configs(r)
        selected[r] = choose(candidates, [normal[r].get(label(c)) for c in candidates])
    wins = {
        r: {role: normal[r].get(label(c)) for role, c in row.items()}
        for r, row in selected.items()
    }

    def passes(r, m):
        return m is not None and m["throughput"] >= 0.95 * base[r]["throughput"]

    out.extend(
        [
            "## 核心收益拆解",
            "所有 Oracle 在已扫描、完整成功且输出吞吐达到同期 Default-FCFS 的 95% 的配置中取最低 J₂。Knobs-Only 固定 FCFS，Coupled 候选包含两类单独调优结果。J₃ 随同一配置报告。毫秒为延迟单位。",
            table(
                [
                    "阶段",
                    "角色",
                    "策略与变动",
                    "J₂",
                    "J₃",
                    "P99 TTFT",
                    "P95 TPOT",
                    "P99 ITL",
                    "输出 tok/s",
                    "清空 s",
                    "截断数",
                ],
                [
                    (
                        [
                            r,
                            k,
                            config_str(m["config"]),
                            f"{m['J2']:.3f}",
                            f"{m['J3']:.3f}",
                            f"{m['ttft_p99']:.1f}",
                            f"{m['tpot_p95']:.2f}",
                            f"{m['itl_p99']:.2f}",
                            f"{m['throughput']:.1f}",
                            f"{m['elapsed']:.1f}",
                            m["censored"],
                        ]
                        if m
                        else [
                            r,
                            k,
                            config_str(selected[r][k]),
                            *(["未完整成功"] + ["—"] * 7),
                        ]
                    )
                    for r in GPU
                    for k, m in wins[r].items()
                ],
            ),
        ]
    )
    delta = []
    for r, w in wins.items():
        best = w["Coupled"]
        deltas = [
            pct(gain(w[k]["J2"], best["J2"])) if w[k] else "未完整成功"
            for k in ("Default-FCFS", "Default-HRRN", "Policy-Only", "Knobs-Only")
        ]
        rep = repeats[r]
        cr = rep.get(label(best["config"]))
        pr = rep.get(label(w["Policy-Only"]["config"]))
        br = rep.get(label(DEFAULT))
        delta.append(
            [
                r,
                *deltas,
                pct(gain(pr["J2"], cr["J2"])) if cr and pr else "—",
                (
                    pct(100 * (cr["throughput"] / br["throughput"] - 1))
                    if cr and br
                    else "—"
                ),
            ]
        )
    out.append(
        table(
            [
                "阶段",
                "相对 FCFS",
                "相对 HRRN",
                "相对只换策略",
                "相对只换旋钮",
                "独立复跑相对只换策略",
                "复跑吞吐相对 FCFS",
            ],
            delta,
        )
    )
    out.extend(
        [
            "## 跨阶段冲突",
            "每列对应一个阶段和该阶段固定的 GPU。每格依次为 J₂ / J₃ / P99 TTFT / P95 TPOT / P99 ITL / 输出 tok/s。† 表示当地吞吐护栏未通过。",
        ]
    )
    cells = []
    for config in cross_configs.values():
        cells.append(
            [
                config_str(config),
                *[
                    (
                        (
                            " / ".join(
                                f"{m[k]:.2f}"
                                for k in (
                                    "J2",
                                    "J3",
                                    "ttft_p99",
                                    "tpot_p95",
                                    "itl_p99",
                                    "throughput",
                                )
                            )
                            + ("" if passes(r, m) else " †")
                        )
                        if m
                        else "未完整成功"
                    )
                    for r in GPU
                    for m in [normal[r].get(label(config))]
                ],
            ]
        )
    out.append(table(["配置", *GPU], cells))
    for r, config in cross_configs.items():
        best = selected[r]["Coupled"]
        if best != config:
            measured = "、".join(stage for stage in GPU if label(best) in normal[stage])
            out.append(f"{config_str(best)} 的实测阶段为 {measured}。")
    # Compare fixed configurations that were actually measured on all four devices/regimes.
    common = set.intersection(*(set(v) for v in normal.values()))
    common = [k for k in common if all(passes(r, normal[r][k]) for r in GPU)]
    regret = lambda r, k: normal[r][k]["J2"] / wins[r]["Coupled"]["J2"] - 1
    fixed = min(sorted(common), key=lambda k: max(regret(r, k) for r in GPU))
    out.append(
        "四阶段吞吐均达标的共同实测配置中，最小化最坏阶段相对损失得到 "
        + config_str(normal["A"][fixed]["config"])
        + "。其相对各阶段搜索赢家的 J₂ 变化为 "
        + "、".join(f"{r} {pct(100*regret(r,fixed))}" for r in GPU)
        + "。不同 GPU 间仅比较各自相对本地基线的变化。"
    )
    out.extend(
        [
            "## 引擎遥测与 decode 干扰",
            table(
                [
                    "阶段",
                    "配置",
                    "KV 均/峰 %",
                    "可淘汰 tokens 均值",
                    "缓存命中 %",
                    "retract 轮/次数",
                    "waiting 均/P95",
                    "running 均/P95",
                    "TPOT 均/P95 ms",
                    "ITL P95/P99 ms",
                ],
                [
                    [
                        r,
                        k,
                        f"{100*m['kv_usage']:.1f}/{100*m['kv_usage_peak']:.1f}",
                        f"{m['evictable']:.0f}",
                        f"{100*m['cache_hit']:.1f}",
                        f"{m['retract_rounds']}/{m['retract']}",
                        f"{m['waiting']:.1f}/{m['waiting_p95']:.0f}",
                        f"{m['running']:.1f}/{m['running_p95']:.0f}",
                        f"{m['tpot_mean']:.2f}/{m['tpot_p95']:.2f}",
                        f"{m['itl_p95']:.2f}/{m['itl_p99']:.2f}",
                    ]
                    for r, w in wins.items()
                    for k in ("Default-FCFS", "Coupled")
                    for m in [w[k]]
                ],
            ),
        ]
    )
    d = wins["D"]
    out.append(
        "D 对普通请求的逐 token 间隔做时间关联。长 prompt 到达后 0.5 s 内或跨过该时段的间隔，与其余间隔的 P99 分别为 "
        + "，".join(
            f"{k} {d[k]['near_itl_p99']:.1f}/{d[k]['other_itl_p99']:.1f} ms"
            for k in ("Default-FCFS", "Coupled")
        )
        + "。"
    )
    out.extend(
        [
            "## 旋钮干预与组合效果",
            "以下是局部配对对照。固定策略的旋钮收益以及相同旋钮下更换策略的收益，均从同一阶段、同一 GPU 的 J₂ 计算。复合干预只支持对整组参数作解释。",
        ]
    )
    pairs = []
    for r, bundles in DESIGN.items():
        for knobs, policies in bundles:
            for pol in policies:
                c = DEFAULT | knobs | {"policy": pol}
                combo = normal[r].get(label(c))
                default = normal[r].get(label(DEFAULT | {"policy": pol}))
                knob = normal[r].get(label(DEFAULT | knobs))
                pairs.append(
                    [
                        r,
                        config_str(c),
                        (
                            pct(gain(default["J2"], combo["J2"]))
                            if default and combo
                            else "—"
                        ),
                        pct(gain(knob["J2"], combo["J2"])) if knob and combo else "—",
                        "通过" if passes(r, combo) else "未通过",
                    ]
                )
    out.append(
        table(
            ["阶段", "联合配置", "同策略调旋钮收益", "同旋钮换策略收益", "吞吐护栏"],
            pairs,
        )
    )
    spf = [
        m
        for r in ("B", "D")
        for c in configs(r)
        if c["policy"] == "shortest-prefill-first"
        for m in [normal[r].get(label(c))]
        if m
    ]
    if spf:
        out.extend(
            [
                "### B 和 D 的 SPF 配置",
                table(
                    [
                        "阶段",
                        "配置",
                        "完成请求",
                        "J₂",
                        "J₃",
                        "P99 TTFT ms",
                        "P95 TPOT ms",
                        "P99 ITL ms",
                        "输出 tok/s",
                        "吞吐护栏",
                        "抢占次数",
                    ],
                    [
                        [
                            m["regime"],
                            config_str(m["config"]),
                            m["n"],
                            f"{m['J2']:.3f}",
                            f"{m['J3']:.3f}",
                            f"{m['ttft_p99']:.1f}",
                            f"{m['tpot_p95']:.2f}",
                            f"{m['itl_p99']:.2f}",
                            f"{m['throughput']:.1f}",
                            "通过" if passes(m["regime"], m) else "未通过",
                            m["retract"],
                        ]
                        for m in spf
                    ],
                ),
            ]
        )
    abl = {}
    for file in (root / "ablation" / "D").glob("*/metrics.json"):
        m = json.loads(file.read_text())
        assert (
            m["sha256"] == f["traces"]["D"]["sha256"]
            and m["kv"] == f["kv"]
            and m["gpu"] == GPU["D"]
        )
        m["run_dir"] = str(file.parent.relative_to(root))
        abl[label(m["config"])] = m
    pareto_table, pareto_details = pareto_summary(normal, repeats, abl)
    interventions = [
        (r, field, pol, DEFAULT | {"policy": pol}, DEFAULT | knobs | {"policy": pol})
        for r, field in (("A", "chunk"), ("B", "eviction"), ("C", "conservative"))
        for knobs, names in DESIGN[r][:1]
        for pol in ["fcfs", *names]
    ]
    interventions.extend(
        ("D", field, "fcfs", D_SMALL, c) for field, c in D_ABLATIONS.items()
    )
    singles, effects = [], {}
    for r, field, pol, before, after in interventions:
        orig = normal[r].get(label(before))
        new = normal[r].get(label(after)) or (
            abl.get(label(after)) if r == "D" else None
        )
        row = [r, pol, f"{field} {before[field]} → {after[field]}"]
        if orig and new:
            effects.setdefault(field, []).append(gain(orig["J2"], new["J2"]))
            row.extend(
                [pct(gain(orig[k], new[k])) for k in ("J2", "tpot_p95", "itl_p99")]
            )
            row.append(pct(100 * (new["throughput"] / orig["throughput"] - 1)))
        else:
            row += ["—"] * 4
        singles.append(row)
    out.extend(
        [
            "### 一次只动一个旋钮",
            "正值表示该指标改善。D 的三项独立诊断以 FCFS、chunk 512、prefill 4096、其余缺省为参照，在选择赢家后执行。其余行在对应的默认旋钮上执行。running 0 表示自动。",
            table(
                [
                    "阶段",
                    "策略",
                    "单独干预",
                    "J₂ 收益",
                    "P95 TPOT 收益",
                    "P99 ITL 收益",
                    "吞吐变化",
                ],
                singles,
            ),
        ]
    )
    small = [key for key, values in effects.items() if max(map(abs, values)) < 5]
    out.append(
        "各单旋钮在相应策略和负载下观测到的 J₂ 改善范围为 "
        + "，".join(f"{k} {min(v):+.1f}% 至 {max(v):+.1f}%" if len(v)>1 else f"{k} {v[0]:+.1f}%" for k,v in effects.items())
        + "。所有配对中 J₂ 绝对变化均不足 5% 的旋钮为 " + ("、".join(small) or "无")
        + "。这些局部结果不能外推到所有流量或硬件。"
    )
    dm = min(
        (m for m in normal["D"].values() if passes("D", m)), key=lambda m: m["itl_p99"]
    )
    tt = wins["D"]["Coupled"]
    out.append(
        f"D 中，吞吐达标时 P99 ITL 最低的配置为 {config_str(dm['config'])}，ITL {dm['itl_p99']:.2f} ms、P95 TPOT {dm['tpot_p95']:.2f} ms、J₂ {dm['J2']:.3f}。按预设 J₂ 目标选出的配置对应 {tt['itl_p99']:.2f} ms、{tt['tpot_p95']:.2f} ms、{tt['J2']:.3f}。"
    )
    out.extend(
        [
            "## 完整延迟与窗口敏感性",
            table(
                [
                    "阶段",
                    "角色",
                    "TTFT 均/P50/P95/P99/最大 ms",
                    "窗内 J₂/J₃",
                    "排空 J₂/J₃",
                    "未出首 token 数",
                    "窗后排空 s",
                ],
                [
                    [
                        r,
                        k,
                        " / ".join(
                            f"{m[i]:.1f}"
                            for i in (
                                "ttft_mean",
                                "ttft_p50",
                                "ttft_p95",
                                "ttft_p99",
                                "ttft_max",
                            )
                        ),
                        f"{m['J2']:.3f}/{m['J3']:.3f}",
                        f"{m['drained_J2']:.3f}/{m['drained_J3']:.3f}",
                        m["censored"],
                        f"{m['drain_after_window']:.2f}",
                    ]
                    for r, w in wins.items()
                    for k, m in w.items()
                    if m
                ],
            ),
        ]
    )
    out[2:2] = conclusions(normal, repeats, wins, common, fixed)
    scan_count = sum(len(runs) for runs in normal.values())
    confirm_count = sum(len(runs) for runs in repeats.values())
    frozen_runs = scan_count + confirm_count + len(abl)
    pareto_section = [
        "## P99 ITL 护栏下的 Pareto 汇总",
        f"使用四段冻结负载中的 {frozen_runs} 次有效运行。同配置多次运行时，J₂、J₃ 和输出吞吐取均值，P99 ITL 取各次运行的最大值。先要求吞吐达到本阶段默认 FCFS 的 95%，再应用 60 ms 或 120 ms 的 ITL 上限。Pareto 前沿同时最小化 J₂ 和 P99 ITL、最大化输出吞吐。表中展示前沿里 J₂ 最低的一点，完整前沿见 `analysis.json`。",
        pareto_table,
    ]
    calibration_heading = out.index("## 轨迹与校准")
    out[calibration_heading:calibration_heading] = pareto_section
    near_section, near_details = near_capacity_results(root, f, base["C"])
    out.extend(near_section)
    out.extend(
        [
            "## 口径与复现",
            "主评分以实测 HTTP 发起时刻为到达。窗内未出首 token 的请求计至 180 秒，分母一律为 1 + 原始输入长度 / 20000。完整 TTFT、ITL、TPOT 和吞吐覆盖全部请求直至排空。吞吐为全部输出 token 数除以从 trace 原点到全部完成的时间。每条请求均核对引擎回传 ID、输入/实际输出长度，逐 token SSE 事件计时。TPOT 排除首 token，ITL 按全部相邻 token 间隔汇总。KV 水位指活跃不可淘汰用量，缓存命中按总命中 prompt tokens / 总输入 tokens 算。retract 根据服务日志和 Prometheus 累计计数交叉核对。原始全量逐次结果见 `all_runs.csv`，含排空后 J₂/J₃、完整五项 TTFT、调度迟发 P99 及加载采样数。",
            "复现实验命令见同目录 [README](README.md)。",
        ]
    )
    allrows = [
        dict(series=series, **m)
        for series, entries in [("scan", normal), ("confirm", repeats)]
        for runs in entries.values()
        for m in runs.values()
    ]
    allrows.extend(dict(series="ablation", **m) for m in abl.values())
    out.append(
        f"冻结后有 {len(allrows)} 次有效运行（含四次基准），逐条核对通过 {sum(m['n'] for m in allrows):,} 个请求实例。"
    )
    dest.write_text("\n\n".join(out) + "\n")
    (root / "REPORT.md").write_text(dest.read_text())
    with (root / "all_runs.csv").open("w") as s:
        writer = csv.DictWriter(s, fieldnames=list(allrows[0]))
        writer.writeheader()
        writer.writerows(allrows)
    write(
        root / "analysis.json",
        dict(
            roles=selected,
            cross_configs=cross_configs,
            pareto_itl=pareto_details,
            near_capacity_C=near_details,
            common_static=fixed,
            common_count=len(common),
            regrets={r: regret(r, fixed) for r in GPU},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, default=Path(__file__).with_name("REPORT.md"))
    a = p.parse_args()
    report(a.root, a.output)
