"""Render the calibration report exclusively from the audited observations."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from decisions import DELTAS, REGIMES, SCALES, UNITS
from prepare import WIDTHS


def pct(x):
    return f"{100*x:.1f}%"


def ratio(k, n):
    return f"{k}/{n} ({pct(k/n)})"


def fmt(xs, digits=3):
    return " / ".join(f"{x:.{digits}f}" for x in xs)


def report(root):
    read = lambda p: json.loads((root / p).read_text())
    info = {r: read(f"{r}/audit.json") for r in REGIMES}
    ref = {r: read(f"{r}/reference.json") for r in REGIMES}
    rec, mat, guards, path, repairs, tails, pairs, noise, passage, decisions = [
        read(f"{k}.json")
        for k in (
            "recommendation",
            "matrix",
            "guards",
            "path",
            "repairs",
            "tails",
            "pairs",
            "noise",
            "passage",
            "decisions",
        )
    ]
    w, d, scale = rec["width"], rec["margin"], rec["scale"]
    sections = []

    def para(s):
        sections.append(s + "\n")

    def table(cols, rows):
        def line(cells):
            return "| " + " | ".join(map(str, cells)) + " |"

        para(
            "\n".join(
                [line(cols), line(["---"] * len(cols)), *(line(row) for row in rows)]
            )
        )

    para("# Milestone 1 · SGLang 在线 A/A 基线标定")
    para(
        f"三段各 1,200 秒的开环 GPU 实测共完成 **{sum(v['success'] for v in info.values()):,} 条请求**。"
        f"每段只启动一个 scheduler，三组窗长共享一条连续流。逐条核对 trace RID、输入长度、实际输出 token 数、完整首末 token 和每个 token 的 scheduler 结算序号。"
    )
    if read("B/launch.json").get("spf_backport"):
        attempts = sorted((root / "attempts").glob("B-*/server.log"))
        para(
            "**B 的代码条件**。A、D 使用当前工作树。B 的完整 20 分钟数据使用隔离的 dense-KV 修复，"
            "按上游 c7e8a6ea18（#50955）为 SPF 已截开的 chunk 预留剩余输入和 decode 额度。"
            "只在 B 容器内挂载结果目录里的单文件副本。同一 B 流的所有窗口使用同一实现与旋钮。"
            "当前引擎在相同负载下的可用性应单独判断。"
            f" [隔离改动]({root/'isolated-spf/backport.diff'})"
        )
        for log in attempts:
            text = log.read_text()
            error = re.search(
                r"Try to allocate (\d+) tokens\.\nAvailable full tokens: (\d+)", text
            )
            if error:
                para(
                    f"{log.parent.name} 在预热流量中申请 {error[1]} 个 KV token，可用 {error[2]} 个，服务提前退出。"
                    f"此轮未产生完整 A/A 窗口。 [服务日志]({log})"
                )
    para("## 在线参数建议")
    para(
        f"**试运行 {w} s，其中 burn-in 15 s，收益门槛 {pct(d)}。** 对原有 token ITL SLO 采用 token 口径、单侧 Wilson δ=0.01，同一护栏连续两窗越线触发。"
        f"可比性取 Θ_verify = diag({', '.join(f'{v:.4g}' for v in rec['theta'])})。"
        f"这组窗长与收益门槛下，三个负载合计的表观改善率为 {pct(rec['pooled'])}，最差负载为 {pct(rec['worst'])}。"
    )
    if not rec["meets_budget"]:
        para(
            "**给定网格未达到逐负载 ≤5% 的目标。** 上述参数是网格内的保守起点。单对窗口的改善不能独自支撑自动转正。"
        )
    else:
        para(
            "该组合达到本次样本内的逐负载 ≤5% 筛选目标。后续独立 A/A 流仍需检验这一误报水平。"
        )
    enough = [a for a in mat if a["width"] == w and a["delta"] == d]
    para(
        "建议参数下的相邻可比对为 "
        + "，".join(f"{a['regime']} {ratio(a['k'],a['n'])}" for a in enough)
        + "。"
        "窗长与收益门槛在同一份数据上选择。即使独立对重复 6 次均无误报，误报率的单侧 95% 精确上限仍约为 39%。相邻对还共享一个窗口。"
    )
    sub = [x for x in path if x["width"] == w and x["unit"] == "token"]
    evidence = []
    for dz in (0.05, 0.01):
        entries = [x for x in sub if x["delta"] == dz]
        evidence.append(
            f"δ={dz:.2f} 为 {sum(x['double_ref_null'] for x in entries)}/{sum(x['pairs'] for x in entries)}"
        )
    para(
        "在建议窗长下，只计整段参考合规的护栏，同一项连续两窗触发的次数按置信水平分别为 "
        + "，".join(evidence)
        + "。选择 0.01 优先控制误触。A/A 没有已知真实退化样本，检出功效还需单独测量。"
    )
    para("## 负载、时间与完整性")
    table(
        [
            "负载 / 卡",
            "策略 · chunk / prefill / running · eviction · mixed",
            "流量 req/s",
            "完成 / 计划",
            "平均输入 / 输出 tok",
            "总输出 tok",
            "末请求结束 s",
            "scheduler PID",
        ],
        (
            [
                r + " / " + str(a["gpu"]),
                f"{a['config']['new_schedule_policy']} · {a['config']['chunked_prefill_size']} / {a['config']['max_prefill_tokens']} / {a['config']['max_running_requests']} · {a['config']['radix_eviction_policy']} · {a['config']['enable_mixed_chunk']}",
                a["rate"],
                f"{a['success']}/{a['requests']}",
                f"{a['input_mean']:.1f} / {a['output_mean']:.1f}",
                f"{a['total_output_tokens']:,}",
                f"{a['end']:.2f}",
                a["scheduler_pid"],
            ]
            for r, a in info.items()
        ),
    )
    table(
        [
            "负载",
            "输入 / 输出 token 范围",
            "trace SHA-256",
            "同配置 POST 数",
            "切换 RTT P50 / Max (ms)",
            "发流晚点 P95 / Max (ms)",
        ],
        (
            [
                r,
                f"{a['input_range']} / {a['output_range']}",
                f"`{a['sha256']}`",
                a["switches"],
                fmt([a["switch_ms"][0], a["switch_ms"][-1]], 2),
                fmt(a["send_delay_ms"][-2:], 2),
            ]
            for r, a in info.items()
        ),
    )
    para(
        "GPU 均为 RTX 3090 Ti，Qwen3-0.6B，seed 42，KV 池 65,536 tokens，overlap 和 CUDA Graph 开启。"
        "每个实例统一做三次 warmup、flush_cache，启动被动观察策略，再连续注入 20 分钟流量。前 300 s 建立滚动前缀历史。"
        "在三种窗长的边界并集发送真实 no-op，逐次校验响应的 old_config、new_config 以及策略名。"
        "计分区间从对应边界的成功应答后 15 s 到下一边界发出控制请求前，名义有效时长分别为 45、75、105 s。"
        "长窗内可能有短窗的同配置控制请求。120 s 档取七个完整窗，余下 60 s 仍正常运行。不同窗长的样本相互重叠。"
    )
    para(
        "**稳态到达下的引擎状态**。下面每个区间均为连续 300 s，TTFT 用该区间新到达请求的最终首 token。"
    )
    table(
        [
            "负载",
            "区间 s",
            "到达数",
            "waiting 均值 / 峰值",
            "TTFT 均值 / P95 (s)",
            "关窗未出首 token",
            "抢占事件",
        ],
        (
            [
                r,
                f"{a['start']}–{a['end']}",
                a["n"],
                f"{a['waiting_mean']:.1f} / {a['waiting_peak']}",
                fmt([a["ttft_mean"], a["ttft_p95"]], 2),
                a["first_pending"],
                a["retract_events"],
            ]
            for r in REGIMES
            for a in read(f"{r}/phases.json")
        ),
    )
    d_phases = read("D/phases.json")
    para(
        f"D 的外生到达每个 5 分钟均为 {d_phases[0]['n']:,} 条，平均等待队列从 "
        f"{d_phases[0]['waiting_mean']:.1f} 变为 {d_phases[-1]['waiting_mean']:.1f}，平均 TTFT 从 "
        f"{d_phases[0]['ttft_mean']:.2f} s 变为 {d_phases[-1]['ttft_mean']:.2f} s。"
        "同配置 A/A 保留了这一过程。解释 D 的改善率时需同时看绝对波动与队列趋势，"
        "持续变慢也能给出很低的单向假改善率。"
    )
    para("## J₂ 表观改善与防抖")
    para(
        "分母固定为 1 + 原始输入长度 / 20,000。只统计计分区间内新到达请求，关窗 pending 采用已等待时长。"
        "下表报告可比相邻对中 1 − J₂_new / J₂_old 达到门槛的比例。此处单独衡量收益门槛的辨别力。"
    )
    table(
        [
            "负载",
            "窗 s",
            "可比 / 全部",
            *[pct(x) for x in DELTAS],
            "绝对波动 P50 / P90 / P95 / Max (%)",
        ],
        (
            [
                n["regime"],
                n["width"],
                f"{n['comparable']}/{n['total']}",
                *[
                    pct(a["rate"])
                    for a in mat
                    if (a["regime"], a["width"]) == (n["regime"], n["width"])
                ],
                fmt([100 * x for x in n["abs_gain"]], 1),
            ]
            for n in noise
        ),
    )
    para(
        "先选各负载实测表观改善率均 ≤5% 的组合，优先保留较小的可检测收益，再取较短窗。若无解，在 15% 档最小化各负载最差误判率，平局看汇总误判率。"
        "原始分子、分母及使用最终首 token 的敏感性对照见 [matrix.csv]("
        + str(root / "matrix.csv")
        + ")。"
    )
    para("## 合规护栏与两窗告警")
    para(
        "整段参考取运行第 300–1,200 s。各列为违约数 / 对应暴露数。token 按客户端相邻输出间隔到达的后一个 token 落窗。"
        "步级按真实 scheduler 结算批次和 RID、token 序号对齐 SSE，任何参与 decode 的行发生 >120 ms 间隔即计一次，最后一个对应输出可见时计入。"
        "请求级统计窗内至少一个可观察间隔的 RID，任何间隔超限即计一次。另存 scheduler 两次结算间隔作为服务端步级诊断。"
        "TTFT 以新到达请求的截断 S_i>2 为违约。抢占以窗内至少一次被抢占的独立 RID 为分子，已进入引擎至终止的生命周期与窗口相交的 RID 为分母。"
    )
    table(
        [
            "负载",
            "token ITL P99 ms",
            "token ITL",
            "decode 步 ITL",
            "请求 ITL",
            "TTFT 超预算",
            "抢占",
            "J₂ 完整",
        ],
        (
            [
                r,
                f"{q['itl_p99_ms']:.2f}",
                *[
                    f"{k:,}/{n:,} ({100*k/n:.3f}%)"
                    for k, n in [q[m] for m in (*UNITS, "ttft", "ret")]
                ],
                f"{q['j_full']:.3f}",
            ]
            for r, q in ref.items()
        ),
    )
    b = ref["B"]
    para(
        f"B 的实测 token ITL P99 为 **{b['itl_p99_ms']:.2f} ms**，与 120 ms 相差 {abs(b['itl_p99_ms']-120):.2f} ms。"
        f"慢 token 占 {100*b['token'][0]/b['token'][1]:.3f}%，与 1% 预算相差 {abs(100*b['token'][0]/b['token'][1]-1):.3f} 个百分点。"
        "三种 ITL 样本单位对应不同事件概率，沿用 1% 可直接观察告警负担。按步或按请求聚合会改变 SLO。同批 token 的相关性也使 token 级名义置信水平偏乐观。"
    )
    para(
        "**路径①**。每格为「单窗触发数 / 窗口数。同一护栏连续两窗触发数 / 相邻对数」。"
        "前三列覆盖任一护栏，末三列只计整段参考率 ≤ α 的护栏告警，作为稳态误报的经验近似。真值未知，持续违约时的告警应计入检出。"
    )
    path_index = {(a["regime"], a["width"], a["delta"], a["unit"]): a for a in path}

    def counts(a, single, double):
        return f"{a[single]}/{a['windows']} · {a[double]}/{a['pairs']}"

    table(
        [
            "负载",
            "窗 s",
            "δ",
            "全部 · token",
            "全部 · 步",
            "全部 · 请求",
            "参考合规 · token",
            "参考合规 · 步",
            "参考合规 · 请求",
        ],
        (
            [
                r,
                ww,
                delta,
                *[
                    counts(path_index[r, ww, delta, u], s, t)
                    for s, t in (
                        ("single", "double"),
                        ("single_ref_null", "double_ref_null"),
                    )
                    for u in UNITS
                ],
            ]
            for r in REGIMES
            for ww in WIDTHS
            for delta in (0.05, 0.01)
        ),
    )
    para(
        "**ITL 单独触发**。每格同样给出单窗与双窗分子、分母。TTFT、抢占及引擎步口径的各窗长明细见 [guards.csv]("
        + str(root / "guards.csv")
        + ")。"
    )
    idx = {(a["regime"], a["width"], a["delta"], a["metric"]): a for a in guards}
    table(
        [
            "负载",
            "窗 s",
            "token δ=.05",
            "步 δ=.05",
            "请求 δ=.05",
            "token δ=.01",
            "步 δ=.01",
            "请求 δ=.01",
        ],
        (
            [
                r,
                ww,
                *[
                    counts(idx[r, ww, delta, u], "single", "double")
                    for delta in (0.05, 0.01)
                    for u in UNITS
                ],
            ]
            for r in REGIMES
            for ww in WIDTHS
        ),
    )
    para(
        "**B 的伪合规修复**。同配置在可比相邻窗内从违约变成消除全部违约，记录一次误翻。"
        "Wilson 判定使用单侧 z=1.645 / 2.326，并要求旧违约项的新点估计 ≤α 或相对下降至少 20%。"
        "20% 是本次对设计中“实质降幅”的取值。括号给出仅接受点估计回线内的敏感性计数。"
    )
    ix = {(a["width"], a["unit"], a["delta"]): a for a in repairs if a["regime"] == "B"}
    table(
        [
            "窗 s",
            "ITL 单位",
            "可比对",
            "裸点（严格）",
            "Wilson .05（严格）",
            "Wilson .01（严格）",
        ],
        (
            [
                ww,
                u,
                ix[ww, u, 0]["pairs"],
                *[
                    f"{ix[ww,u,z]['repair']} ({ix[ww,u,z]['strict_repair']})"
                    for z in (0, 0.05, 0.01)
                ],
            ]
            for ww in WIDTHS
            for u in UNITS
        ),
    )
    para(
        "**完整词典序回放**。以下使用建议窗长、门槛、token 与 δ=.01。先过可比性门禁，再算三项护栏、30 s 尾追与收益。"
        "双方仍违约时，优先减少违约项数。项集相同时要求旧主违约率相对下降 ≥20%，且新上界低于旧下界，才判尽力改善。"
    )
    table(
        [
            "负载",
            "比较对",
            "表观 J₂ 改善 / 合规修复 / 尽力改善",
            "保持 / 拒绝",
            "存疑或不可比",
        ],
        (verdict_row(r, w, decisions) for r in REGIMES),
    )
    accepted_rows = [a for a in decisions if a["width"]==w and a["unit"]=="token" and a["delta"]==.01 and a["decision"] in ("repair","fewer_breaches","smaller_breach")]
    for a in accepted_rows:
        lookup = {q["target"]:q for q in read(f"{a['regime']}/windows.json") if q["width"]==w}
        first, second = lookup[a["old"]], lookup[a["new"]]
        para(f"{a['regime']} 在 {a['old']} s → {a['new']} s 两个起点的相邻窗被判为 {a['decision']}，"
             f"此时截断 J₂ 从 {first['j_close']:.3f} 变为 {second['j_close']:.3f}。"
             "同配置下的这次转正来自护栏优先分支，单独调高 J₂ 收益门槛无法消除它。")
    para("## 6 维可比性门禁")
    para(
        "到达取客户端真实开始提交时间。每次到达用过去 300 s 的历史计算最长连续匹配，R_prefix 按 token 加权。"
        "η_hot 采用每个到达更新前的历史快照，窗内先求请求加权平均再做 s(x)=x/(1+x)。"
        "扫描原始 ID 校验每个冷根、共享前缀首个 suffix token 均唯一、每个热组完整的 8,192 token 前缀一致且组间根不同。"
        "因此按组维护过去 5 分钟出现数，与去重前缀路径节点计算等价。相邻到达间隔和输入长度的 CV 都使用总体标准差。"
    )
    table(
        [
            "负载",
            "窗 s",
            "|Δ lnλ|",
            "|Δ lnL|",
            "|Δ s(CV_IAT)|",
            "|Δ s(CV_in)|",
            "|Δ R_prefix|",
            "|Δ s(η_hot)|",
            "原始 L₂ P50/90/95/Max",
            "标定 L₂ P50/90/95/Max",
        ],
        (
            [
                a["regime"],
                a["width"],
                *[fmt(x, 4) for x in a["phi_abs"]],
                fmt(a["raw_l2"], 4),
                fmt(a["distance"], 3),
            ]
            for a in noise
        ),
    )
    para(
        "六个分量均列绝对差的 P50 / P90 / P95。距离为未平均的欧氏范数，严格小于 1 即通过。"
        "固定对角基向量 (0.10, 0.10, 0.05, 0.05, 0.05, 0.05) 扫一个尺度 c。"
        "取每个负载×窗长通过率 ≥90%、合计 ≥95% 的最小网格尺度。热工作集若在同一段恒定，其容忍度无法从该段估出。"
    )
    table(
        [
            "对角尺度 c",
            "A 60/90/120 (%)",
            "B 60/90/120 (%)",
            "D 60/90/120 (%)",
            "汇总通过 / 对",
        ],
        (
            [
                s,
                *[
                    fmt(
                        [
                            100 * a["rate"]
                            for a in passage
                            if a["scale"] == s and a["regime"] == r
                        ],
                        0,
                    )
                    for r in REGIMES
                ],
                ratio(sum(a["passed"] for a in passage if a["scale"] == s), len(pairs)),
            ]
            for s in SCALES
        ),
    )
    para("## 关窗截断、冻结 ID 与尾追")
    para(
        "每窗固定同一批 RID。表中四个 J₂ 是各窗指标的等权均值。相对低估为 (J₂_full−J₂_close)/J₂_full。"
        "存疑列使用建议收益门槛，在可比对上仅检查 J₂ 证据。候选下界已经输则可判败。仍可能达标但冻结 RID 尚无首 token 时记 Inconclusive。"
        "首 token 的迟到事件保留到流量清空。逐窗冻结 ID 和四档结果均可复算。"
    )
    tail_ix = {
        (a["regime"], a["width"], a["grace"]): a for a in tails if a["delta"] == d
    }
    table(
        [
            "负载",
            "窗 s",
            "J₂ 关窗 / +15 / +30 / 最终",
            "关窗 pending / 到达",
            "剩余 pending +15 / +30",
            "关窗低估 Mean / Max (%)",
            "存疑 关窗 / +15 / +30（可比对）",
        ],
        (
            [
                r,
                ww,
                fmt(
                    [tail_ix[r, ww, k]["avg_j"] for k in ("close", "15", "30", "full")],
                    5,
                ),
                f"{a['pending']}/{a['arrivals']}",
                f"{tail_ix[r,ww,'15']['pending']} / {tail_ix[r,ww,'30']['pending']}",
                fmt([a["mean_bias"] * 100, a["max_bias"] * 100], 4),
                " / ".join(
                    str(tail_ix[r, ww, k]["inconclusive"])
                    for k in ("close", "15", "30")
                )
                + f"（{a['pairs']}）",
            ]
            for r in REGIMES
            for ww in WIDTHS
            for a in [tail_ix[r, ww, "close"]]
        ),
    )
    a = tail_ix["D",w,"close"]
    b = tail_ix["D",w,"15"]
    c = tail_ix["D",w,"30"]
    para(f"建议默认冻结 ID 后给 15 s，证据仍不足时延至 30 s。在 D 的 {w} s 档，关窗、+15 s、"
         f"+30 s 尚未出首 token 的请求数分别为 {a['pending']}、{b['pending']}、{c['pending']}。"
         "即使还有 pending，只要候选下界已输也可以提前结束。")
    para("## 复现与原始数据")
    para(
        "在仓库根目录运行 `bash experiments/aa_calibration/run_all.sh` 即可创建新的结果目录。"
        "复算已有数据可依次运行 `windows.py ROOT`、`decisions.py ROOT`、`report.py ROOT`。"
        "每个负载有独立的服务日志、launch/server_info、半秒遥测、PID、每次控制请求响应、逐 token SSE、scheduler 事件和逐窗 CSV/JSON。"
        "被动 hook 在 scheduler 线程记录结算事件并缓冲写盘。未单独标定它对绝对延迟的影响。"
        "三段合成稳态各只有一个 seed，门禁通过率衡量稳态可比性，漂移检出能力需要另行评估。"
        f" [结果目录]({root}) · [窗口 A]({root/'A/windows.csv'}) · [窗口 B]({root/'B/windows.csv'}) · [窗口 D]({root/'D/windows.csv'}) · [相邻对]({root/'pairs.csv'}) · [词典序明细]({root/'decisions.csv'})"
    )
    content = "\n".join(sections)
    # Escape absolute-value symbols embedded in table headings.
    for col in (
        "Δ lnλ",
        "Δ lnL",
        "Δ s(CV_IAT)",
        "Δ s(CV_in)",
        "Δ R_prefix",
        "Δ s(η_hot)",
    ):
        content = content.replace(f"|{col}|", f"abs({col})")
    (root / "REPORT.md").write_text(content)
    Path(__file__).with_name("REPORT.md").write_text(content)


def verdict_row(r, width, data):
    counts = Counter(
        x["decision"]
        for x in data
        if x["regime"] == r
        and x["width"] == width
        and x["unit"] == "token"
        and x["delta"] == 0.01
    )
    returns = counts["fewer_breaches"] + counts["smaller_breach"]
    unknown = counts["incomparable"] + counts["inconclusive"]
    wins = counts["gain"] + counts["repair"] + returns
    return [
        r,
        counts.total(),
        f"{counts['gain']} / {counts['repair']} / {returns}",
        counts.total() - wins - unknown,
        unknown,
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root.resolve())
