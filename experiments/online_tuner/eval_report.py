"""Generate the Suite 1 main comparison from integrity-checked full runs."""

import argparse
import fcntl
from collections import Counter
from pathlib import Path
from statistics import fmean

from .agent import History
from .eval_suite import PINS, ROOT, complete, rank_result, read
from .report import config_text

RUNS = (
    "static_default",
    "static_cfg-hrrn",
    "static_cfg-spf32",
    "static_cfg-d64",
    "per_stage_oracle",
    "policy_only",
    "heuristic",
    "bandit",
    "ours",
)
STAGES = ("A", "B", "C_pressure", "D_stable", "A2")


def rows(path):
    return list(History.read(path))


def table(lines, headers, data):
    lines += ["", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in data:
        lines.append(
            "| "
            + " | ".join(
                str(value).replace("|", "／").replace("\n", " ") for value in row
            )
            + " |"
        )
    lines.append("")


def num(x, precision=2):
    return "—" if x is None else f"{x:.{precision}f}"


def percentage(pair):
    a, b = pair
    return f"{100 * a / b:.2f}%" if b else "—"


def changes(events):
    return [
        (e.get("ack", e["t"]), e["config"])
        for e in events
        if e["event"] in {"initial", "switch", "restart"}
    ]


def changed_switches(events):
    n = 0
    last = None
    for e in events:
        if e["event"] in {"initial", "restart", "switch"}:
            n += e["event"] == "switch" and last != e["config"]
            last = e["config"]
    return n


def api_cost(calls):
    if not calls:
        return [0, "—", "0 / 0", "—"]
    covered = [
        a
        for a in calls
        if a.get("prompt_tokens") is not None and a.get("completion_tokens") is not None
    ]
    tokens = (
        "—"
        if not covered
        else f"{sum(a['prompt_tokens'] for a in covered):,} / {sum(a['completion_tokens'] for a in covered):,}"
    )
    return [
        len(calls),
        num(fmean(a["latency_ms"] for a in calls), 0),
        tokens,
        f"{len(covered)}/{len(calls)}",
    ]


def recurrence(lines, run):
    """Join a retrieved record back to its originating trial by its persisted timestamp."""
    events, agent, history = run["events"], run["agent"], run["history"]
    trial_events = [e for e in events if e["event"] == "trial_result"]
    if len(trial_events) != len(history):
        raise ValueError("trial event/history cardinality mismatch")
    origin = {row["timestamp"]: event["t"] for row, event in zip(history, trial_events)}
    lines += [
        "## 首次负载与昼夜复现",
        "",
        "以阶段开始到首次已验收且三项护栏均合规的 trial_result 为收敛时间。另列出该阶段全部已启动尝试数和阶段末配置。跨界试运行按发起时间归属，验收需在同一段完成。",
    ]
    summary = []
    for name, a in (("A", 0), ("A2", 2880)):
        b = a + 720
        starts = [
            e
            for e in events
            if e["event"] == "switch" and e.get("reason") == "New1" and a <= e["t"] < b
        ]
        accepted = next(
            (
                e
                for e, h in zip(trial_events, history)
                if starts
                and starts[0]["t"] <= e["t"] < b
                and h["accepted"]
                and h["after_assessed"]
                and not h["after_breaches"]
            ),
            None,
        )
        first = next(
            (
                p
                for p in agent
                if "input" in p
                and p.get("output")
                and not p.get("error")
                and a <= p["t"] < b
            ),
            None,
        )
        recalled = first["input"]["history"] if first else []
        earlier_a = [r for r in recalled if 0 <= origin.get(r["timestamp"], -1) < 720]
        first_cfg = first["output"]["candidate_config"] if first else None
        matches = any(r["accepted"] and r["tried_cfg"] == first_cfg for r in earlier_a)
        accepted_time = accepted["t"] if accepted else None
        if name == "A2":
            if first:
                recurrence_note = (
                    f"A2 首提案检索到 {len(earlier_a)} 条来自 A 的记录，"
                    f"与 A 中已采纳配置完全相同的首提案为{'是' if matches else '否'}。"
                )
            else:
                carry = [
                    e
                    for e in events
                    if a <= e["t"] < b and e["event"] == "trial_result"
                ]
                recurrence_note = (
                    "A2 没有新的 GPT 提案，无法从本次回放估计历史召回的收敛收益。"
                    f"在 A2 结束裁决的跨界尝试共有 {len(carry)} 次。"
                )
        summary.append(
            [
                name,
                len(starts),
                sum(e["t"] <= accepted_time for e in starts) if accepted else "—",
                num(accepted_time - a, 1) if accepted else "未观测",
                len(recalled) if first else "—",
                len(earlier_a) if first else "—",
                ("是" if matches else "否") if name == "A2" and first else "—",
                config_text(first_cfg) if first_cfg else "—",
            ]
        )
    table(
        lines,
        [
            "阶段",
            "尝试",
            "至首次合规尝试",
            "至首次合规 s",
            "首提案检索数",
            "其中源自 A",
            "首提案复用 A 中已采纳配置",
            "首提案配置",
        ],
        summary,
    )
    lines.append(recurrence_note)
    lines.append(
        "是否检索和复用按日志中同一条历史记录与六个旋钮逐项核对。历史的独立因果收益需结合 no-history 消融。"
    )


def mechanisms(lines, run):
    events = run["events"]
    recurrence(lines, run)
    lines += [
        "",
        "## 瞬态尖峰",
        "",
        "A2 的 3× 到达尖峰位于 3300–3320 s。按 20 秒区间列出接收时间和实际控制事件。",
    ]
    periods = []
    for w in run["result"]["spike_windows"]:
        a, b = w["start"], w["end"]
        relevant = [e for e in events if a <= e["t"] < b]
        periods.append(
            [
                f"{a}–{b}",
                w["arrivals"],
                num(w["itl_p99"]),
                num(w["j2"], 3),
                sum(e["event"] == "episode" for e in relevant),
                sum(e["event"] == "switch" for e in relevant),
                sum("rollback" in e.get("reason", "") for e in relevant),
            ]
        )
    table(
        lines,
        ["区间 s", "到达数", "P99 ITL ms", "J₂", "触发", "切换调用", "回退"],
        periods,
    )
    windows = rows(run["path"] / "windows.jsonl")
    windows = [
        w
        for w in windows
        if w["label"] in ("guard", "entry", "before")
        and any(a < 3320 and 3300 < b for a, b in w["parts"])
    ]
    annotated = []
    for w in windows:
        a, b = w["parts"][0]
        next_event = next(
            (e for e in events if e["event"] == "episode" and b <= e["t"] <= b + 2),
            None,
        )
        annotated.append(
            [
                w["label"],
                f"{a:.1f}–{b:.1f}",
                w["arrivals"],
                num(w["j2"], 3),
                next_event["reason"] if next_event else "无",
            ]
        )
    table(
        lines, ["含尖峰的控制窗", "区间 s", "到达数", "J₂", "同窗触发原因"], annotated
    )
    after = [
        f"{e['t']:.1f} s {e['event']} {e.get('reason', '')}"
        for e in events
        if 3320 <= e["t"] <= 3600
        and e["event"] in ("episode", "switch", "tier1", "tier0", "restart")
    ]
    lines.extend(
        [
            "3320 s 至阶段结束的触发、切换和回退记录为 "
            + ("，".join(after) if after else "0 条")
            + "。",
            "事件的时序可识别与尖峰重叠的决策窗。一次有尖峰的回放只能检验观测到的控制行为。",
        ]
    )
    event_timeline(lines, run)


def event_timeline(lines, run):
    events, agent = run["events"], run["agent"]
    lines += ["", "## Ours 事件时间线", ""]
    timeline = []
    for e in events:
        detail = [
            str(e[k])
            for k in ("reason", "decision", "attribution", "attempt")
            if k in e
        ]
        if "config" in e:
            detail.append(config_text(e["config"]))
        if e["event"] == "tier0":
            detail += [str(e.get("error")), config_text(e["blacklisted"])]
        if e.get("after_breaches"):
            detail.extend(e["after_breaches"])
        timeline.append([e["t"], e["event"], " · ".join(detail)])
    for a in agent:
        if a.get("event") == "http":
            detail = f"HTTP {a.get('status')} · {a['latency_ms']:.0f} ms · {a.get('prompt_tokens')}/{a.get('completion_tokens')} tokens"
            timeline.append([a["t"], "GPT", detail])
        elif "input" in a:
            output = a.get("output") or {}
            detail = a.get("error", "") or config_text(output["candidate_config"])
            timeline.append([a["t"], "proposal", detail.split(" for url:")[0]])
    table(
        lines,
        ["时间 s", "事件", "配置／裁决"],
        [[num(t, 1), tag, d] for t, tag, d in sorted(timeline, key=lambda r: r[0])],
    )
    lines.append(
        "[完整事件](ours/events.jsonl) · [控制窗](ours/windows.jsonl) · [Agent 输入输出与调用开销](ours/agent.jsonl)"
    )


def render(root):
    # Both independent GPU lanes can finish or refresh the table simultaneously.
    with (root / ".report.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build(root)


def build(root):
    runs = {}
    missing = []
    for name in RUNS:
        path = root / name
        if not (path / "complete.json").exists():
            missing.append(name)
            continue
        spec = read(path / "run.json")
        if (
            not complete(path, spec)
            or spec["suite"] != "suite1_diurnal"
            or spec["trace_sha256"] != PINS["suite1_diurnal"][0]
        ):
            raise ValueError(f"unverified data: {path}")
        runs[name] = dict(
            path=path,
            result=read(path / "result.json"),
            events=rows(path / "events.jsonl"),
            agent=rows(path / "agent.jsonl"),
            history=rows(path / "history.jsonl"),
        )
    lines = [
        "# Suite 1 · 单 GPU 连续昼夜负载主实验",
        "",
        f"完成并校验 {len(runs)} / {len(RUNS)} 组。Qwen3-0.6B，RTX 3090 Ti，65,536-token KV 池，ITL SLO 120 ms。"
        f"每组用 900 个 HTTP workers 连续回放同一份 3,600 秒、13,220 条请求的轨迹，SHA-256 为 `{PINS['suite1_diurnal'][0]}`。",
    ]
    if missing:
        lines += ["", "待完成组为 " + ", ".join(missing) + "。"]
    lines += [
        "",
        "## 全局主表",
        "",
        "按请求到达归属追到首 token，J₂ 为 TTFT / (1 + 原始输入长度 / 20000) 的均方根。ITL 以相邻 token 的后一个到达时刻归属。"
        "30 个固定、互不重叠的 120 秒窗均在窗末截断；三项护栏的单侧 99% Wilson 下界均在限内即记合规。"
        "token/TTFT 两列为原始超限比例。热切换只计发生配置变化的成功调用，试验切入和回退均计入。",
    ]
    main = []
    integrity = []
    for name, run in runs.items():
        r, e = run["result"], run["result"]["overall"]
        events, agent = run["events"], run["agent"]
        counts = Counter(v["event"] for v in events)
        calls = [a for a in agent if a.get("event") == "http"]
        ok = sum(not w["breaches"] for w in r["guards"])
        main.append(
            [
                name,
                num(e["itl_p99"]),
                num(e["j2"], 3),
                percentage(e["counts"]["token"]),
                percentage(e["counts"]["ttft"]),
                num(e["retract"], 0),
                f"{ok}/30 ({ok / 30:.1%})",
                changed_switches(events),
                counts["episode"],
                counts["restart"],
                *api_cost(calls),
            ]
        )
        integrity.append(
            [
                name,
                r["gpu"],
                r["n"],
                r["failed"],
                r["client"]["peak_outstanding"],
                r["client"]["arrivals_above_worker_limit"],
                num(r["drain"], 1),
                counts["tier0"],
                sum(bool(c.get("error")) for c in calls),
            ]
        )
    failures = []
    for failure in sorted(root.rglob("failure.json")):
        directory = failure.parent
        spec = read(directory / "run.json")
        if spec.get("method") not in RUNS or spec.get("suite") != "suite1_diurnal":
            continue
        method = spec["method"]
        if spec.get("static_name"):
            method += "-" + spec["static_name"]
        label = f"{method}（失败运行）"
        obs = read(failure)
        events = rows(directory / "events.jsonl")
        calls = [r for r in rows(directory / "agent.jsonl") if r.get("event") == "http"]
        counts = Counter(e["event"] for e in events)
        main.append(
            [
                label,
                *(["—"] * 6),
                changed_switches(events),
                counts["episode"],
                counts["restart"],
                *api_cost(calls),
            ]
        )
        integrity.append(
            [
                label,
                spec["gpu"],
                obs["completed"],
                obs["failed"],
                "—",
                "—",
                "—",
                counts["tier0"],
                sum(bool(c.get("error")) for c in calls),
            ]
        )
        errors = rows(directory / "errors.jsonl")
        detail = [
            f"{e['t']:.1f} s {e['error']}，故障配置 {config_text(e['blacklisted'])}"
            for e in events
            if e["event"] == "tier0"
        ]
        detail.extend(
            f"{e['t']:.1f} s 重启后恢复为 {config_text(e['config'])}"
            for e in events
            if e["event"] == "restart"
        )
        if errors:
            detail.append(
                f"{len(set(e['rid'] for e in errors))} 个不同 RID 在客户端记录失败"
            )
        failures.append(
            f"- [{method} 故障记录]({failure.relative_to(root)})，"
            + "。".join(detail or [obs["error"]])
            + "。"
        )
    table(
        lines,
        [
            "方法",
            "P99 ITL ms",
            "J₂",
            "token 超限",
            "TTFT 超预算",
            "抢占",
            "120 s 合规窗",
            "热切换",
            "回合",
            "重启",
            "GPT 调用",
            "平均 API ms",
            "输入 / 输出 tokens",
            "usage 覆盖",
        ],
        main,
    )
    static = [n for n in RUNS if n.startswith("static")]
    if all(n in runs for n in static):
        best = min(static, key=lambda n: rank_result(runs[n]["result"]))
        lines.append(
            f"Static Best 为 **{best}**。在默认与三组预定静态候选中，依次最小化违约窗数、全局是否违约、全局违约严重度 U 和 J₂。"
        )
    lines += ["", "## 请求完整性与运行异常"]
    table(
        lines,
        [
            "方法",
            "GPU",
            "成功",
            "失败",
            "峰值在途",
            "到达时客户端排队",
            "清空 s",
            "Tier-0",
            "API 错误",
        ],
        integrity,
    )
    if failures:
        lines += [
            "",
            *failures,
            "",
            "缺失完整请求观测的回放保留运行和故障计数，全轨迹分位数、J₂ 与合规窗率留空。",
        ]
    lines += [
        "",
        "## 五段实测",
        "",
        "各段覆盖连续服务的全部控制开销和跨段积压。配置顺序为 policy / chunk / prefill / running / mixed / eviction。阶段末配置取该段结束前最后一次成功生效的值，处于试运行时同样据实记录。",
    ]
    for tag in STAGES:
        lines += ["", f"### {tag}"]
        data = []
        for name, run in runs.items():
            w = run["result"]["stages"][tag]
            cfg = next(c for t, c in reversed(changes(run["events"])) if t < w["end"])
            hit = w["cache_hit_rate"]
            data.append(
                [
                    name,
                    num(w["itl_p99"]),
                    num(w["j2"], 3),
                    "—" if hit is None else f"{hit:.2%}",
                    num(w["retract"], 0),
                    config_text(cfg),
                ]
            )
        table(
            lines,
            ["方法", "P99 ITL ms", "J₂", "实际命中率", "抢占", "阶段末配置"],
            data,
        )
    choice = root / "oracle-b-calibration/choice.json"
    if choice.exists():
        c = read(choice)
        lines += [
            "",
            "## 分段 Oracle 选型",
            "",
            f"在 GPU {c['gpu']} 用相同 B 段独立冷启动回放对照，各 720 s。以静态选优的同一口径选中 {c['selected']}。"
            f"独立切片 SHA-256 为 `{c['trace_sha256']}`。主轨迹保留跨段缓存和积压。",
        ]
        data = []
        for n in ("hrrn", "spf16"):
            r = read(choice.parent / n / "result.json")
            data.append(
                [
                    n,
                    r["n"],
                    sum(not w["breaches"] for w in r["guards"]),
                    num(r["overall"]["itl_p99"]),
                    num(r["overall"]["j2"], 3),
                ]
            )
        table(lines, ["B 候选", "完成", "6 窗中合规数", "P99 ITL ms", "J₂"], data)
        lines.append(
            f"A/A2 使用 hrrn，B 使用 {c['selected']}，C_pressure 使用 default，D_stable 使用 d64。Oracle 代表已知边界的参考配置序列。"
        )
    if "ours" in runs:
        mechanisms(lines, runs["ours"])
    if "ours" in runs and "policy_only" in runs:
        ours, policy = (runs[n]["result"] for n in ("ours", "policy_only"))
        x, y = ours["overall"], policy["overall"]
        lines += [
            "",
            "## 主实验结论",
            "",
            f"同卡、同模型的耦合调优相对 policy_only，P99 ITL 从 {y['itl_p99']:.2f} 到 {x['itl_p99']:.2f} ms"
            f"（{x['itl_p99'] / y['itl_p99'] - 1:+.1%}），J₂ 从 {y['j2']:.3f} 到 {x['j2']:.3f}"
            f"（{x['j2'] / y['j2'] - 1:+.1%}），抢占从 {y['retract']:.0f} 到 {x['retract']:.0f}。",
        ]
        if all(n in runs for n in static):
            for name in [best, "per_stage_oracle"]:
                if name in runs:
                    r = runs[name]["result"]
                    w = sum(not win["breaches"] for win in r["guards"])
                    lines.append(
                        f"{name} 的合规窗为 {w}/30、J₂ 为 {r['overall']['j2']:.3f}、"
                        f"P99 ITL 为 {r['overall']['itl_p99']:.2f} ms。"
                    )
        stage, metrics = max(
            ours["stages"].items(),
            key=lambda item: item[1]["arrivals"] * item[1]["j2"] ** 2,
        )
        share = (
            metrics["arrivals"] * metrics["j2"] ** 2 / (x["arrivals"] * x["j2"] ** 2)
        )
        lines.append(
            f"{stage} 是 ours 全程 J₂ 的主要来源。该段 {metrics['arrivals']:,} 个到达请求"
            f"占全程归一化 TTFT 平方和的 {share:.1%}，段内 J₂ 为 {metrics['j2']:.3f}。"
        )
        lines.append("每组为一轮 60 分钟回放，方法所用 GPU 见完整性表。")
    path = root / "SUITE1_MAIN_REPORT.md"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    render(parser.parse_args().root)
