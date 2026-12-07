"""Render per-window evidence and the GPU smoke report from the run directory."""

import argparse
import csv
import json
from bisect import bisect_left
from math import sqrt
from pathlib import Path

from .observation import q


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def check_requests(root):
    planned = {}
    for row in records(root / "traces" / "stream.jsonl"):
        rid = row["rid"]
        if rid in planned:
            raise ValueError(f"duplicate trace RID {rid}")
        planned[rid] = row["output_length"]
    seen = set()
    for r in records(root / "responses.jsonl"):
        rid = r["rid"]
        stamps = [r["start"], *r["tokens"], r["end"]]
        if (
            rid in seen
            or r["out"] != planned.get(rid)
            or len(r["tokens"]) != r["out"]
            or any(a > b for a, b in zip(stamps, stamps[1:]))
        ):
            raise ValueError(f"invalid SSE completion for {rid}")
        seen.add(rid)
    lifecycle = {"+": set(), "-": set()}
    for line in (root / "lifecycle.tsv").read_text().splitlines():
        tag, _, rid = line.split(" ", 2)
        if tag in lifecycle:
            lifecycle[tag].add(rid)
    return seen == planned.keys() == lifecycle["+"] == lifecycle["-"]


def config_text(config):
    return " / ".join(
        str(config[k])
        for k in (
            "schedule_policy",
            "chunked_prefill_size",
            "max_prefill_tokens",
            "max_running_requests",
            "enable_mixed_chunk",
            "radix_eviction_policy",
        )
    )


def write_windows(root, events):
    rows = list(records(root / "windows.jsonl"))
    if not rows:
        return
    changes = [(0, events[0]["config"])]
    for event in events:
        if event["event"] in {"switch", "restart"}:
            changes.append((event.get("ack", event["t"]), event["config"]))
    with (root / "windows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[k for k in rows[0] if k not in ("config", "controller_config")]
            + ["configs_in_window"],
        )
        writer.writeheader()
        for row in rows:
            active = []
            for a, b in row["parts"]:
                latest = next(c for t, c in reversed(changes) if t <= a)
                for c in [latest, *[c for t, c in changes if a < t < b]]:
                    if c not in active:
                        active.append(c)
            row.pop("config", None)
            row.pop("controller_config", None)
            row["configs_in_window"] = active
            writer.writerow(
                {
                    k: json.dumps(v) if isinstance(v, (list, dict)) else v
                    for k, v in row.items()
                }
            )


def stage_metrics(root):
    """Aggregate the entire arrival cohort for J2 and time-based intervals for ITL."""
    lengths = {
        r["rid"]: len(r["input_ids"]) for r in records(root / "traces/stream.jsonl")
    }
    summary = json.loads((root / "summary.json").read_text())
    scores = [[], []]
    gaps = [[], []]
    for r in records(root / "responses.jsonl"):
        tokens = r["tokens"]
        stage = int(r["start"] >= 720)
        scores[stage].append(
            ((tokens[0] - r["start"]) / (1 + lengths[r["rid"]] / 20000)) ** 2
        )
        for idx, (start, end) in enumerate(((0, 720), (720, 1440))):
            lo = max(1, bisect_left(tokens, start))
            hi = bisect_left(tokens, end)
            gaps[idx].extend(1000 * (tokens[i] - tokens[i - 1]) for i in range(lo, hi))
    telemetry = list(records(root / "telemetry.jsonl"))
    result = {}
    for i, regime in enumerate(("A", "B")):
        samples = [s for s in telemetry if s["t"] <= (i + 1) * 720]
        first = next((s for s in reversed(samples) if s["t"] <= i * 720), samples[0])
        last = samples[-1]
        hits = last["hit"] - first["hit"]
        total = hits + last["miss"] - first["miss"]
        sections = [s for s in summary["sections"] if s["regime"] == regime]
        result[regime] = dict(
            j2=sqrt(sum(scores[i]) / len(scores[i])),
            itl=q(gaps[i], 0.99),
            hit=hits / total if total else None,
            ret=last["retract"] - first["retract"],
            final=sections[-1]["config"],
        )
    return result


def render(root, compare_with=None):
    summary = json.loads((root / "summary.json").read_text())
    events = list(records(root / "events.jsonl"))
    telemetry = list(records(root / "telemetry.jsonl"))
    trials = list(records(root / "history.jsonl"))
    write_windows(root, events)
    complete = check_requests(root)
    lines = [
        "# 在线调优 A → B 单卡冒烟实验",
        "",
        f"RTX 3090 Ti，Qwen3-0.6B，KV 池 65,536 tokens。Agent 模式为 `{summary['mode']}`，"
        f"ITL SLO 为 {summary.get('slo_ms',120)} ms。A、B 分别连续发流 720 秒，中途保留 KV 缓存与队列。",
        "",
        f"成功 {summary['successful']}/{summary['planned']} 条，失败 {summary['failed']} 条，服务重启 {summary['restarts']} 次。"
        f"逐条校验 RID、输出长度、SSE 时间顺序与 scheduler 入队及结束事件，结果为{'通过' if complete else '失败'}。",
        "",
        f"Trace SHA-256 为 `{summary['trace_sha256']}`。",
        "",
        "## 真实控制事件",
        "",
        "| 相对时间 s | 事件 | 依据或动作 |",
        "|---:|---|---|",
    ]
    agent_log = root / "agent.jsonl"
    timeline = list(events)
    if agent_log.exists():
        timeline.extend(
            dict(t=a["t"], event="proposal_error", reason=a["error"].split(" for url:")[0])
            for a in records(agent_log) if a.get("error")
        )
    for e in sorted(timeline, key=lambda event: event["t"]):
        tag = e["event"]
        if tag == "switch":
            detail = f"{e['reason']}，{config_text(e['config'])}，HTTP 往返 {(e['ack']-e['sent'])*1000:.1f} ms"
        elif tag == "trial_result":
            detail = f"尝试 {e['attempt']}，{e['decision']}"
        elif tag in ("initial", "commit", "restart", "banked_improvement"):
            detail = config_text(e["config"])
            if tag == "banked_improvement":
                detail += f"，剩余违约 {', '.join(e['after_breaches'])}"
        else:
            detail = e.get("decision", e.get("reason", tag))
        lines.append(f"| {e['t']:.1f} | {tag} | {detail} |")
    lines += [
        "",
        "## 阶段内配置与表现",
        "",
        "按热切换确认时间分段。ITL 按 token 出现时间归属，J₂ 按到达请求归属并追到完成，命中率按引擎 prefill token 计数器的增量计算。",
        "",
        "| 负载 | 区间 s | 策略 / chunk / prefill / running / mixed / eviction | 到达数 | P99 ITL ms | J₂ | 实际命中率 | 抢占事件 | 淘汰调用 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["sections"]:
        hit = row["cache_hit_rate"]
        itl = f"{row['itl_p99']:.2f}" if row["itl_p99"] is not None else "—"
        hit_text = f"{hit:.1%}" if hit is not None else "—"
        lines.append(
            f"| {row['regime']} | {row['begin']:.1f}–{row['end']:.1f} | {config_text(row['config'])} | {row['arrivals']} | {itl} | {row['j2']:.3f} | {hit_text} | {row['retract']} | {row['eviction_count']} |"
        )
    lines += [
        "",
        "## 候选验收",
        "",
        "每块包含 15 秒 burn-in 和 105 秒计分。下表为实际验收时的 New 相对 Old 变化。命中率以百分点计。",
        "",
        "| 触发 | 候选策略 | 裁决 | 剩余显著违约 | Δ P99 ITL ms | Δ J₂ | Δ 命中率 pp | Δ 抢占 | 方向预测全部命中 |",
        "|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for t in trials:
        d = t["observed_effects"]

        def delta(metric, factor=1):
            return f"{d[metric]*factor:+.3f}" if metric in d else "—"

        trigger = t.get("trigger_reason", t.get("reason"))
        predictions = t.get("prediction_all_matched", t.get("hypothesis_verified"))
        breaches = ", ".join(t.get("after_breaches", [])) or (
            "无" if t.get("after_assessed") else "—"
        )
        lines.append(
            f"| {trigger} | {t['tried_cfg']['schedule_policy']} | {t['verdict']} | {breaches} | {delta('itl_p99')} | {delta('j2')} | {delta('cache_hit_rate',100)} | {delta('retract')} | {predictions} |"
        )
    windows = list(records(root / "windows.jsonl"))
    previous = 0.0
    for e in events:
        if e["event"] != "trial_result":
            continue
        tails = [
            w
            for w in windows
            if previous < w["t"] <= e["t"] and w["label"] in {"old_tail", "new_tail"}
        ]
        previous = e["t"]
        if e["decision"] in {"gain", "repair", "severity_gain"} and len(tails) >= 2:
            old, new = tails[-2:]
            if old["j2"] > 0:
                lines.extend(
                    [
                        "",
                        f"第 {e['t']/60:.2f} 分钟验收。J₂ 从 {old['j2']:.4f} 变为 {new['j2']:.4f}（{new['j2']/old['j2']-1:+.1%}）。"
                        f"候选关窗冻结 {len(new['frozen'])} 条尚无首 token 的请求，裁决时剩余 {len(new['pending'])} 条。",
                    ]
                )
    evictions = tokens = 0
    for a, b in zip(telemetry, telemetry[1:]):
        if a["generation"] == b["generation"]:
            evictions += b["evictions"] - a["evictions"]
            tokens += b["evicted"] - a["evicted"]
    lines += [
        "",
        "成功释放 full KV 的淘汰调用累计 "
        f"{int(evictions):,} 次，淘汰 {int(tokens):,} tokens。Prometheus 来源为 "
        "`sglang:eviction_duration_seconds_count` 和 `sglang:evicted_tokens_total`。",
        "",
        "[窗口 W/E](windows.csv) · [事件](events.jsonl) · [试错历史](history.jsonl) · [Agent 输入输出](agent.jsonl) · [SSE 记录](responses.jsonl) · [引擎日志](server-1.log)",
    ]
    if compare_with is not None:
        reference = json.loads((compare_with / "summary.json").read_text())
        if reference["trace_sha256"] != summary["trace_sha256"]:
            raise ValueError("comparison traces differ")
        old, new = stage_metrics(compare_with), stage_metrics(root)
        lines += [
            "",
            f"## 整段表现与 {compare_with.name} 的对比",
            "",
            "每格为首轮 → 本轮。J₂ 覆盖该阶段全部到达请求并追到首 token，ITL 取阶段内实际 token 间隔的 P99，命中率和抢占数来自引擎计数器增量。含试运行、回切以及等待 GPT 响应的时间。",
            "",
            "| 阶段 | P99 ITL ms | J₂ | 实际命中率 | 抢占事件 | 本轮阶段末配置 |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for tag in ("A", "B"):
            a, b = old[tag], new[tag]
            hit = " → ".join(
                f"{v:.1%}" if v is not None else "—" for v in (a["hit"], b["hit"])
            )
            lines.append(
                f"| {tag} | {a['itl']:.2f} → {b['itl']:.2f} | {a['j2']:.4f} → {b['j2']:.4f} | {hit} | {a['ret']:.0f} → {b['ret']:.0f} | {config_text(b['final'])} |"
            )
    if summary["mode"] == "mock":
        lines += [
            "",
            "本轮候选由确定性 mock 给出。在仓库根目录配置 API key 后可使用真实 GPT 重跑。",
            "",
            "```bash",
            "python3 -m experiments.online_tuner.smoke --agent-mode gpt --gpu 0",
            "```",
        ]
    (root / "SMOKE_REPORT.md").write_text("\n".join(lines) + "\n")
    if not complete:
        raise ValueError("request identity/lifecycle integrity failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--compare-with", type=Path)
    args = parser.parse_args()
    render(args.root, args.compare_with)
