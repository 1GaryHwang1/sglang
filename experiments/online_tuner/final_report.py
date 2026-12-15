"""Report verified online comparisons and reused static controls on the frozen suites."""

import argparse
from array import array
from bisect import bisect_left, bisect_right
from collections import Counter
from math import isclose, sqrt
from statistics import fmean

from .observation import q

from .benchmark_static import CONFIGS, trace_rows
from .eval_report import (
    RUNS,
    STAGES,
    api_cost,
    changed_switches,
    changes,
    event_timeline,
    mechanisms,
    num,
    percentage,
    rows,
    table,
)
from .eval_suite import (
    ABLATIONS,
    DATA,
    complete,
    frozen,
    rank_result,
    read,
    runtime_digest,
)
from .report import config_text


ROOTS = {"suite1_diurnal": "suite1-v2", "suite2_bailian": "suite2-main-v1"}
REPORTS = {
    "suite1_diurnal": "SUITE1_V2_REPORT.md",
    "suite2_bailian": "SUITE2_MAIN_REPORT.md",
}
PERIODS = ((0, 1200), (1200, 2700), (2700, 3600))
VARIANTS = tuple(f"ours-{flag}" for flag in ABLATIONS)


def verify_static(path, name, result, manifest):
    if not (
        result["trace_sha256"] == manifest["sha256"]
        and result["n"] == manifest["requests"]
        and result["failed"] == 0
        and result["seconds"] == 3600
        and result["max_workers"] == 900
        and result["config"] == CONFIGS[name]
        and len(result["guards"]) == 30
    ):
        raise ValueError(f"static replay mismatch: {path}")
    info = read(path / "server-1.json")
    settings = dict(
        random_seed=42,
        max_total_tokens=65536,
        disable_cuda_graph=False,
        disable_overlap_schedule=False,
        enable_metrics=True,
        load_snapshot_publish_interval=1,
        model_path="/models/Qwen3-0.6B",
    )
    ack = read(path / "static_config.json")
    knobs = CONFIGS[name].copy()
    policy = knobs.pop("schedule_policy")
    knobs["new_schedule_policy"] = (
        "shortest-prefill-first" if policy == "spf" else policy
    )
    if (
        any(info[k] != v for k, v in settings.items())
        or not ack["success"]
        or ack["new_config"] != knobs
    ):
        raise ValueError(f"static engine/config mismatch: {path}")
    if not (path / "telemetry.jsonl").stat().st_size:
        raise ValueError(f"missing telemetry: {path}")
    return [dict(t=0, event="initial", config=CONFIGS[name])]


def production_periods(path, result, expected):
    """Compute period quantiles from token timestamps and validate them against the full replay."""
    seen = set()
    gaps = [array("d") for _ in PERIODS]
    normalized = [[] for _ in PERIODS]
    bounds = [a for a, _ in PERIODS] + [3600]
    for row in trace_rows(path / "responses.jsonl"):
        rid, ts, start = row["rid"], row["tokens"], row["start"]
        length, output = expected[rid]
        if rid in seen or len(ts) != output or output != row["out"]:
            raise ValueError(f"invalid response {path}/{rid}")
        seen.add(rid)
        idx = bisect_right(bounds, start) - 1
        normalized[idx].append((ts[0] - start) / (1 + length / 20000))
        for i, (a, b) in enumerate(PERIODS):
            lo, hi = max(1, bisect_left(ts, a)), bisect_left(ts, b)
            if lo < hi:
                gaps[i].extend((ts[j] - ts[j - 1]) * 1000 for j in range(lo, hi))
    if seen != expected.keys():
        raise ValueError(f"missing RIDs: {path}")
    admitted, finished = set(), set()
    with (path / "lifecycle.tsv").open() as stream:
        for line in stream:
            kind, _, rid = line.split()
            if kind == "+":
                admitted.add(rid)
            if kind == "-":
                finished.add(rid)
    if admitted != seen or finished != seen:
        raise ValueError(f"incomplete lifecycle: {path}")
    output = []
    all_gaps = array("d")
    for i, (a, b) in enumerate(PERIODS):
        itl = gaps[i]
        all_gaps.extend(itl)
        vals = normalized[i]
        segments = [s for s in result["segments"] if a <= s["start"] < b]
        ttft = [sum(t > 2 for t in vals), len(vals)]
        token = [sum(g > 120 for g in itl), len(itl)]
        for guard, counts in (("ttft", ttft), ("token", token)):
            if counts != [sum(s["counts"][guard][j] for s in segments) for j in (0, 1)]:
                raise ValueError(f"period {guard} counts mismatch: {path} {a}")
        output.append(
            dict(
                start=a,
                end=b,
                arrivals=len(vals),
                itl_p99=q(itl, 0.99),
                j2=sqrt(fmean(t * t for t in vals)),
                token=token,
                ttft=ttft,
                retract=sum(w["retract"] for w in segments),
            )
        )
    if not isclose(q(all_gaps, 0.99), result["overall"]["itl_p99"]) or not isclose(
        sqrt(sum(w["arrivals"] * w["j2"] ** 2 for w in output) / len(seen)),
        result["overall"]["j2"],
    ):
        raise ValueError(f"raw global score mismatch: {path}")
    return output


def load_runs(suite, root):
    trace, manifest = frozen(suite)
    suite1 = suite == "suite1_diurnal"
    expected = (
        {}
        if suite1
        else {
            r["rid"]: (len(r["input_ids"]), r["output_length"])
            for r in trace_rows(trace)
        }
    )
    runs, pending = {}, []
    for name in (*RUNS, *(VARIANTS if suite1 else ())):
        control = name.startswith("static") or name == "per_stage_oracle"
        if not suite1 and name == "per_stage_oracle":
            continue
        if control and suite1:
            path = DATA / "suite1-main-v1" / name
        elif control:
            key = "default" if name == "static_default" else name.split("-")[1]
            path = DATA / "benchmarks-v1/runs" / ("mid6A-" + key)
        else:
            path = root / name
        if not control and not (path / "complete.json").exists():
            pending.append(name)
            continue
        result = read(path / "result.json")
        if control and not suite1:
            events = verify_static(path, key, result, manifest)
        else:
            spec = read(path / "run.json")
            if not (
                complete(path, spec)
                and spec["trace_sha256"] == manifest["sha256"]
                and result["n"] == manifest["requests"]
                and result["failed"] == 0
            ):
                raise ValueError(f"unverified: {path}")
            if not control:
                method, _, flag = name.partition("-")
                if (
                    spec["runtime_sha256"] != runtime_digest()
                    or spec["method"] != method
                    or any(spec[k] != (k == flag) for k in ABLATIONS)
                ):
                    raise ValueError(f"controller version/options mismatch: {path}")
            events = rows(path / "events.jsonl")
        run = dict(
            path=path,
            result=result,
            events=events,
            agent=rows(path / "agent.jsonl"),
            history=rows(path / "history.jsonl"),
        )
        if not suite1:
            run["periods"] = production_periods(path, result, expected)
        runs[name] = run
    return runs, pending, manifest


def ok_windows(result):
    return sum(not w["breaches"] for w in result["guards"])


def main_table(lines, runs):
    summary, integrity = [], []
    for name, run in runs.items():
        r = run["result"]
        e = r["overall"]
        calls = [a for a in run["agent"] if a.get("event") == "http"]
        events = Counter(v["event"] for v in run["events"])
        summary.append(
            [
                name,
                num(e["itl_p99"]),
                num(e["j2"], 3),
                percentage(e["counts"]["token"]),
                percentage(e["counts"]["ttft"]),
                e["retract"],
                f"{ok_windows(r)}/30",
                changed_switches(run["events"]),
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
                events["tier0"],
                sum(bool(c.get("error")) for c in calls),
            ]
        )
    table(
        lines,
        [
            "方法",
            "P99 ITL ms",
            "J₂",
            "token 超限率",
            "TTFT 超限率",
            "抢占",
            "合规窗",
            "热切换",
            "GPT 调用",
            "平均 API ms",
            "输入 / 输出 tokens",
            "usage 覆盖",
        ],
        summary,
    )
    lines += ["", "### 请求与调用完整性", ""]
    table(
        lines,
        [
            "方法",
            "GPU",
            "已完成",
            "失败",
            "在途峰值",
            "到达时客户端排队",
            "清空 s",
            "Tier-0",
            "HTTP 错误",
        ],
        integrity,
    )


def trial_intervals(events):
    intervals = []
    for i, e in enumerate(events):
        if e.get("reason") == "New1" and e["event"] == "switch":
            start = e["ack"]
            stop = next(
                (
                    next_e["t"]
                    for next_e in events[i + 1 :]
                    if next_e["event"] in ("switch", "tier0", "trial_result")
                ),
                start + 120,
            )
            intervals.append((start, min(start + 120, stop, 3600)))
    return intervals


def trial_cost(run):
    spans = trial_intervals(run["events"])
    itl, ttft = array("d"), []
    for r in trace_rows(run["path"] / "responses.jsonl"):
        ts = r["tokens"]
        for a, b in spans:
            if a <= r["start"] < b:
                ttft.append(ts[0] - r["start"])
            if ts[0] >= b or ts[-1] < a:
                continue
            lo, hi = max(1, bisect_left(ts, a)), bisect_left(ts, b)
            if lo < hi:
                itl.extend((ts[j] - ts[j - 1]) * 1000 for j in range(lo, hi))
    wait = [
        r["waiting"]
        for r in trace_rows(run["path"] / "telemetry.jsonl")
        if any(a <= r["t"] < b for a, b in spans)
    ]
    return [
        len(spans),
        num(sum(b - a for a, b in spans), 1),
        num(q(itl, 0.99)),
        num(q(ttft, 0.99)),
        num(max(ttft, default=None)),
        max(wait, default="—"),
    ]


def recurrence_steps(run, a, b):
    events, history = run["events"], run["history"]
    trials = [e for e in events if e["event"] == "trial_result"]
    origin = {h["timestamp"]: e["t"] for e, h in zip(trials, history, strict=True)}
    starts = [
        e["ack"] for e in events if e.get("reason") == "New1" and a <= e["ack"] < b
    ]
    accepted = next(
        (
            e["t"]
            for e, h in zip(trials, history)
            if starts
            and starts[0] <= e["t"] < b
            and h["accepted"]
            and h["after_assessed"]
            and not h["after_breaches"]
        ),
        None,
    )
    first = next(
        (
            p
            for p in run["agent"]
            if p.get("output") and not p.get("error") and a <= p["t"] < b
        ),
        None,
    )
    recalled = (
        [h for h in first["input"]["history"] if origin[h["timestamp"]] < 720]
        if first
        else []
    )
    return [
        len(starts),
        sum(t <= accepted for t in starts) if accepted is not None else "—",
        num(accepted - a if accepted is not None else None, 1),
        len(recalled) if first else "—",
    ]


def ablations(lines, runs):
    lines += ["", "## 四项消融", ""]
    subset = {name: runs[name] for name in ("ours", *VARIANTS) if name in runs}
    main_table(lines, subset)
    trials = []
    cross = []
    for name, run in subset.items():
        events = run["events"]
        decisions = [e for e in events if e["event"] == "trial_result"]
        trials.append(
            [
                name,
                sum(e["event"] == "episode" for e in events),
                len(decisions),
                sum(h["accepted"] is True for h in run["history"]),
                sum(
                    h["accepted"] is True
                    and h["after_assessed"]
                    and not h["after_breaches"]
                    for h in run["history"]
                ),
                sum(e["event"] == "tier1" for e in events),
                sum(e["event"] == "inconclusive_drift" for e in events),
            ]
        )
        if name == "ours-no_drift_gate":
            for e, h in zip(decisions, run["history"], strict=True):
                if (
                    e["decision"] not in ("tier0", "watchdog_reject", "inconclusive")
                    and (e["verify_norm"] or 0) >= 1
                ):
                    cross.append(
                        [
                            num(e["t"], 1),
                            e["decision"],
                            h["accepted"],
                            num(e["verify_norm"], 2),
                            config_text(h["tried_cfg"]),
                        ]
                    )
    table(
        lines,
        [
            "方法",
            "诊断回合",
            "已裁决尝试",
            "采纳",
            "采纳且全合规",
            "Tier-1",
            "漂移交接",
        ],
        trials,
    )
    lines += ["### 首次负载和昼夜复现", ""]
    table(
        lines,
        [
            "方法",
            "阶段",
            "尝试数",
            "至首次合规采纳的步数",
            "至首次合规 s",
            "首提案召回 A 记录数",
        ],
        [
            [name, tag, *recurrence_steps(run, a, b)]
            for name, run in subset.items()
            if name in ("ours", "ours-no_history", "ours-no_whitebox")
            for tag, a, b in (("A", 0, 720), ("A2", 2880, 3600))
        ],
    )
    lines += [
        "### 看门狗干预期间的尾延迟与排队",
        "",
        "按候选生效到回退或试运行满 120 秒计入。ITL 归属后一个 token，TTFT 按这些区间到达的请求追到首 token，队列取逐秒采样峰值。",
    ]
    table(
        lines,
        [
            "方法",
            "尝试",
            "累计暴露 s",
            "P99 ITL ms",
            "P99 TTFT s",
            "最大 TTFT s",
            "等待峰值",
        ],
        [
            [name, *trial_cost(run)]
            for name, run in subset.items()
            if name in ("ours", "ours-no_watchdog")
        ],
    )
    if "ours-no_drift_gate" in subset:
        lines += [
            "### 关闭漂移门禁后的跨负载归因",
            "",
            f"有 {len(cross)} 次 Deb 裁决跨越验证阈值。这些胜负同时包含负载变化，单次回放无法识别其中有多少是真实反向因果。",
        ]
        if cross:
            table(lines, ["裁决 s", "Deb", "采纳", "漂移范数", "候选"], cross)


def build(suite):
    root = DATA / ROOTS[suite]
    root.mkdir(exist_ok=True)
    runs, pending, manifest = load_runs(suite, root)
    main = {k: v for k, v in runs.items() if k not in VARIANTS}
    lines = [
        f"# {'Suite 1 · 连续昼夜回环' if suite == 'suite1_diurnal' else 'Suite 2 · Qwen-Bailian 生产轨迹'}",
        "",
        f"已校验 {len(runs)}/{len(runs) + len(pending)} 组。每组 {manifest['requests']:,} 条请求，持续 3,600 秒。轨迹 SHA-256 为 `{manifest['sha256']}`。",
        "",
        "Qwen3-0.6B，单张 RTX 3090 Ti，65,536-token KV，CUDA Graph 与 overlap 开启，900 workers。每次在线回放单独保存试错记录。",
        "",
        "## 全局对比",
        "",
        "J₂ 按原始输入长度归一化 TTFT。ITL 超限阈值 120 ms，TTFT 超限阈值为归一化值 2。30 个固定 120 秒窗在窗末截断，以三条护栏的单侧 99% Wilson 下界判断合规。",
    ]
    if pending:
        lines.append("待完成组为 " + "、".join(pending) + "。")
    main_table(lines, main)
    best = min(
        (n for n in main if n.startswith("static")),
        key=lambda n: rank_result(main[n]["result"]),
    )
    lines.append(
        f"全程 Static Best 为 {best}，依次按违约窗数、全局违约、严重度和 J₂ 选取。每种配置各回放一次。"
    )
    if "ours" in main:
        ours = main["ours"]["result"]
        comparisons = []
        for name in ("static_default", best, "policy_only", "per_stage_oracle"):
            if name in main and name not in [r[0] for r in comparisons]:
                rival = main[name]["result"]
                comparisons.append(
                    [
                        name,
                        f"{ours['overall']['j2'] / rival['overall']['j2'] - 1:+.1%}",
                        f"{ours['overall']['itl_p99'] / rival['overall']['itl_p99'] - 1:+.1%}",
                        f"{ok_windows(ours) - ok_windows(rival):+d}",
                    ]
                )
        table(
            lines,
            ["Ours 相对参照", "J₂ 变化", "P99 ITL 变化", "合规窗增减"],
            comparisons,
        )
    if suite == "suite1_diurnal":
        lines += [
            "",
            "## 五段实测",
            "",
            "配置顺序为策略 / chunk / prefill / running / mixed / eviction。",
        ]
        for tag in STAGES:
            lines += ["", "### " + tag, ""]
            data = []
            for name, run in main.items():
                w = run["result"]["stages"][tag]
                cfg = next(
                    c for t, c in reversed(changes(run["events"])) if t < w["end"]
                )
                data.append(
                    [
                        name,
                        num(w["itl_p99"]),
                        num(w["j2"], 3),
                        percentage(w["counts"]["token"]),
                        percentage(w["counts"]["ttft"]),
                        w["retract"],
                        config_text(cfg),
                    ]
                )
            table(
                lines,
                [
                    "方法",
                    "P99 ITL ms",
                    "J₂",
                    "token 超限率",
                    "TTFT 超限率",
                    "抢占",
                    "段末配置",
                ],
                data,
            )
        ablations(lines, runs)
        if "ours" in runs:
            mechanisms(lines, runs["ours"])
    else:
        lines += [
            "",
            "## 生产轨迹分时段实测",
            "",
            "分段用于事后评价。J₂ 按到达归属，P99 ITL 从该时段全部相邻 token 间隔合并计算。",
        ]
        for i, (a, b) in enumerate(PERIODS):
            lines += ["", f"### {a // 60}–{b // 60} 分钟", ""]
            data = []
            for name, run in main.items():
                w = run["periods"][i]
                data.append(
                    [
                        name,
                        w["arrivals"],
                        num(w["itl_p99"]),
                        num(w["j2"], 3),
                        percentage(w["token"]),
                        percentage(w["ttft"]),
                        w["retract"],
                    ]
                )
            table(
                lines,
                [
                    "方法",
                    "请求",
                    "P99 ITL ms",
                    "J₂",
                    "token 超限率",
                    "TTFT 超限率",
                    "抢占",
                ],
                data,
            )
        if "ours" in runs:
            event_timeline(lines, runs["ours"])
    if "ours" in main:
        lines += ["", "## 漂移交回稳态", ""]
        data = []
        events = main["ours"]["events"]
        for i, e in enumerate(events):
            if e["event"] == "inconclusive_drift":
                follow = next(
                    (x for x in events[i + 1 :] if x["event"] == "episode"), {}
                )
                data.append(
                    [
                        num(e["t"], 1),
                        config_text(e["config"]),
                        ",".join(e["prev_flags"]) or "无",
                        num(follow.get("t"), 1),
                        follow.get("reason", "—"),
                    ]
                )
        lines.append(f"本次完整系统共交回 {len(data)} 次。")
        if data:
            table(
                lines,
                ["交回 s", "保留配置", "本窗违约", "下次触发 s", "下次触发原因"],
                data,
            )
    lines += ["", "## 原始运行与异常", ""]
    for name, run in runs.items():
        lines.append(f"- [{name}]({run['path']}/result.json)")
    for path in sorted(root.rglob("failure.json")):
        f = read(path)
        directory = path.parent
        method = read(directory / "run.json")["method"]
        lines.append(
            f"- [{method} 失败尝试]({path}) 已完成 {f['completed']} 条，失败 {f['failed']} 条，"
            f"重启 {f['restarts']} 次，退出原因 {f['error']}。"
        )
        for event in rows(directory / "events.jsonl"):
            if event["event"] == "tier0":
                lines.append(
                    f"  - {event['t']:.1f} s，{config_text(event['blacklisted'])}，{event['error']}。"
                )
        for log in sorted(directory.glob("server-*.log")):
            with log.open(errors="replace") as stream:
                error = next((line.strip() for line in stream if line.startswith(
                    ("torch.AcceleratorError:", "torch.OutOfMemoryError:", "RuntimeError:")
                )), None)
            if error:
                lines.append(f"  - [{log.name}]({log}) 记录了 `{error}`。")
    output = root / REPORTS[suite]
    tmp = output.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(output)
    print(f"{output}: {len(runs)} verified, {len(pending)} pending", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=ROOTS, required=True)
    build(p.parse_args().suite)
