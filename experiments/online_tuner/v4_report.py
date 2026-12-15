"""Validate the v4 replays and audit the controller decisions from their raw windows."""

from collections import Counter
from math import isclose
from statistics import fmean

from .benchmark_static import trace_rows
from .controller import comparable, settled
from .deb import ACCEPT, Score, decide
from .eval_report import RUNS, STAGES, changes, num, percentage, rows, table
from .eval_suite import DATA, PINS, complete, frozen, read, runtime_digest
from .final_report import main_table, verify_static
from .observation import TRIGGER
from .report import config_text
from .run_v4 import BAILIAN, ROOT
from .v3_report import NEW, micro_results

RERUN_BAILIAN = DATA / "suite2-v4-rerun-20261211"
INITIAL_BAILIAN_LABEL = "ours-r1（首轮）"
V4_RUNTIME_SHA256 = "cc15aa9f9fd0e960456f67094da3643474cf3f5bdb4b3d7109ec56f2fd108ac6"


def sealed(path, suite):
    spec = read(path / "run.json")
    if not complete(path, spec) or spec["trace_sha256"] != PINS[suite][0]:
        raise ValueError(f"Invalid replay: {path}")
    return dict(
        path=path,
        result=read(path / "result.json"),
        events=rows(path / "events.jsonl"),
        agent=rows(path / "agent.jsonl"),
        history=rows(path / "history.jsonl"),
    )


def comparison(suite):
    production = suite == "suite2_bailian"
    runs = {}
    for name in RUNS:
        if name == "ours" or (production and name == "per_stage_oracle"):
            continue
        static = name.startswith("static")
        if production and static:
            key = name.split("-")[-1] if "-" in name else "default"
            path = DATA / "benchmarks-v1/runs" / ("mid6A-" + key)
            r = read(path / "result.json")
            events = verify_static(
                path,
                key,
                r,
                read(DATA / "benchmarks-v1/frozen" / suite / "manifest.json"),
            )
            runs[name] = dict(path=path, result=r, events=events, history=[], agent=[])
        else:
            folder = (
                "suite2-main-v1"
                if production
                else (
                    "suite1-main-v1"
                    if static or name == "per_stage_oracle"
                    else "suite1-v2"
                )
            )
            runs[name] = sealed(DATA / folder / name, suite)
    if production:
        original = sealed(BAILIAN / "ours-r1", suite)
        if (RERUN_BAILIAN / "ours-r1/complete.json").exists():
            runs["ours-r1"] = sealed(RERUN_BAILIAN / "ours-r1", suite)
            runs[INITIAL_BAILIAN_LABEL] = original
        else:
            runs["ours-r1"] = original
    else:
        for name in NEW:
            runs[name] = sealed(ROOT / name, suite)
    return runs


def as_view(w):
    return dict(e=w, phi=w["phi"], score=Score(w["counts"], w["j2"], len(w["pending"])))


def v4_watchdog_signals(base, window, slo, window_seconds=15, *, prev_waiting=None):
    """Replay the queue-height and rate thresholds used by the archived v4 runs."""
    signals = set()
    if (window["itl_p99"] or 0) > max(2 * slo, 1.5 * (base["itl_p99"] or 0)):
        signals.add("itl")
    if (
        window["waiting_last"] > window["waiting_first"] + 1
        and (prev_waiting is None or window["waiting"] >= prev_waiting)
        and window["waiting"] > max(10, 1.5 * base["waiting"] + 5)
    ):
        signals.add("waiting")
    if (window["retract"] or 0) / window_seconds > max(
        3 / 15, 3 * (base["retract"] or 0) / 105
    ):
        signals.add("retract")
    return signals


def audit_trials(run):
    events, windows, history = (
        run["events"],
        rows(run["path"] / "windows.jsonl"),
        run["history"],
    )
    decisions = [e for e in events if e["event"] == "trial_result"]
    shots = [e for e in events if e.get("reason") == "New1"]
    if len(decisions) != len(history):
        raise ValueError("history cardinality mismatch")
    refresh = [e for e in events if e.get("reason") == "Old-refresh"]
    permissions = [e for e in events if e["event"] == "refresh_needed"]
    if len(refresh) != len(permissions):
        raise ValueError("unmatched Old-refresh decision")
    banked_parts = set()
    checks = Counter()
    details = []
    for event, h in zip(decisions, history, strict=True):
        start = next(e["ack"] for e in reversed(shots) if e["ack"] <= event["t"])
        trial = [w for w in windows if start <= w["t"] <= event["t"]]
        tails = [w for w in trial if w["label"] == "new_tail"]
        outcome = event["decision"]
        if outcome != h["verdict"]:
            raise ValueError("event/history disagreement")
        if tails:
            old = next(w for w in trial if w["label"] == "old_tail")
            new = tails[-1]
            lag = new["asof"] - new["parts"][-1][1]
            # An end-of-stream interruption is recorded as inconclusive.
            if outcome != "inconclusive" or lag == 30 or not new["pending"]:
                before, after = as_view(old)["score"], as_view(new)["score"]
                assert isclose(old["asof"] - old["parts"][-1][1], 30)
                assert lag in (0, 15, 30) or any(isclose(lag, x) for x in (0, 15, 30))
                assert not new["pending"] or isclose(lag, 30)
                assert decide(before, after) == outcome
                checks["score30"] += 1
                if outcome == "severity_gain":
                    booked = next(
                        e
                        for e in events
                        if e["event"] == "banked_improvement" and e["t"] >= event["t"]
                    )
                    assert (
                        booked["config"] == h["tried_cfg"]
                        and booked["parts"] == new["parts"]
                    )
                    assert (
                        before.flags()
                        and after.flags()
                        and after.severity() <= 0.8 * before.severity()
                    )
                    banked_parts.add(tuple(new["parts"][0]))
                    details.append(
                        [
                            num(event["t"], 1),
                            outcome,
                            num(before.severity()),
                            num(after.severity()),
                            len(new["pending"]),
                            num(lag, 0),
                        ]
                    )
                    checks["severity_gain"] += 1
        if outcome == "watchdog_reject":
            base = next(
                w
                for w in reversed(windows)
                if w["t"] < start
                and (
                    w["label"] in ("before", "retry_baseline")
                    or (
                        w["label"] == "new_tail"
                        and tuple(w["parts"][0]) in banked_parts
                    )
                )
            )
            watches = [w for w in trial if w["label"] == "watch"]
            recoveries = [w for w in trial if w["label"] == "recovery"]
            assert len(watches) >= 2 and len(recoveries) == 1
            rec = as_view(recoveries[0])
            b = as_view(base)
            previous = watches[-3]["waiting"] if len(watches) >= 3 else None
            danger = v4_watchdog_signals(
                base, watches[-2], 120, prev_waiting=previous
            ) & v4_watchdog_signals(
                base, watches[-1], 120, prev_waiting=watches[-2]["waiting"]
            )
            assert (
                danger
                and comparable(b, rec, TRIGGER)
                and comparable(as_view(watches[-1]), rec, TRIGGER)
            )
            assert not v4_watchdog_signals(base, recoveries[0], 120, 30) and (
                b["score"].flags() or settled(b, rec)
            )
            assert isclose(
                recoveries[0]["parts"][0][1] - recoveries[0]["parts"][0][0], 30
            )
            next_boundary = next(
                (
                    e["t"]
                    for e in events
                    if e["t"] > event["t"]
                    and (e.get("reason") == "New1" or e["event"] == "episode")
                ),
                float("inf"),
            )
            assert not any(
                event["t"] < w["t"] < next_boundary and w["label"] == "retry_recovery"
                for w in windows
            )
            checks["watchdog_reject"] += 1
            details.append(
                [
                    num(event["t"], 1),
                    outcome,
                    ",".join(sorted(danger)),
                    "、".join(sorted(b["score"].flags())) or "合规",
                    "—",
                    "30",
                ]
            )
    checks["refresh"] = len(refresh)
    checks["breached_refresh"] = sum(bool(e["base_breaches"]) for e in permissions)
    for perm in permissions:
        b = as_view(
            next(
                w
                for w in reversed(windows)
                if w["parts"] == perm["base_parts"]
                and w["t"] < perm["t"]
                and w["label"] in ("before", "retry_baseline", "new_tail")
            )
        )
        rec = as_view(
            next(
                w
                for w in windows
                if w["label"] == "retry_recovery"
                and w["parts"] == perm["recovery_parts"]
            )
        )
        assert (
            not b["score"].flags()
            and comparable(b, rec, TRIGGER)
            and not settled(b, rec)
        )
    return checks, details


def verify_replay(
    run, suite, gpu, expected, display_name=None, *, expected_runtime_sha256=None
):
    path, r = run["path"], run["result"]
    restarts = len(list(path.glob("launch-*.json"))) - 1
    spec = read(path / "run.json")
    checks = dict(
        gpu=gpu,
        suite=suite,
        method="ours",
        temperature=0,
        model="gpt-6.2-sol",
        runtime_sha256=(
            runtime_digest() if expected_runtime_sha256 is None else expected_runtime_sha256
        ),
        max_workers=900,
        seconds=3600,
        slo_ms=120,
        entry_window=120,
    )
    if (
        any(spec[k] != v for k, v in checks.items())
        or restarts
        or any(e["event"] == "restart" for e in run["events"])
    ):
        raise ValueError(f"runtime, options or restart count mismatch in {path}")
    name = path.name
    replicate = int(name[-1]) if name.startswith("ours-r") else None
    assert (
        spec["replicate"] == replicate
        and spec["no_whitebox"] == (name == "ours-no_whitebox")
        and spec["no_history"] == (name == "ours-no_history")
    )
    assert not spec["no_watchdog"] and not spec["no_drift_gate"]
    seen = set()
    for row in trace_rows(path / "responses.jsonl"):
        rid = row["rid"]
        assert rid not in seen and len(row["tokens"]) == row["out"] == expected[rid]
        seen.add(rid)
    assert seen == expected.keys() and r["failed"] == 0 and r["n"] == len(seen)
    calls = [e for e in run["agent"] if e.get("event") == "http"]
    return [
        suite,
        display_name or name,
        gpu,
        r["n"],
        r["failed"],
        restarts,
        len(calls),
        sum(e.get("temperature") == 0 and e["status"] == 200 for e in calls),
    ]


def suite1_details(lines, runs):
    for tag in STAGES:
        lines.extend(["", f"### {tag}", ""])
        data = []
        for name, run in runs.items():
            w = run["result"]["stages"][tag]
            cfg = next(c for t, c in reversed(changes(run["events"])) if t < w["end"])
            data.append(
                [
                    name,
                    num(w["j2"], 3),
                    num(w["itl_p99"]),
                    percentage(w["counts"]["ttft"]),
                    w["retract"],
                    num(w["waiting"]),
                    w["waiting_peak"],
                    config_text(cfg),
                ]
            )
        table(
            lines,
            [
                "方法",
                "J₂",
                "P99 ITL ms",
                "TTFT 超限",
                "抢占",
                "平均等待队列",
                "等待峰值",
                "阶段末配置",
            ],
            data,
        )
    lines.extend(["", "### 3300–3320 秒瞬态尖峰", ""])
    spike = []
    for name, run in runs.items():
        w = run["result"]["spike_windows"][1]
        actions = [e for e in run["events"] if 3300 <= e["t"] < 3320]
        spike.append(
            [
                name,
                w["arrivals"],
                num(w["j2"], 3),
                num(w["itl_p99"]),
                sum(e["event"] == "episode" for e in actions),
                ", ".join(e["reason"] for e in actions if e["event"] == "switch")
                or "无",
            ]
        )
    table(lines, ["方法", "到达数", "J₂", "P99 ITL ms", "新回合", "切换原因"], spike)
    lines.extend(["", "### 重复性与 B 段排队", ""])
    data = []
    for name in NEW:
        path = runs[name]["path"]
        r = runs[name]["result"]
        w = r["stages"]["B"]
        samples = rows(path / "telemetry.jsonl")
        thirds = [
            fmean(t["waiting"] for t in samples if a <= t["t"] < a + 240)
            for a in (720, 960, 1200)
        ]
        prev = read(DATA / "suite1-v3" / name / "result.json")["stages"]["B"]
        data.append(
            [
                name,
                num(prev["j2"], 3),
                num(w["j2"], 3),
                "/".join(num(x) for x in thirds),
                w["waiting_peak"],
                num(w["ttft_max"]),
                r["client"]["arrivals_above_worker_limit"],
            ]
        )
    table(
        lines,
        [
            "方法",
            "B 段 v3 J₂",
            "B 段 v4 J₂",
            "v4 前/中/后四分钟平均等待",
            "等待峰值",
            "最大 TTFT s",
            "全程 worker 满时到达",
        ],
        data,
    )
    first, second = (runs[n] for n in NEW[:2])
    a, b = (r["result"] for r in (first, second))
    lines.append(
        f"完整系统两轮 J₂ 分别为 {a['overall']['j2']:.3f}、{b['overall']['j2']:.3f}，合规窗分别为 "
        f"{sum(not w['breaches'] for w in a['guards'])}、{sum(not w['breaches'] for w in b['guards'])} 个。两轮按实验要求各使用一张 GPU。"
    )
    sequences = [
        [e for e in r["events"] if e.get("reason") == "New1"] for r in (first, second)
    ]
    same = 0
    for left, right in zip(*sequences):
        if left["config"] != right["config"]:
            lines.append(
                f"第 {same + 1} 个候选首次分叉。r1 在 {left['t']:.1f} s 选择 {config_text(left['config'])}，"
                f"r2 在 {right['t']:.1f} s 选择 {config_text(right['config'])}。"
            )
            break
        same += 1
    lines.append(
        f"相同的初始候选数为 {same}，两轮共尝试 {len(sequences[0])} 和 {len(sequences[1])} 次。"
    )


def main(path=ROOT / "FINAL_V4_REPORT.md"):
    suites = {s: comparison(s) for s in PINS}
    integrity = []
    audits = []
    examples = []
    for suite, runs in suites.items():
        trace, _ = frozen(suite)
        expected = {r["rid"]: r["output_length"] for r in trace_rows(trace)}
        for name in runs:
            if name not in (*NEW, INITIAL_BAILIAN_LABEL):
                continue
            run = runs[name]
            gpu = int(name in ("ours-r2", "ours-no_history"))
            integrity.append(
                verify_replay(
                    run, suite, gpu, expected, name, expected_runtime_sha256=V4_RUNTIME_SHA256
                )
            )
            counts, details = audit_trials(run)
            audits.append(
                [
                    suite,
                    name,
                    *[
                        counts[k]
                        for k in (
                            "score30",
                            "refresh",
                            "breached_refresh",
                            "watchdog_reject",
                            "severity_gain",
                        )
                    ],
                ]
            )
            examples.extend([[suite, name, *row] for row in details])
    tests = (ROOT / "unit-tests.log").read_text()
    assert tests.strip().endswith("OK")
    aa = [
        x
        for x in read(ROOT / "aa-replay/decisions.json")
        if (x["width"], x["unit"], x["delta"], x["margin"])
        == (120, "token", 0.01, 0.10)
    ]
    lines = [
        "# SGLang 在线调优 v4 终版复验",
        "",
        "## 完整性与 A/A",
        "",
        f"{len(integrity)} 次 v4 回放使用同一 runtime SHA-256 `{V4_RUNTIME_SHA256}`。65,536-token KV、900 workers、CUDA Graph 与 overlap 开启，真实 GPT 模型 gpt-6.2-sol、请求温度 0。"
        "逐组核验 complete.json 的产物摘要、冻结 trace 哈希、每个 RID 的输出 token 数和服务启动代数。",
        "",
        next(l for l in tests.splitlines() if l.startswith("Ran ")) + "，全部通过。"
        f"Milestone 1 归档实际保存 A/B/D 各六对。对称 Score₃₀ 下误转正 {sum(x['decision'] in ACCEPT for x in aa)}/{len(aa)} 对。",
        "",
        f"[单测]({ROOT}/unit-tests.log) · [逐对 A/A 裁决]({ROOT}/aa-replay/decisions.csv)",
    ]
    table(
        lines,
        [
            "套件",
            "方法",
            "GPU",
            "成功",
            "失败",
            "重启",
            "HTTP 尝试",
            "温度 0 且 HTTP 200",
        ],
        integrity,
    )
    lines += [
        "",
        "## Suite 1 昼夜负载",
        "",
        "J₂ 使用到达 cohort 的归一化 TTFT。合规率按 30 个固定 120 秒窗在窗末截断计分。Score₃₀ 用于回合内的 Old/New 验收。"
        "四个 v4 方法使用新控制面，静态、Oracle 和其余在线方法引用 v2 报告核验的同轨迹基线。",
    ]
    main_table(lines, suites["suite1_diurnal"])
    suite1_details(lines, suites["suite1_diurnal"])
    lines += [
        "",
        "## Suite 2 Qwen-Bailian 生产轨迹",
        "",
        "四个静态和三个在线对照沿用原基线。",
    ]
    production = suites["suite2_bailian"]
    if INITIAL_BAILIAN_LABEL in production:
        initial = production[INITIAL_BAILIAN_LABEL]
        errors = Counter(e["status"] for e in initial["agent"] if e.get("event") == "http")
        lines.append(
            "ours-r1 为 GPU 0 同卡复跑。首轮的 GPT 请求按 HTTP 状态统计为 "
            + "、".join(f"{status} × {n}" for status, n in errors.items())
            + f"，产生 {len(initial['history'])} 条试验记录。"
        )
    main_table(lines, production)
    lines += [
        "",
        "## 控制面逐次核验",
        "",
        "从控制窗复算 Old/New 双侧的截止时间与 Deb 裁决。对已归因的 Watchdog 拒绝核验连续两窗灾难信号、30 秒静置、短窗可比性及下一次尝试前的等待。"
        "对每次 severity_gain 复算严重度并匹配落袋配置和窗口。",
    ]
    table(
        lines,
        [
            "套件",
            "方法",
            "复算 Score₃₀ 裁决",
            "Old-refresh",
            "违约基线 refresh",
            "watchdog_reject 核验",
            "severity_gain 核验",
        ],
        audits,
    )
    if examples:
        table(
            lines,
            [
                "套件",
                "方法",
                "时刻 s",
                "裁决",
                "旧 U / 灾难信号",
                "新 U / 基线违约",
                "剩余 pending",
                "尾追或静置 s",
            ],
            examples,
        )
    lines += [
        "",
        "## 历史固定候选微实验",
        "",
        "以下结果来自 micro-ablations-v1 的同卡固定候选对照，使用当时的控制器。v4 现场行为列在上表。",
    ]
    micro_results(lines)
    lines += ["", "## 原始运行", ""]
    for suite, runs in suites.items():
        for name, r in runs.items():
            lines.append(f"- {suite} / {name} [原始结果]({r['path']}/result.json)")
    for root in (ROOT, BAILIAN, RERUN_BAILIAN):
        for failure in sorted(root.rglob("failure.json")):
            f = read(failure)
            lines.append(
                f"- [中断尝试]({failure}) 完成 {f['completed']}，失败 {f['failed']}，{f['error']}。"
            )
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)
    print(path, flush=True)


if __name__ == "__main__":
    main()
