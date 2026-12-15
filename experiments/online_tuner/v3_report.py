"""Render the final Suite 1 comparison using sealed runs and paired micro-trials."""

from collections import Counter

from .eval_report import RUNS, STAGES, changes, num, percentage, rows, table
from .eval_suite import DATA, PINS, complete, read
from .final_report import main_table, ok_windows, recurrence_steps
from .micro_ablations import CASES, ROOT as MICRO
from .report import config_text
from .run_v3 import ROOT

NEW = ("ours-r1", "ours-r2", "ours-no_whitebox", "ours-no_history")


def load(path):
    spec = read(path / "run.json")
    if not complete(path, spec) or spec["trace_sha256"] != PINS["suite1_diurnal"][0]:
        raise ValueError(f"Incomplete or mismatched replay: {path}")
    return dict(
        path=path,
        result=read(path / "result.json"),
        events=rows(path / "events.jsonl"),
        history=rows(path / "history.jsonl"),
        agent=rows(path / "agent.jsonl"),
    )


def prefix_audit(lines):
    d1 = read(ROOT / "suite1_diurnal-drift.json")
    d2 = read(ROOT / "suite2_bailian-drift.json")
    lines += [
        "## 1. 活跃前缀与端点温度",
        "",
        "每条请求到达时在过去 300 秒的 radix 树中匹配最长可复用前缀。窗口按到达归属合并匹配路径，共享路径上的 token 只计一次。分母为 65,536 个 KV token。",
        "",
        "### 每个连续 120 秒窗",
        "",
    ]
    data = []
    for stage in ("B", "C_pressure"):
        ws = [
            w
            for w in d1["windows"]
            if (720 if stage == "B" else 1440)
            <= w["start"]
            < (1440 if stage == "B" else 2160)
        ]
        data.append(
            [
                stage,
                ", ".join(str(w["start"]) for w in ws),
                ", ".join(str(w["unique_hot_tokens"]) for w in ws),
                f"{min(w['phi'][5] for w in ws):.3f}–{max(w['phi'][5] for w in ws):.3f}",
            ]
        )
    table(lines, ["阶段", "窗口起点 s", "依次命中的去重 token", "s(η_hot)"], data)
    for suite, report in (("Suite 1", d1), ("Qwen-Bailian", d2)):
        lines.append(
            suite
            + " 的双窗入口候选触发时刻为 "
            + "，".join(f"{w['end']} s（{w['dominant']}）" for w in report["triggers"])
            + "。"
        )
    legacy = read(DATA / "benchmarks-v1/frozen/suite2_bailian/drift.json")
    lines.append(
        f"冻结时的 {legacy['window_seconds']} 秒窗扫描也依次检出了 "
        + "、".join(f"{w['end']} s（{w['dominant']}）" for w in legacy["triggers"])
        + "。两次扫描的主导维度一致，确认时刻随窗口尺度及热点定义移动。"
    )
    extra = d1["additional_windows"]
    lines += [
        "",
        f"v2 两个异常评分窗为 {extra[0]['start']:.1f}–{extra[0]['end']:.1f} s 和 {extra[1]['start']:.1f}–{extra[1]['end']:.1f} s。"
        f"两窗新 η 均为零。固定原运行另外五维后，Δ_verify 从 {d1['old_verify_norm']:.3f} 降到 {d1['corrected_verify_norm']:.3f}，门禁阈值为 1。",
        "",
        f"[Suite 1 离线逐窗原始值]({ROOT}/suite1_diurnal-drift.json) · [Suite 2 离线逐窗原始值]({ROOT}/suite2_bailian-drift.json)",
    ]


def long_runs(lines, runs):
    calls = []
    for name in NEW:
        http = [e for e in runs[name]["agent"] if e.get("event") == "http"]
        calls.append(
            [
                name,
                len(http),
                sum(e["status"] == 200 and e["temperature"] == 0 for e in http),
                sum(e.get("fallback") == "retry_without_temperature" for e in http),
                sum(e["status"] == 200 and e["temperature"] is None for e in http),
            ]
        )
    table(
        lines,
        ["v3 方法", "HTTP 请求", "温度 0 返回 200", "400 参数降级", "省略温度返回 200"],
        calls,
    )
    lines += [
        "## 2. Suite 1 全局与五阶段",
        "",
        "每组连续发流 60 分钟、13,220 条请求，Qwen3-0.6B、同型号 RTX 3090 Ti、65,536-token KV、900 workers、ITL SLO 120 ms。四个 v3 运行独立启动并隔离历史。两个完整系统重复均在 GPU 0，两个消融均在 GPU 1。"
        "静态和 Oracle 沿用 Suite 1 v2 报告引用的原始运行，三个在线基线沿用 v2 的特征与采样设置。J₂ 按到达请求、原始输入长度和实际首 token 时刻计算。",
    ]
    main_table(lines, runs)
    r1, r2 = (runs[name]["result"] for name in NEW[:2])
    first = []
    for name in NEW[:2]:
        events = runs[name]["events"]
        first.append(
            next((e["config"] for e in events if e.get("reason") == "New1"), None)
        )
    lines += [
        f"同卡两轮 J₂ 分别为 {r1['overall']['j2']:.3f} 与 {r2['overall']['j2']:.3f}，"
        f"P99 ITL 为 {r1['overall']['itl_p99']:.2f} 与 {r2['overall']['itl_p99']:.2f} ms，合规窗为 {ok_windows(r1)} 与 {ok_windows(r2)} 个。"
        f"首个候选六项配置{'相同' if first[0] == first[1] else '不同'}。两次运行覆盖实际在线观测、外部调用耗时及服务执行波动。"
    ]
    sequences = [
        [e for e in runs[name]["events"] if e.get("reason") == "New1"]
        for name in NEW[:2]
    ]
    for index, (left, right) in enumerate(zip(*sequences), 1):
        if left["config"] != right["config"]:
            lines.append(
                f"第 {index} 次切入候选时首次分叉。r1 在 {left['t']:.1f} 秒切入 {config_text(left['config'])}，"
                f"r2 在 {right['t']:.1f} 秒切入 {config_text(right['config'])}。"
            )
            break
    limited = [
        (name, runs[name]["result"]["client"]["arrivals_above_worker_limit"])
        for name in NEW
    ]
    lines.append(
        "达到 HTTP worker 上限的到达次数为 "
        + "、".join(f"{name} {count}" for name, count in limited)
        + "。相应运行的客户端 TTFT 包含等待可用 worker 的时间。"
    )
    for tag in STAGES:
        lines += ["", "### " + tag, ""]
        data = []
        for name, run in runs.items():
            r = run["result"]["stages"][tag]
            end_config = next(
                c for t, c in reversed(changes(run["events"])) if t < r["end"]
            )
            data.append(
                [
                    name,
                    num(r["j2"], 3),
                    num(r["itl_p99"]),
                    percentage(r["counts"]["ttft"]),
                    int(r["retract"]),
                    config_text(end_config),
                ]
            )
        table(
            lines,
            ["方法", "J₂", "P99 ITL ms", "TTFT 超限率", "抢占", "阶段末配置"],
            data,
        )
    lines += ["### A 与 A2", ""]
    table(
        lines,
        [
            "配置",
            "阶段",
            "尝试",
            "至首次全合规采纳步数",
            "至首次全合规采纳 s",
            "首提案检索到 A 的记录数",
        ],
        [
            [name, tag, *recurrence_steps(runs[name], a, a + 720)]
            for name in NEW
            for tag, a in (("A", 0), ("A2", 2880))
        ],
    )
    lines += ["### 3300–3320 s 瞬态尖峰", ""]
    spike = []
    for name in NEW:
        run = runs[name]
        e = run["events"]
        w = run["result"]["spike_windows"][1]

        def actions(a, b):
            return [
                x
                for x in e
                if a <= x["t"] < b
                and x["event"] in ("episode", "switch", "tier0", "tier1", "restart")
            ]

        inside = Counter(x["event"] for x in actions(3300, 3320))
        windows = [
            entry
            for entry in rows(run["path"] / "windows.jsonl")
            if entry["label"] == "guard"
            and any(a < 3320 and 3300 < b for a, b in entry["parts"])
        ]
        closes = [b for win in windows for _, b in win["parts"]]
        immediate = [
            x
            for x in e
            if x["event"] == "episode" and any(0 <= x["t"] - b < 3 for b in closes)
        ]
        spike.append(
            [
                name,
                w["arrivals"],
                num(w["j2"], 3),
                num(w["itl_p99"]),
                inside["episode"],
                inside["switch"],
                ",".join(x["reason"] for x in immediate)
                or ("无" if closes else "未处于稳态护栏窗"),
                ", ".join(f"{x['t']:.1f} {x['event']}" for x in actions(3320, 3600))
                or "无",
            ]
        )
    table(
        lines,
        [
            "方法",
            "请求",
            "J₂",
            "P99 ITL ms",
            "尖峰内回合",
            "尖峰内切换",
            "覆盖尖峰护栏窗结束时触发",
            "尖峰后控制事件",
        ],
        spike,
    )


def micro_results(lines):
    lines += [
        "## 3. 固定候选专项",
        "",
        "每对 ON/OFF 在同一张卡、同一份连续切片、相同预热和初始配置下各跑一次。相对时间 120 秒，控制器直接接收一个固定候选。各组按协议使用独立服务和本地历史。",
    ]
    all_results = {}
    for case in CASES:
        for flag in ("on", "off"):
            path = MICRO / f"{case}_{flag}"
            spec = read(path / "run.json")
            if not complete(path, spec):
                raise ValueError(f"Unverified micro-trial: {path}")
            all_results[(case, flag)] = read(path / "result.json")
        a, b = all_results[(case, "on")], all_results[(case, "off")]
        for field in (
            "gpu",
            "base",
            "candidate",
            "source_sha256",
            "trace_sha256",
            "source_seconds",
            "runtime_sha256",
            "experiment_sha256",
            "n",
        ):
            if a[field] != b[field]:
                raise ValueError(f"Unmatched {case}/{field}")
    lines += [
        "",
        "### Watchdog",
        "",
        "GPU 0 回放 B 段 720–1080 s。起始 HRRN/1024/8192/2048/True/LRU，候选 HRRN/2048/4096/2048/False/LRU。"
        "暴露从候选生效至回到基线，恢复从回到基线起取 60 秒。另给两组固定墙钟区间，便于比较相同的到达请求。",
    ]
    data = []
    for flag in ("on", "off"):
        r = all_results["watchdog", flag]
        for label in (
            "baseline",
            "exposure",
            "recovery",
            "common_trial",
            "common_followup",
        ):
            w = r["windows"][label]
            data.append(
                [
                    flag,
                    label,
                    num(w["start"], 1),
                    num(w["end"] - w["start"], 1),
                    w["arrivals"],
                    num(w["itl_p99"]),
                    num(w["ttft_p99"]),
                    num(w["ttft_max"]),
                    w["waiting_peak"],
                    num(w["j2"], 3),
                    r["verdict"],
                ]
            )
    table(
        lines,
        [
            "开关",
            "区间",
            "起点 s",
            "时长 s",
            "请求",
            "P99 ITL ms",
            "P99 TTFT s",
            "Max TTFT s",
            "队列峰值",
            "J₂",
            "裁决",
        ],
        data,
    )
    lines += [
        "### Drift Gate",
        "",
        "GPU 1 回放两个真实跨段边界。两臂都关闭 Tier-1，使同一候选完整进入慢路径；漂移门禁是配对中唯一的控制差异。每个边界落在切入候选约 30 秒后。",
    ]
    data = []
    for case in ("drift_gate_bc", "drift_gate_cd"):
        for flag in ("on", "off"):
            r = all_results[case, flag]
            data.append(
                [
                    case[-2:].upper(),
                    flag,
                    r["source_seconds"],
                    num(r["injection"], 2),
                    config_text(r["candidate"]),
                    num(r["verify_norm"], 3),
                    r["verdict"],
                    json_bool(r["accepted"]),
                    r["anchor_changed"],
                    config_text(r["native_end_config"]),
                ]
            )
    table(
        lines,
        [
            "边界",
            "开关",
            "源切片 s",
            "切入 s",
            "固定候选",
            "Δ_verify",
            "历史 verdict",
            "历史 accepted",
            "锚点改变",
            "裁决后配置",
        ],
        data,
    )
    for case in ("drift_gate_bc", "drift_gate_cd"):
        off = all_results[case, "off"]
        if off["verify_norm"] >= 1 and off["accepted"] is True:
            lines.append(
                f"{case[-2:].upper()} 的 OFF 臂在不可比流量上将 {off['verdict']} 作为胜出写入历史，锚点更新为 {off['anchor_after']}。"
            )
        elif off["verify_norm"] >= 1:
            lines.append(
                f"{case[-2:].upper()} 的 OFF 臂在不可比流量上记录 {off['verdict']}，本次没有观测到误采纳候选。"
            )
    return all_results


def json_bool(value):
    return {True: "true", False: "false", None: "null"}[value]


def main():
    runs = {}
    for name in RUNS:
        if name == "ours":
            continue
        src = (
            "suite1-main-v1"
            if name.startswith("static") or name == "per_stage_oracle"
            else "suite1-v2"
        )
        runs[name] = load(DATA / src / name)
    runs.update({name: load(ROOT / name) for name in NEW})
    lines = ["# Suite 1 最终复验与防御机制固定候选对照", ""]
    prefix_audit(lines)
    long_runs(lines, runs)
    micro = micro_results(lines)
    lines += [
        "",
        "## 4. 原始产物与单测",
        "",
        f"[单测完整输出]({ROOT}/unit-tests.log)",
        "",
    ]
    lines += [
        "- " + s
        for s in (ROOT / "unit-tests.log").read_text().splitlines()
        if s.startswith("Ran ") or s == "OK"
    ]
    lines.append("")
    for name, run in runs.items():
        p = run["path"]
        lines.append(
            f"- {name} [结果]({p}/result.json) · [完整性摘要]({p}/complete.json)"
        )
    for case, flag in micro:
        p = MICRO / f"{case}_{flag}"
        lines.append(
            f"- {p.name} [结果]({p}/result.json) · [控制事件]({p}/events.jsonl) · [历史]({p}/history.jsonl)"
        )
    for root in (ROOT, MICRO, DATA / "suite1-v2/previous-attempts"):
        for f in sorted(root.rglob("failure.json")):
            v = read(f)
            lines.append(
                f"- [失败尝试]({f})，已完成 {v['completed']}，失败 {v['failed']}，{v['error']}。"
            )
    lines.append(
        f"- [冻结 Suite 1 manifest]({DATA}/benchmarks-v1/frozen/suite1_diurnal/manifest.json) · [微实验三份共享切片]({MICRO}/slices)"
    )
    out = ROOT / "FINAL_SUMMARY_REPORT.md"
    tmp = out.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(out)
    print(out, flush=True)


if __name__ == "__main__":
    main()
