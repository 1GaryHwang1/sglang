"""Replay a frozen benchmark with a static or online controller on a dedicated GPU."""

import argparse
import csv
import fcntl
import hashlib
import json
import shutil
import time
from pathlib import Path

from experiments.coupled_motivation.traces import sha, write
from .agent import Agent, DEFAULT, SYSTEM, append
from .baselines import Bandit, Heuristic, OUTCOME_SYSTEM, POLICY_SYSTEM, oracle_schedule
from .benchmark_static import CONFIGS, run as run_static, score_run, trace_rows
from .controller import Controller
from .server import Server
from .traffic import Horizon, Traffic

DATA = Path("/home/hrx/sglang-trace-results")
ROOT = DATA / "suite1-main-v1"
FROZEN = DATA / "benchmarks-v1/frozen"
PINS = {
    "suite1_diurnal": (
        "4108a31754f229a9a03dfabb6189f9344b1336fb39437382071ecb9e47c88a1b",
        13220,
    ),
    "suite2_bailian": (
        "6a6606f0d717f3b63c425e3a662dcad91e0811483e7dde896c35f94daeca1896",
        13623,
    ),
}
METHODS = (
    "static_default",
    "static_cfg",
    "per_stage_oracle",
    "policy_only",
    "heuristic",
    "bandit",
    "ours",
)
ABLATIONS = ("no_whitebox", "no_history", "no_watchdog", "no_drift_gate")


RUNTIME_FILES = (
    "agent.py",
    "controller.py",
    "observation.py",
    "traffic.py",
    "server.py",
    "engine_observer.py",
    "deb.py",
    "baselines.py",
    "benchmark_static.py",
    "eval_suite.py",
)


def runtime_digest():
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for filename in RUNTIME_FILES:
        digest.update((filename + ":" + sha(root / filename)).encode())
    return digest.hexdigest()


def require_space():
    free = shutil.disk_usage(DATA).free
    if free < 2 * 1024**3:
        raise OSError(
            f"Stopping before replay: {free / 1024**3:.2f} GiB available in {DATA}"
        )
    return free


def read(path):
    return json.loads(path.read_text())


def frozen(suite):
    folder = FROZEN / suite
    manifest = read(folder / "manifest.json")
    path = folder / manifest["trace"]
    digest, n = PINS[suite]
    if sha(path) != digest or manifest["sha256"] != digest or manifest["requests"] != n:
        raise ValueError(f"frozen trace mismatch: {path}")
    return path, manifest


def rank_result(result):
    overall = result["overall"]
    return (
        sum(bool(w["breaches"]) for w in result["guards"]),
        bool(overall["breaches"]),
        overall["severity"] if overall["breaches"] else 0,
        overall["j2"],
    )


def select_oracle_b(root, trace, gpu):
    folder = root / "oracle-b-calibration"
    folder.mkdir(exist_ok=True)
    target = folder / "trace.jsonl"
    m = read(trace.with_name("manifest.json"))
    begin, end = next(s["seconds"] for s in m["stages"] if s["name"] == "B")
    tmp = target.with_suffix(".tmp")
    with tmp.open("w") as out:
        for row in trace_rows(trace):
            if begin * 1000 <= row["timestamp"] < end * 1000:
                row["timestamp"] -= begin * 1000
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
    tmp.replace(target)
    digest = sha(target)
    results = {}
    for name in ("hrrn", "spf16"):
        path = folder / name
        result_path = path / "result.json"
        result = read(result_path) if result_path.exists() else {}
        if not (
            result.get("trace_sha256") == digest
            and result["gpu"] == gpu
            and result["config"] == CONFIGS[name]
            and result["n"] == 3600
            and not result["failed"]
        ):
            archive(path)
            run_static(target, path, name, gpu, end - begin, workers=900)
            result = read(result_path)
        if result["client"]["arrivals_above_worker_limit"]:
            raise ValueError(f"client saturation in B control {name}")
        results[name] = result
    winner = min(results, key=lambda k: rank_result(results[k]))
    write(
        folder / "choice.json",
        dict(
            selected=winner,
            gpu=gpu,
            trace_sha256=digest,
            source_sha256=m["sha256"],
            seconds=[begin, end],
            scores={k: rank_result(v) for k, v in results.items()},
        ),
    )
    return winner


def archive(path):
    if path.exists():
        attempts = path.parent / "previous-attempts"
        attempts.mkdir(exist_ok=True)
        path.rename(attempts / f"{path.name}-{time.time_ns()}")


def export_windows(root, result):
    rows = result["guards"]
    with (
        (root / "fixed-windows.jsonl").open("w") as f,
        (root / "fixed-windows.csv").open("w") as out,
    ):
        writer = csv.DictWriter(out, list(rows[0]))
        writer.writeheader()
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            writer.writerow(
                {
                    k: json.dumps(v) if isinstance(v, (dict, list, tuple)) else v
                    for k, v in row.items()
                }
            )


def seal(path, info, result):
    if (
        result["n"] != info["planned"]
        or result["failed"]
        or result["overall"]["arrivals"] != info["planned"]
        or len(result["guards"]) != info["seconds"] // 120
    ):
        raise ValueError("incomplete evaluation")
    export_windows(path, result)
    write(path / "result.json", result)
    names = artifact_names(path, info)
    write(
        path / "complete.json",
        dict(spec=info, hashes={n: sha(path / n) for n in names}),
    )


def artifact_names(path, info):
    names = [
        "result.json",
        "run.json",
        "events.jsonl",
        "responses.jsonl",
        "telemetry.jsonl",
        "lifecycle.tsv",
        "launch-1.json",
        "server-1.json",
        "server-1.log",
        "fixed-windows.csv",
        "fixed-windows.jsonl",
    ]
    if info["method"] in ("ours", "policy_only", "heuristic", "bandit"):
        names.extend(
            ["agent.jsonl", "history.jsonl", "blacklist.jsonl", "windows.jsonl"]
        )
    names.extend(p.name for p in path.glob("server-*.log") if p.name not in names)
    return names


def complete(path, spec):
    marker = path / "complete.json"
    if not marker.exists():
        return False
    try:
        saved = read(marker)
        hashes = saved["hashes"]
        return (
            saved["spec"] == spec
            and set(artifact_names(path, spec)) <= hashes.keys()
            and all(
                (path / n).is_file() and sha(path / n) == h for n, h in hashes.items()
            )
        )
    except (OSError, KeyError, ValueError, TypeError):
        return False


def reuse_default(source, path, trace, spec):
    result = read(source / "result.json")
    startup = read(source / "server-1.json")
    ack = read(source / "static_config.json")
    settings = {
        "random_seed": 42,
        "max_total_tokens": 65536,
        "disable_cuda_graph": False,
        "disable_overlap_schedule": False,
        "enable_metrics": True,
        "load_snapshot_publish_interval": 1,
        "model_path": "/models/Qwen3-0.6B",
    }
    knobs = dict(DEFAULT)
    knobs["new_schedule_policy"] = knobs.pop("schedule_policy")
    if not (
        result["trace_sha256"] == spec["trace_sha256"]
        and result["config"] == DEFAULT
        and result["max_workers"] == 900
        and result["seconds"] == 3600
        and result["gpu"] == spec["gpu"]
        and result["client"]["arrivals_above_worker_limit"] == 0
        and len(result["stages"]) == 5
        and ack["success"]
        and ack["new_config"] == knobs
        and all(startup[k] == v for k, v in settings.items())
    ):
        raise ValueError("default source does not match the evaluation")
    expected = {r["rid"]: r["output_length"] for r in trace_rows(trace)}
    for row in trace_rows(source / "responses.jsonl"):
        if expected.pop(row["rid"]) != row["out"] or len(row["tokens"]) != row["out"]:
            raise ValueError("default response integrity mismatch")
    if expected:
        raise ValueError("missing default responses")
    for name in (
        "lifecycle.tsv",
        "responses.jsonl",
        "telemetry.jsonl",
        "launch-1.json",
        "server-1.json",
        "server-1.log",
        "static_config.json",
    ):
        shutil.copyfile(source / name, path / name)
    append(
        path / "events.jsonl",
        dict(
            event="initial",
            t=0,
            config=DEFAULT,
            response=read(source / "static_config.json"),
        ),
    )
    seal(path, spec, result | spec | dict(reused_from=str(source)))


def execute(path, trace, manifest, info, b_name):
    server = Server(path, info["gpu"], 32180 + info["gpu"])
    io = Traffic(
        server,
        path,
        120,
        info["seconds"],
        max_workers=900,
        request_timeout=info["seconds"] + 300,
    )
    method = info["method"]
    plan = (
        oracle_schedule(manifest["stages"], b_name)
        if method == "per_stage_oracle"
        else []
    )
    initial = plan[0][1] if plan else CONFIGS[info["static_name"] or "default"]
    ctl = None
    if method in ("heuristic", "bandit", "ours", "policy_only"):
        (path / "agent.jsonl").touch()
        if method in ("ours", "policy_only"):
            system = (
                POLICY_SYSTEM
                if method == "policy_only"
                else OUTCOME_SYSTEM
                if info["no_whitebox"]
                else SYSTEM
            )
            agent = Agent(
                "gpt",
                info["model"],
                system=system,
                temperature=info["temperature"],
                on_call=lambda row: append(
                    path / "agent.jsonl", dict(t=io.now(), event="http", **row)
                ),
            )
            if not agent.api_key:
                raise ValueError("GPT API key is missing")
        else:
            agent = Heuristic() if method == "heuristic" else Bandit()
        ctl = Controller(
            io,
            agent,
            initial,
            path,
            entry=info["entry_window"],
            k=0 if info["no_history"] or method in ("heuristic", "bandit") else 5,
            policy_only=method == "policy_only",
            whitebox=not info["no_whitebox"],
            watchdog=not info["no_watchdog"],
            drift_gate=not info["no_drift_gate"],
        )
    try:
        server.start()
        ack = server.switch(initial)
        append(
            path / "events.jsonl",
            dict(event="initial", t=0, config=initial, response=ack),
        )
        io.start(trace)
        try:
            if ctl:
                ctl.run()
            else:
                current = initial
                for boundary, config in plan[1:]:
                    io.wait(boundary)
                    sent = io.now()
                    response = server.switch(config)
                    append(
                        path / "events.jsonl",
                        dict(
                            event="switch",
                            t=io.now(),
                            reason="oracle_boundary",
                            boundary=boundary,
                            sent=sent,
                            config=config,
                            changed=config != current,
                            response=response,
                        ),
                    )
                    current = config
                io.wait(io.seconds)
        except Horizon:
            pass
        except BaseException:
            io.stop.set()
            raise
        finally:
            io.finish()
        result = score_run(io, trace, info)
    except BaseException as exc:
        write(
            path / "failure.json",
            dict(
                error=repr(exc),
                completed=io.success,
                failed=io.failed,
                admitted=len(io.obs.admitted),
                finished=len(io.obs.finished),
                restarts=max(0, server.generation - 1),
            ),
        )
        raise
    finally:
        server.stop()
    seal(path, info, result)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--suite", choices=PINS, default="suite1_diurnal")
    p.add_argument("--static-name", choices=("hrrn", "spf", "spf32", "d64"))
    p.add_argument("--gpu", type=int, choices=(0, 1), required=True)
    p.add_argument("--root", type=Path)
    p.add_argument("--model", default="gpt-6.2-sol")
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--replicate", type=int, choices=(1, 2))
    p.add_argument("--reuse-default", type=Path)
    for name in ABLATIONS:
        p.add_argument("--" + name.replace("_", "-"), action="store_true")
    return p


def main():
    p = parser()
    a = p.parse_args()
    if a.replicate and (a.method != "ours" or any(getattr(a, k) for k in ABLATIONS)):
        p.error("replicates apply to the full system")
    if bool(a.static_name) != (a.method == "static_cfg"):
        p.error("static_cfg requires --static-name")
    if any(getattr(a, k) for k in ABLATIONS) and a.method != "ours":
        p.error("ablations apply to ours")
    if a.method == "per_stage_oracle" and a.suite != "suite1_diurnal":
        p.error("stage labels exist only for suite1_diurnal")
    if a.reuse_default and (
        a.method != "static_default" or a.suite != "suite1_diurnal"
    ):
        p.error("expected a Suite 1 default run")
    if a.root is None:
        a.root = DATA / (
            "suite1-v2" if a.suite == "suite1_diurnal" else "suite2-main-v1"
        )
    trace, m = frozen(a.suite)
    info = dict(
        suite=a.suite,
        method=a.method,
        model=a.model if a.method in ("policy_only", "ours") else None,
        static_name=a.static_name,
        temperature=a.temperature if a.method in ("policy_only", "ours") else None,
        replicate=a.replicate,
        gpu=a.gpu,
        trace_sha256=m["sha256"],
        seconds=int(m["seconds"]),
        runtime_sha256=runtime_digest(),
        planned=m["requests"],
        max_workers=900,
        slo_ms=120,
        entry_window=120,
        **{k: getattr(a, k) for k in ABLATIONS},
    )
    name = "-".join(
        k
        for k in [a.method, a.static_name, *[k for k in ABLATIONS if getattr(a, k)]]
        if k
    )
    if a.replicate:
        name += f"-r{a.replicate}"
    a.root.mkdir(parents=True, exist_ok=True)
    path = a.root / name
    with (
        (a.root / f".{name}.lock").open("w") as run_lock,
        (DATA / f".online-tuner-gpu{a.gpu}.lock").open("w") as gpu_lock,
    ):
        fcntl.flock(run_lock, fcntl.LOCK_EX)
        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
        if complete(path, info):
            print(f"Verified complete: {path}", flush=True)
            return
        require_space()
        b_name = (
            select_oracle_b(a.root, trace, a.gpu)
            if a.method == "per_stage_oracle"
            else None
        )
        archive(path)
        path.mkdir()
        (path / "trace.jsonl").symlink_to(trace)
        write(path / "run.json", info)
        if a.reuse_default:
            reuse_default(a.reuse_default, path, trace, info)
        else:
            execute(path, trace, m, info, b_name)
        print(f"Verified complete: {path}", flush=True)


if __name__ == "__main__":
    main()
