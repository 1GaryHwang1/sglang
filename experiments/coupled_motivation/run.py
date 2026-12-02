"""One static CLI configuration per fresh container, pinned to the regime's GPU."""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from traces import GPU, sha, write

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
IMAGE = "sglang-baseline-trace-env:57f3402f19-validated"
DEFAULT = dict(
    policy="fcfs",
    chunk=4096,
    prefill=16384,
    running=0,
    conservative=1.0,
    eviction="lru",
    mixed=True,
)


def run(root, trace, folder, kv, config, *, engine_repo=REPO, reference_settings=None):
    info = json.loads(trace.with_suffix(".json").read_text())
    gpu = GPU[info["regime"]]
    assert info["sha256"] == sha(trace)
    frozen = root / "frozen.json"
    if frozen.exists():
        f = json.loads(frozen.read_text())
        assert f["kv"] == kv and f["traces"][info["regime"]]["sha256"] == info["sha256"]
    folder.mkdir(parents=True, exist_ok=False)
    port = 31680 + gpu
    name = f"coupled-{root.name[-6:]}-{gpu}"
    base = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--gpus",
        f"device={gpu}",
        "--shm-size",
        "8g",
        "-p",
        f"127.0.0.1:{port}:30000",
        "-v",
        f"{engine_repo}:/repo:ro",
        "-v",
        "/home/hrx/huggingface/Qwen3-0.6B:/models/Qwen3-0.6B:ro",
        "-v",
        f"{root}:/data",
        "-e",
        "PYTHONPATH=/repo/python",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "SGLANG_RUST_BUILD_MODE=never",
        "-e",
        "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python",
        IMAGE,
        "python",
        "-m",
        "sglang.launch_server",
        "--model-path",
        "/models/Qwen3-0.6B",
        "--host",
        "0.0.0.0",
        "--port",
        "30000",
        "--random-seed",
        "42",
        "--enable-metrics",
        "--load-snapshot-publish-interval",
        "1",
        "--mem-fraction-static",
        "0.704",
        "--max-total-tokens",
        str(kv),
        "--schedule-policy",
        config["policy"],
        "--chunked-prefill-size",
        str(config["chunk"]),
        "--max-prefill-tokens",
        str(config["prefill"]),
        "--schedule-conservativeness",
        str(config["conservative"]),
        "--radix-eviction-policy",
        config["eviction"],
    ]
    if config["running"]:
        base.extend(["--max-running-requests", str(config["running"])])
    if config["mixed"]:
        base.append("--enable-mixed-chunk")
    replay = "/repo/experiments/coupled_motivation/replay.py"
    if engine_repo != REPO:
        base[base.index(IMAGE):base.index(IMAGE)] = ["-v", f"{HERE}:/benchmark:ro"]
        replay = "/benchmark/replay.py"
    record = dict(
        trace=info,
        config=config,
        kv=kv,
        gpu=gpu,
        argv=base,
        commit=subprocess.check_output(
            ["git", "-C", str(engine_repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        started=time.time(),
    )
    write(folder / "launch.json", record)
    cid = subprocess.check_output(base, text=True).strip()
    try:
        until = time.monotonic() + 300
        while time.monotonic() < until:
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/server_info", timeout=3
                ) as r:
                    server = json.load(r)
                break
            except (OSError, ValueError):
                if (
                    subprocess.check_output(
                        ["docker", "inspect", "-f", "{{.State.Running}}", cid],
                        text=True,
                    ).strip()
                    != "true"
                ):
                    raise RuntimeError("Server exited on startup")
                time.sleep(2)
        else:
            raise TimeoutError("Server startup")
        write(folder / "server_info.json", server)
        state = server["internal_states"][0]
        assert state["schedule_policy"] == config["policy"]
        for key, val in dict(
            enable_mixed_chunk=config["mixed"],
            chunked_prefill_size=config["chunk"],
            max_prefill_tokens=config["prefill"],
            disable_overlap_schedule=False,
            disable_cuda_graph=False,
            schedule_conservativeness=config["conservative"],
            radix_eviction_policy=config["eviction"],
            max_total_tokens=kv,
            random_seed=42,
        ).items():
            if server.get(key) != val:
                raise ValueError(f"Server setting {key}: {server.get(key)} vs {val}")
        if config["running"]:
            assert state["effective_max_running_requests_per_dp"] == config["running"]
        if reference_settings is not None:
            for key in ("enable_metrics", "load_snapshot_publish_interval",
                        "mem_fraction_static", "page_size", "attention_backend"):
                if server[key] != reference_settings[key]:
                    raise ValueError(f"Reference setting {key}: {server[key]} vs {reference_settings[key]}")
            cap = "effective_max_running_requests_per_dp"
            if state[cap] != reference_settings["internal_states"][0][cap]:
                raise ValueError(f"Effective running cap differs: {state[cap]}")
        client = [
            "docker",
            "exec",
            "-u",
            f"{os.getuid()}:{os.getgid()}",
            cid,
            "python",
            replay,
            "/data/" + str(trace.relative_to(root)),
            "/data/" + str(folder.relative_to(root)),
        ]
        with (folder / "client.log").open("w") as f:
            subprocess.run(
                client, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=1050
            )
    except BaseException as exc:
        write(folder / "failure.json", dict(error=repr(exc)))
        raise
    finally:
        with (folder / "server.log").open("w") as f:
            subprocess.run(["docker", "logs", cid], stdout=f, stderr=subprocess.STDOUT)
        subprocess.run(
            ["docker", "rm", "-f", cid], stdout=subprocess.DEVNULL, check=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("trace")
    p.add_argument("folder")
    p.add_argument("--kv", type=int, default=65536)
    p.add_argument("--config", type=json.loads, default={})
    a = p.parse_args()
    run(
        a.root, a.root / "traces" / a.trace, a.root / a.folder, a.kv, DEFAULT | a.config
    )
