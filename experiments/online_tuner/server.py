"""Own the dedicated single-GPU container from an external process."""

import json
from pathlib import Path
import subprocess
import threading
import time
import urllib.request

REPO = Path(__file__).resolve().parents[2]
IMAGE = "sglang-baseline-trace-env:57f3402f19-validated"
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Server:
    def __init__(self, root, gpu, port):
        self.root = root.resolve()
        self.name = f"online-tuner-{self.root.name[-12:].lower()}-{port}"
        self.url = f"http://127.0.0.1:{port}"
        self.port = port
        self.gpu = str(gpu)
        self.cid = None
        self.generation = 0
        self.ready = threading.Event()
        self.log_reader = None
        self.on_fault = None
        self.limits = dict(
            chunked_prefill_size=8192,
            max_prefill_tokens=16384,
            max_running_requests=2048,
        )

    def http(self, path, body=None, timeout=10):
        req = urllib.request.Request(
            self.url + path,
            None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        return LOCAL.open(req, timeout=timeout)

    def call(self, path, data=None, timeout=10):
        with self.http(path, data, timeout) as res:
            return json.load(res)

    def start(self):
        self.generation += 1
        cmd = [
            "docker",
            "run",
            "-d",
            "--name",
            self.name,
            "--gpus",
            f"device={self.gpu}",
            "--shm-size",
            "8g",
            "-p",
            f"127.0.0.1:{self.port}:30000",
            "-v",
            f"{REPO}:/repo:ro",
            "-v",
            f"{self.root}:/data",
            "-v",
            "/home/hrx/huggingface/Qwen3-0.6B:/models/Qwen3-0.6B:ro",
            "-e",
            "PYTHONPATH=/repo/python",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "SGLANG_RUST_BUILD_MODE=never",
            "-e",
            "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python",
            "-e",
            "TUNER_LIFECYCLE=/data/lifecycle.tsv",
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
            "--max-total-tokens",
            "65536",
            "--mem-fraction-static",
            "0.704",
            "--chunked-prefill-size",
            "8192",
            "--max-prefill-tokens",
            "16384",
            "--max-running-requests",
            "2048",
            "--enable-mixed-chunk",
            "--radix-eviction-policy",
            "lru",
        ]
        (self.root / f"launch-{self.generation}.json").write_text(
            json.dumps(cmd, indent=2)
        )
        self.cid = subprocess.check_output(cmd, text=True).strip()
        until = time.monotonic() + 300
        while time.monotonic() < until:
            try:
                info = self.call("/server_info", timeout=3)
                break
            except OSError:
                if not self.alive():
                    raise RuntimeError("scheduler exited on startup")
                time.sleep(1)
        else:
            raise TimeoutError("scheduler startup")
        (self.root / f"server-{self.generation}.json").write_text(
            json.dumps(info, indent=2)
        )
        self.limits["max_running_requests"] = min(
            2048, info["internal_states"][0]["effective_max_running_requests_per_dp"]
        )
        for size in (128, 1024, 8192):
            out = self.call(
                "/generate",
                dict(
                    input_ids=[400] * size,
                    sampling_params=dict(
                        max_new_tokens=8, ignore_eos=True, temperature=0
                    ),
                ),
                timeout=60,
            )
            assert out["meta_info"]["completion_tokens"] == 8
        with self.http("/flush_cache", {}) as res:
            if b"false" in res.read().lower():
                raise RuntimeError("cache flush failed")
        reg = self.call(
            "/schedule_policy_register",
            dict(
                policy_name="tuner_observer",
                rank_fn_name="rank",
                register_path="/repo/experiments/online_tuner/engine_observer.py",
            ),
        )
        if not reg["success"]:
            raise RuntimeError(reg)

    def switch(self, c):
        data = dict(c)
        policy = data.pop("schedule_policy")
        data["new_schedule_policy"] = (
            "shortest-prefill-first" if policy == "spf" else policy
        )
        result = self.call("/schedule_policy_switch", data, timeout=15)
        if not result["success"] or result["new_config"] != data:
            raise RuntimeError(result)
        return result

    def alive(self):
        return (
            self.cid
            and subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}}", self.cid],
                capture_output=True,
                text=True,
            ).stdout.strip()
            == "true"
        )

    def watch(self, on_fault):
        self.on_fault = on_fault
        reader = subprocess.Popen(
            ["docker", "logs", "--tail", "0", "--follow", self.cid],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.log_reader = reader

        def monitor():
            with reader.stdout as lines:
                for line in lines:
                    if self.log_reader is not reader:
                        return
                    if any(
                        s in line
                        for s in (
                            "Scheduler hit an exception",
                            "Out of memory even after retracting",
                            "CUDA out of memory",
                            "Failed to allocate memory for",
                        )
                    ):
                        on_fault(line.strip())
                if self.log_reader is reader and not self.alive():
                    on_fault("scheduler container exited")

        threading.Thread(target=monitor, daemon=True).start()
        self.ready.set()

    def stop(self):
        if not self.cid:
            return
        self.ready.clear()
        if self.log_reader:
            reader, self.log_reader = self.log_reader, None
            reader.terminate()
            reader.wait(timeout=5)
        with (self.root / f"server-{self.generation}.log").open("w") as f:
            subprocess.run(
                ["docker", "logs", self.cid], stdout=f, stderr=subprocess.STDOUT
            )
        subprocess.run(
            ["docker", "rm", "-f", self.cid], check=True, stdout=subprocess.DEVNULL
        )
        self.cid = None

    def restart(self, c):
        self.stop()
        self.start()
        self.switch(c)
        if self.on_fault:
            self.watch(self.on_fault)
