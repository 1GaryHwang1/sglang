"""Calibrate a TTFT trace, then run one baseline trial per policy on one GPU.

Run in the validated benchmark container, with baseline Python on PYTHONPATH.
The output directory must be new except for the experiment plan and tools.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.request

import psutil

from build_ttft_trace import build
from summarize_ttft_benchmark import summarize


POLICIES = ["fcfs", "lpm", "lof", "shortest-prefill-first", "hrrn", "uniboost-ada"]
TOOLS = Path(__file__).resolve().parent


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def host_memory_stats():
    vmstat = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    return {
        "host_oom_kills": int(vmstat["oom_kill"]),
        "host_available_bytes": psutil.virtual_memory().available,
        "host_swap_used_bytes": psutil.swap_memory().used,
    }


def stop(process):
    try:
        children = psutil.Process(process.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
    for child in children:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(children, timeout=5)


class Suite:
    def __init__(self, args):
        import pynvml

        self.args = args
        self.root = args.output_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = {"status": "starting", "current_policy": None, "phase": "setup", "runs": []}
        self.done = threading.Event()
        self.nvml = pynvml
        pynvml.nvmlInit()
        self.gpu = pynvml.nvmlDeviceGetHandleByUUID(args.gpu_uuid)

    def emit(self, event, **fields):
        record = {"event": event, "time_utc": datetime.now(timezone.utc).isoformat(), **fields}
        self.state["last_event"] = record
        write_json(self.root / "suite-status.json", self.state)
        with (self.root / "progress.jsonl").open("a") as output:
            output.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    def monitor(self):
        nvml = self.nvml
        with (self.root / "gpu-samples.jsonl").open("a") as output:
            while not self.done.is_set():
                flags = nvml.nvmlDeviceGetCurrentClocksThrottleReasons(self.gpu)
                row = {
                    "time_utc": datetime.now(timezone.utc).isoformat(),
                    "policy": self.state["current_policy"], "phase": self.state["phase"],
                    "physical_gpu": self.args.physical_gpu, "gpu_uuid": self.args.gpu_uuid,
                    "temperature": nvml.nvmlDeviceGetTemperature(self.gpu, nvml.NVML_TEMPERATURE_GPU),
                    "sm_clock": nvml.nvmlDeviceGetClockInfo(self.gpu, nvml.NVML_CLOCK_SM),
                    "thermal_slowdown": bool(flags & (nvml.nvmlClocksThrottleReasonSwThermalSlowdown | nvml.nvmlClocksThrottleReasonHwThermalSlowdown)),
                    **host_memory_stats(),
                }
                output.write(json.dumps(row) + "\n")
                output.flush()
                self.done.wait(5)

    def get(self, path, timeout=10):
        with urllib.request.urlopen(self.args.base_url + path, timeout=timeout) as response:
            return json.load(response)

    def launch(self, policy):
        self.state["phase"] = "cooldown"
        deadline = time.monotonic() + 180
        while self.nvml.nvmlDeviceGetTemperature(self.gpu, self.nvml.NVML_TEMPERATURE_GPU) > 55:
            if time.monotonic() >= deadline:
                raise RuntimeError("GPU did not cool to 55 C; leaving experiment stopped")
            time.sleep(5)
        command = [
            sys.executable, "-m", "sglang.launch_server", "--model-path", str(self.args.model),
            "--host", "0.0.0.0", "--port", "30000", "--schedule-policy", "uniboost" if policy == "uniboost-ada" else policy,
            "--mem-fraction-static", "0.704", "--max-total-tokens", "131072",
            "--chunked-prefill-size", "4096", "--max-prefill-tokens", "16384",
            "--enable-metrics", "--load-snapshot-publish-interval", "1", "--random-seed", "42",
        ]
        if policy == "uniboost-ada":
            command += ["--uniboost-gamma", "10", "--enable-uniboost-gamma-ada"]
        label = self.state["current_policy"]
        write_json(self.root / f"{label}-command.json", command)
        self.state["phase"] = "server_starting"
        log = (self.root / f"{label}-server.log").open("w")
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + 360
        try:
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited at startup: {server.returncode}")
                try:
                    info = self.get("/server_info")
                    assert not info["disable_overlap_schedule"]
                    assert not info["disable_cuda_graph"]
                    assert info["cuda_graph_config"]["decode"]["backend"] == "full"
                    assert info["max_total_tokens"] == 131072
                    expected = "uniboost" if policy == "uniboost-ada" else policy
                    assert len(info["internal_states"]) == 1
                    assert info["internal_states"][0]["schedule_policy"] == expected
                    if policy == "uniboost-ada":
                        assert info["enable_uniboost_gamma_ada"]
                    with urllib.request.urlopen(self.args.base_url + "/health_generate", timeout=30) as response:
                        assert response.status == 200
                    return server, log
                except (OSError, TimeoutError):
                    time.sleep(1)
            raise TimeoutError("Server did not become ready")
        except BaseException:
            stop(server)
            log.close()
            raise

    def replay(self, policy, trace, destination, server):
        label = self.state["current_policy"]
        command = [
            sys.executable, str(TOOLS / "run_trace_benchmark.py"), "--policy", policy,
            "--model", str(self.args.model), "--base-url", self.args.base_url,
            "--trace", str(trace), "--trace-format", "token-ids", "--slowdown-factor", "1",
            "--window-seconds", str(self.args.phase_seconds), "--load-sample-interval", "1",
            "--output-dir", str(destination),
        ]
        self.emit("replay_started", policy=label)
        with (self.root / f"{label}-client.log").open("w") as log:
            client = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 1800
            last_progress = time.monotonic()
            last_count, next_report = 0, time.monotonic() + 30
            try:
                while client.poll() is None:
                    if server.poll() is not None:
                        raise RuntimeError(f"Server exited during replay: {server.returncode}")
                    records = destination / "requests.jsonl"
                    count = sum(1 for _ in records.open()) if records.exists() else 0
                    if count != last_count:
                        last_count, last_progress = count, time.monotonic()
                    if time.monotonic() - last_progress > 180:
                        raise TimeoutError(f"No request completions for 180 seconds at {count} records")
                    if time.monotonic() > deadline:
                        raise TimeoutError("Replay exceeded 1800 seconds")
                    if time.monotonic() >= next_report:
                        self.emit("replay_progress", policy=label, recorded_requests=count)
                        next_report = time.monotonic() + 30
                    time.sleep(2)
                if client.returncode != 0:
                    raise RuntimeError(f"Client failed: {client.returncode}")
                metadata = json.loads((destination / "run.json").read_text())
                assert metadata["status"] == "complete"
                return metadata
            finally:
                stop(client)

    def run(self, policy, trace, destination, calibration=False):
        self.state["current_policy"] = "calibration-fcfs" if calibration else policy
        self.emit("policy_preparing", policy=self.state["current_policy"])
        server = log = None
        oom_before = None
        try:
            server, log = self.launch(policy)
            oom_before = host_memory_stats()["host_oom_kills"]
            self.state["phase"] = "calibration" if calibration else "replay"
            metadata = self.replay(policy, trace, destination, server)
            result = {"policy": self.state["current_policy"], "status": "complete", "successful_requests": metadata["successful_requests"]}
        except Exception as error:
            result = {"policy": self.state["current_policy"], "status": "failed", "reason": str(error)}
            path = destination / "run.json"
            if path.exists():
                metadata = json.loads(path.read_text())
                metadata.update(status="incomplete", error=str(error))
                write_json(path, metadata)
        finally:
            if server is not None:
                stop(server)
            if log is not None:
                log.close()
        if oom_before is not None:
            oom_delta = host_memory_stats()["host_oom_kills"] - oom_before
            result.update(host_oom_kills=oom_delta, quality_status="host_oom" if oom_delta else "clean")
            path = destination / "run.json"
            if path.exists():
                metadata = json.loads(path.read_text())
                metadata.update(host_oom_kills=oom_delta, quality_status=result["quality_status"])
                write_json(path, metadata)
        self.state["runs"].append(result)
        self.emit("policy_finished", **result)
        if calibration and (result["status"] != "complete" or result.get("quality_status") != "clean"):
            raise RuntimeError("Calibration failed; comparison not started")
        return result

    def main(self):
        import sglang

        assert str(self.args.engine_source.resolve()) in str(Path(sglang.__file__).resolve())
        plan = json.loads((self.root / "experiment-plan.json").read_text())
        for name, expected in plan["source_hashes"].items():
            assert hashlib.sha256((self.args.engine_source.parent / name).read_bytes()).hexdigest() == expected, name
        self.state["status"] = "running"
        self.emit("suite_starting", policies=POLICIES, physical_gpu=self.args.physical_gpu)
        monitor = threading.Thread(target=self.monitor, daemon=True)
        monitor.start()
        try:
            build(self.args.model, self.root / "calibration-trace", 1, self.args.phase_seconds, calibration_requests=240)
            self.run("fcfs", self.root / "calibration-trace/trace.jsonl", self.root / "calibration/fcfs", calibration=True)
            metadata = json.loads((self.root / "calibration/fcfs/run.json").read_text())
            reference_rps = metadata["successful_requests"] / metadata["last_request_finish_s"]
            write_json(self.root / "calibration.json", {"reference_rps": reference_rps, "successful_requests": metadata["successful_requests"], "duration_s": metadata["last_request_finish_s"]})
            build(self.args.model, self.root / "workload", reference_rps, self.args.phase_seconds)
            self.emit("trace_ready", reference_rps=reference_rps)
            for policy in POLICIES:
                self.run(policy, self.root / "workload/trace.jsonl", self.root / "runs" / policy)
                summarize(self.root / "runs", self.root / "comparison", self.root / "workload/manifest.json", self.root / "gpu-samples.jsonl")
            self.state["status"] = "complete" if all(r["status"] == "complete" for r in self.state["runs"]) else "complete_with_failures"
            if self.state["status"] == "complete" and any(r.get("quality_status") == "host_oom" for r in self.state["runs"]):
                self.state["status"] = "complete_with_quality_warnings"
            self.state["phase"] = "finished"
            self.emit("suite_finished")
        except BaseException as error:
            self.state.update(status="failed", phase="finished")
            self.emit("suite_failed", reason=str(error))
            raise
        finally:
            self.done.set()
            monitor.join(timeout=10)
            self.nvml.nvmlShutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/models/Qwen3-0.6B"))
    parser.add_argument("--engine-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/experiment"))
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--physical-gpu", type=int, default=0)
    parser.add_argument("--phase-seconds", type=float, default=120)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    args = parser.parse_args()
    if args.phase_seconds <= 0:
        parser.error("--phase-seconds must be positive")
    Suite(args).main()


if __name__ == "__main__":
    main()
