"""Boundary and causal replay checks for the online scheduling shadow worker."""

import json
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.debug_utils.schedule_simulator.ttft import (
    Config,
    WorkloadRequest,
    simulate_window,
)
from sglang.srt.observability.scheduling_shadow import (
    SchedulingShadow,
    ShadowEvaluator,
    _run_worker,
)
from sglang.srt.observability.scheduling_state import (
    PolicySnapshot,
    SchedulingStateCollector,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSchedulingShadow(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        config = Path(self.folder.name) / "config.json"
        config.write_text("{}")
        self.queue = Queue()
        with patch("multiprocessing.get_context") as context:
            context.return_value.Queue.return_value = self.queue
            self.shadow = SchedulingShadow(str(config))
        self.now = 0
        self.collector = SchedulingStateCollector(
            start_time=0, clock=lambda: self.now, window_seconds=1, shadow=self.shadow
        )
        self.collector.record_policy_change(PolicySnapshot("fcfs", "test", {}), 0)

    def request(self, rid, now, budget):
        self.now = now
        req = SimpleNamespace(
            rid=rid,
            origin_input_ids=[7, 8, 9],
            output_ids_through_stop=[4],
            sampling_params=SimpleNamespace(max_new_tokens=budget),
            time_stats=SimpleNamespace(scheduler_recv_time=now),
        )
        self.collector.record_engine_arrival(req)
        return req

    def test_boundary_uses_only_known_output_and_isolates_proposer(self):
        req = self.request("reused", 0.98, 4)
        # The terminal event itself closes the first window.
        self.now = 1
        self.collector.record_engine_terminal(req)
        self.request("reused", 1, 2)
        self.collector.advance_window(2)
        proposer = Mock(return_value=["fcfs", "missing-policy"])
        evaluator = ShadowEvaluator(Config(1000, 2), proposer, 5)
        first = evaluator.evaluate(*self.queue.get_nowait())
        self.assertEqual(first["estimated_output_lengths"], 1)
        self.assertEqual(evaluator.history[0].output_length, 4)
        self.assertIsNone(evaluator.history[0].output_ids)
        self.assertEqual(
            first["decision"]["candidates"]["missing-policy"]["reason"],
            "simulation_failed",
        )
        self.assertEqual(first["decision"]["selected_policy"], "fcfs")
        payload = proposer.call_args.args[0]
        self.assertEqual(
            set(payload), {"observed", "simulated_references", "objective"}
        )
        self.assertEqual(set(payload["simulated_references"]), {"fcfs"})
        for name in ("input_ids", "output_ids", "reused", "window_start_ms"):
            self.assertNotIn(name, json.dumps(payload))
        second = evaluator.evaluate(*self.queue.get_nowait())
        self.assertEqual(second["estimated_output_lengths"], 1)
        self.assertEqual(evaluator.history[0].output_length, 1)
        self.assertEqual(list(evaluator.history[0].output_ids), [4])
        self.assertEqual(evaluator.history[1].output_length, 2)
        self.assertEqual(second["simulated"]["fcfs"]["ttft"]["samples"], 1)

    def test_out_of_band_switch_is_retained_in_history(self):
        # FCFS takes the long prompt first. At t=1 its forward is still
        # running. LOF assigns the next slot to a 3-output request, delaying
        # the held-out request even after SPF becomes active at t=11.
        trace = [
            WorkloadRequest("blocker", 0, [1] * 10, 1),
            WorkloadRequest("short", 0.5, [2], 1),
            WorkloadRequest("long", 0.5, [3] * 4, 3),
            WorkloadRequest("probe", 11, [4], 1),
        ]
        config = Config(1000, 10, max_running=1)
        changed = simulate_window(
            trace, "shortest-prefill-first", config, start_ms=11, history_switches=[(1, "lof")]
        )
        original = simulate_window(trace, "shortest-prefill-first", config, start_ms=11)
        self.assertEqual(original["probe"].first_token_ms, 12)
        self.assertEqual(changed["probe"].first_token_ms, 36)
        for policy in ("uniboost", "uniboost-ada"):
            rows = simulate_window(
                trace,
                policy,
                config,
                start_ms=11,
                history_policy=policy,
                history_switches=[(1, "fcfs")],
            )
            self.assertIsNotNone(rows["probe"].first_token_ms)

    def test_worker_recovers_from_proposer_error_and_logs_empty_window(self):
        for i in range(2):
            req = self.request(str(i), i + 0.1, 1)
            self.collector.record_engine_terminal(req)
            self.collector.advance_window(i + 1)
        self.collector.advance_window(3)
        self.queue.put(None)
        result = Path(self.folder.name) / "shadow.jsonl"
        settings = {
            "proposer": "unused",
            "result_path": str(result),
            "timing_profile": "qwen3-0.6b-rtx3090ti",
        }
        with patch(
            "sglang.srt.observability.scheduling_shadow.resolve_name",
            return_value=Mock(side_effect=[RuntimeError("bad proposal"), []]),
        ):
            with self.assertLogs("sglang.srt.observability.scheduling_shadow", "ERROR"):
                _run_worker(self.queue, settings, {})
        error, keep, empty = map(json.loads, result.read_text().splitlines())
        self.assertIn("bad proposal", error["error"])
        self.assertEqual(keep["decision"]["selected_policy"], "fcfs")
        self.assertEqual(keep["decision"]["candidates"], {})
        self.assertEqual(empty["reason"], "empty_window")
        self.assertEqual(
            [r["window_start_ms"] for r in (error, keep, empty)], [0, 1000, 2000]
        )
        self.assertGreaterEqual(keep["evaluation_s"], 0)
