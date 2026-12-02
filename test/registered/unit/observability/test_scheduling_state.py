"""Scheduling state accounting using explicit event times; no model execution."""

import json
import unittest
from queue import Queue
from threading import Event
from unittest.mock import patch

from sglang.srt.observability.scheduling_state import (
    PolicySnapshot,
    SchedulingAgentCallback,
    SchedulingStateCollector,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestSchedulingStateCollector(unittest.TestCase):
    def collector(self, **kwargs):
        return SchedulingStateCollector(start_time=0, **kwargs)

    def test_input_length_and_cache_ratio_boundaries(self):
        collector = self.collector()
        expected = [[0] * 5 for _ in range(5)]
        for index, (tokens, row) in enumerate(
            (
                (1024, 0),
                (1025, 1),
                (4096, 1),
                (4097, 2),
                (8192, 2),
                (8193, 3),
                (16384, 3),
                (16385, 4),
            )
        ):
            rid = f"length-{index}"
            collector.record_arrival(rid, tokens, 0)
            collector.record_prefix_match(rid, 0, 0)
            expected[row][0] += 1
        for index, (matched, column) in enumerate(
            ((0, 0), (1, 1), (499, 1), (500, 2), (899, 2), (900, 3), (1000, 3))
        ):
            rid = f"ratio-{index}"
            collector.record_arrival(rid, 1000, 0)
            collector.record_prefix_match(rid, matched, 0)
            expected[0][column] += 1
        collector.record_arrival("unknown", 20000, 0)
        expected[4][4] += 1
        distribution = collector.advance_window(300)[0].request_distribution
        self.assertEqual(distribution.arrival_count, 16)
        self.assertEqual(distribution.counts, tuple(tuple(row) for row in expected))
        self.assertEqual(sum(map(sum, distribution.counts)), 16)
        self.assertEqual(distribution.cache_hit_labels[-1], "unknown")

    def test_ttft_mean_and_interpolated_percentiles(self):
        collector = self.collector()
        for index, length in enumerate((1024, 1025, 4096, 16385)):
            collector.record_arrival(str(index), length, 0)
        for index, seconds in enumerate((0.001, 0.002, 0.003, 0.100)):
            collector.record_first_token(str(index), seconds)
        snapshot = collector.advance_window(300)[0]
        self.assertEqual(snapshot.ttft.samples, 4)
        self.assertAlmostEqual(snapshot.ttft.mean_ms, 26.5)
        self.assertAlmostEqual(snapshot.ttft.p50_ms, 2.5)
        self.assertAlmostEqual(snapshot.ttft.p95_ms, 85.45)
        self.assertAlmostEqual(snapshot.ttft.p99_ms, 97.09)
        self.assertAlmostEqual(snapshot.ttft.max_ms, 100)
        buckets = snapshot.ttft_by_input_length
        self.assertEqual([b.samples for b in buckets], [1, 2, 0, 0, 1])
        self.assertEqual([b.p50_ms for b in buckets], [1, 2.5, None, None, 100])
        self.assertAlmostEqual(buckets[1].p95_ms, 2.95)
        self.assertAlmostEqual(buckets[1].p99_ms, 2.99)
        self.assertEqual(buckets[-1].p99_ms, buckets[-1].max_ms)
        self.assertEqual(snapshot.pending_first_token_requests, 0)
        self.assertIsNone(snapshot.oldest_pending_wait_ms)

    def test_single_zero_latency_sample(self):
        collector = self.collector()
        collector.record_arrival("r", 100, 1)
        collector.record_first_token("r", 1)
        ttft = collector.advance_window(300)[0].ttft
        self.assertEqual(ttft.samples, 1)
        self.assertEqual(
            (ttft.mean_ms, ttft.p95_ms, ttft.p99_ms, ttft.max_ms), (0, 0, 0, 0)
        )

    def test_empty_windows_and_pending_age_across_idle_windows(self):
        collector = self.collector()
        self.assertIsNone(collector.latest_snapshot())
        collector.record_arrival("r", 100, 10)
        snapshots = collector.advance_window(900)
        self.assertEqual(len(snapshots), 3)
        self.assertEqual(
            [s.request_distribution.arrival_count for s in snapshots], [1, 0, 0]
        )
        self.assertEqual(
            [s.oldest_pending_wait_ms for s in snapshots], [290000, 590000, 890000]
        )
        for snapshot in snapshots:
            self.assertEqual(snapshot.pending_first_token_requests, 1)
            self.assertEqual(snapshot.ttft.samples, 0)
            self.assertIsNone(snapshot.ttft.mean_ms)
            self.assertIsNone(snapshot.ttft.p95_ms)
            self.assertIsNone(snapshot.ttft.p99_ms)
            self.assertIsNone(snapshot.ttft.max_ms)

    def test_late_prefix_and_first_token_belong_to_different_windows(self):
        collector = self.collector()
        collector.record_arrival("r", 20000, 299)
        first = collector.advance_window(300)[0]
        collector.record_prefix_match("r", 18000, 301)
        collector.record_first_token("r", 305)
        collector.record_terminal("r", 306)
        second = collector.advance_window(600)[0]
        self.assertEqual(first.request_distribution.counts[4][4], 1)
        self.assertEqual(first.pending_first_token_requests, 1)
        self.assertEqual(first.oldest_pending_wait_ms, 1000)
        self.assertEqual(first.ttft.samples, 0)
        self.assertEqual(second.request_distribution.arrival_count, 0)
        self.assertEqual(sum(map(sum, second.request_distribution.counts)), 0)
        self.assertEqual(second.ttft.samples, 1)
        self.assertEqual(second.ttft.mean_ms, 6000)
        self.assertEqual(second.ttft_by_input_length[4], second.ttft)
        self.assertEqual(first.ttft_by_input_length[4].samples, 0)
        self.assertEqual(second.pending_first_token_requests, 0)
        self.assertEqual(first.request_distribution.counts[4][4], 1)

    def test_boundary_events_go_to_new_window(self):
        collector = self.collector()
        collector.record_arrival("old", 100, 299)
        collector.record_first_token("old", 300)
        first = collector.latest_snapshot()
        self.assertEqual(first.ttft.samples, 0)
        self.assertEqual(first.pending_first_token_requests, 1)
        collector.record_arrival("new", 2000, 300)
        second = collector.advance_window(600)[0]
        self.assertEqual(second.ttft.samples, 1)
        self.assertEqual(second.ttft.mean_ms, 1000)
        self.assertEqual(second.request_distribution.arrival_count, 1)
        self.assertEqual(second.request_distribution.counts[1][4], 1)
        self.assertEqual(second.pending_first_token_requests, 1)
        self.assertEqual(second.oldest_pending_wait_ms, 300000)

    def test_chunk_and_retraction_notifications_do_not_double_count(self):
        collector = self.collector()
        collector.record_arrival("r", 10000, 1)
        collector.record_prefix_match("r", 5000, 2)
        collector.record_prefix_match("r", 9000, 3)
        collector.record_arrival("r", 10000, 4)
        collector.record_first_token("r", 5)
        # A decode request can be retracted and prefilled again after its TTFT.
        collector.record_arrival("r", 10000, 6)
        collector.record_prefix_match("r", 0, 7)
        collector.record_first_token("r", 8)
        collector.record_terminal("r", 9)
        collector.record_terminal("r", 10)
        collector.record_first_token("r", 11)
        snapshot = collector.advance_window(300)[0]
        self.assertEqual(snapshot.request_distribution.arrival_count, 1)
        self.assertEqual(snapshot.request_distribution.counts[3][2], 1)
        self.assertEqual(snapshot.ttft.samples, 1)
        self.assertEqual(snapshot.ttft.mean_ms, 4000)

    def test_cancelled_requests_leave_pending_but_remain_in_arrivals(self):
        collector = self.collector()
        collector.record_arrival("cancelled", 100, 1)
        collector.record_arrival("pending", 100, 2)
        collector.record_terminal("cancelled", 3)
        collector.record_first_token("cancelled", 4)
        snapshot = collector.advance_window(300)[0]
        self.assertEqual(snapshot.request_distribution.arrival_count, 2)
        self.assertEqual(snapshot.request_distribution.counts[0][4], 2)
        self.assertEqual(snapshot.pending_first_token_requests, 1)
        self.assertEqual(snapshot.oldest_pending_wait_ms, 298000)
        self.assertEqual(snapshot.ttft.samples, 0)

    def test_prefill_only_contributes_work_without_a_first_token(self):
        collector = self.collector()
        collector.record_arrival("logprobs", 512, 1, expects_first_token=False)
        pending = collector.advance_window(300)[0]
        self.assertEqual(pending.request_distribution.arrival_count, 1)
        self.assertEqual(pending.pending_first_token_requests, 0)
        collector.record_first_token("logprobs", 301)
        collector.record_terminal("logprobs", 302)
        self.assertEqual(collector.advance_window(600)[0].ttft.samples, 0)

    def test_request_id_can_be_reused_after_terminal(self):
        collector = self.collector()
        collector.record_arrival("r", 100, 1)
        collector.record_first_token("r", 2)
        collector.record_terminal("r", 3)
        collector.record_arrival("r", 100, 4)
        collector.record_first_token("r", 6)
        snapshot = collector.advance_window(300)[0]
        self.assertEqual(snapshot.request_distribution.arrival_count, 2)
        self.assertEqual(snapshot.ttft.samples, 2)
        self.assertEqual(snapshot.ttft.mean_ms, 1500)

    def test_one_policy_per_window_and_retained_until_next_decision(self):
        collector = self.collector()
        spf = PolicySnapshot("spf", "v1", {}, source_ref="spf.py")
        hrrn = PolicySnapshot("hrrn", "v2", {"aging": 1}, code="def rank(): ...")
        collector.record_policy_change(spf, 0)
        collector.record_policy_change(hrrn, 300)
        first = collector.latest_snapshot()
        self.assertEqual(first.policy, spf)
        second = collector.advance_window(600)[0]
        self.assertEqual(second.policy, hrrn)
        third = collector.advance_window(900)[0]
        self.assertEqual(third.policy, hrrn)

    def test_policy_change_on_boundary_and_parameter_change(self):
        collector = self.collector()
        collector.record_policy_change(PolicySnapshot("spf", "v1", {}), 0)
        collector.record_policy_change(PolicySnapshot("hrrn", "v2", {"aging": 1}), 300)
        first = collector.latest_snapshot()
        collector.record_policy_change(PolicySnapshot("hrrn", "v2", {"aging": 2}), 600)
        second = collector.latest_snapshot()
        third = collector.advance_window(900)[0]
        self.assertEqual(first.policy.name, "spf")
        self.assertEqual(second.policy.parameters, {"aging": 1})
        self.assertEqual(third.policy.parameters, {"aging": 2})

    def test_exported_snapshots_and_parameters_are_detached(self):
        collector = self.collector()
        parameters = {"weights": [1, 2]}
        collector.record_policy_change(PolicySnapshot("custom", "hash", parameters), 0)
        parameters["weights"].append(3)
        snapshot = collector.advance_window(300)[0]
        self.assertEqual(snapshot.policy.parameters, {"weights": [1, 2]})
        exported = snapshot.to_dict()
        encoded = json.loads(json.dumps(exported, allow_nan=False))
        self.assertEqual(
            encoded["request_distribution"]["counts"], [[0] * 5 for _ in range(5)]
        )
        self.assertIsNone(encoded["ttft"]["p99_ms"])
        self.assertEqual(encoded["ttft_by_input_length"], [encoded["ttft"]] * 5)
        self.assertNotIn("output_budget", encoded["request_distribution"])
        self.assertNotIn("rps", encoded["request_distribution"])
        self.assertEqual(
            set(encoded),
            {
                "request_distribution",
                "ttft",
                "ttft_by_input_length",
                "pending_first_token_requests",
                "oldest_pending_wait_ms",
                "policy",
            },
        )
        exported["policy"]["parameters"]["weights"].append(4)
        snapshot.policy.parameters["weights"].append(5)
        latest = collector.latest_snapshot()
        latest.policy.parameters["weights"].append(6)
        second = collector.advance_window(600)[0]
        self.assertEqual(second.policy.parameters, {"weights": [1, 2]})

    def test_injected_clock_and_configurable_window(self):
        current = [100.0]
        collector = SchedulingStateCollector(window_seconds=5, clock=lambda: current[0])
        collector.record_arrival("r", 100)
        current[0] = 101
        collector.record_first_token("r")
        current[0] = 104.9
        self.assertEqual(collector.advance_window(), [])
        current[0] = 105
        snapshots = collector.advance_window()
        self.assertEqual(len(snapshots), 1)
        snapshot = snapshots[0]
        self.assertEqual(snapshot.ttft.mean_ms, 1000)

    def test_callback_receives_each_window_once_even_on_idle_ticks(self):
        windows = []
        clock = [0]
        collector = SchedulingStateCollector(
            clock=lambda: clock[0], on_window_closed=windows.append
        )
        collector.record_arrival("r", 1024, 299)
        collector.record_first_token("r", 300)
        clock[0] = 900
        collector.tick()
        collector.tick()
        self.assertEqual(
            [w.request_distribution.arrival_count for w in windows], [1, 0, 0]
        )
        self.assertEqual([w.ttft.samples for w in windows], [0, 1, 0])

    def test_manual_switch_keeps_all_observations_and_original_cadence(self):
        windows = []
        collector = self.collector(on_window_closed=windows.append)
        first, second = (PolicySnapshot(name, "v1", {}) for name in ("fcfs", "lof"))
        collector.record_policy_change(first, 0)
        collector.record_arrival("r", 10, 1)
        collector.record_policy_change(second, 150)
        collector.record_first_token("r", 160)
        collector.advance_window(600)
        self.assertEqual(len(windows), 2)
        self.assertIsNone(windows[0].policy)
        self.assertEqual(windows[0].request_distribution.arrival_count, 1)
        self.assertEqual(windows[0].ttft.samples, 1)
        self.assertEqual(windows[1].policy, second)

    def test_local_agent_runs_off_scheduler_thread_and_recovers_after_error(self):
        entered, release = Event(), Event()
        delivered = Queue()

        def agent(state):
            if state["request_distribution"]["arrival_count"] == 1:
                entered.set()
                release.wait(3)
                raise RuntimeError("callback failed")
            delivered.put(state)

        with patch("pkgutil.resolve_name", return_value=agent):
            callback = SchedulingAgentCallback("agent:on_window")
        try:
            collector = self.collector(on_window_closed=callback.submit)
            collector.record_arrival("a", 512, 1)
            with self.assertLogs(
                "sglang.srt.observability.scheduling_state", level="ERROR"
            ):
                collector.advance_window(300)
                self.assertTrue(entered.wait(3))
                collector.advance_window(600)
                release.set()
                self.assertEqual(
                    delivered.get(timeout=3)["request_distribution"]["arrival_count"], 0
                )
        finally:
            release.set()
            callback.close()

    def test_invalid_window_times_and_token_counts(self):
        for seconds in (0, -1, float("inf"), float("nan")):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                self.collector(window_seconds=seconds)
        collector = self.collector()
        with self.assertRaises(ValueError):
            collector.record_arrival("r", 0, 0)
        collector.record_arrival("r", 100, 10)
        for matched in (-1, 101):
            with self.subTest(matched=matched), self.assertRaises(ValueError):
                collector.record_prefix_match("r", matched, 10)
        for timestamp in (9, float("nan"), float("inf")):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                collector.advance_window(timestamp)
        collector.record_prefix_match("r", 100, 10)
        snapshot = collector.advance_window(300)[0]
        self.assertEqual(snapshot.request_distribution.counts[0][3], 1)


if __name__ == "__main__":
    unittest.main()
