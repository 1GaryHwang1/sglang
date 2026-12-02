"""Logical-time and KV-accounting checks with hand-computable traces."""

import unittest
from dataclasses import replace

from sglang.srt.debug_utils.schedule_simulator.policy_selection import select_window_policy
from sglang.srt.debug_utils.schedule_simulator.ttft import (
    TIMING_PROFILES,
    Config,
    ContextDecodeTiming,
    WorkloadRequest,
    WindowComparison,
    WindowPolicyMetrics,
    compare_window,
    simulate,
    simulate_window,
)
from sglang.srt.observability.scheduling_state import TTFTStats
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

CONFIG = Config(
    prefill_tokens_per_second=1000,
    decode_batch_ms=10,
    kv_capacity=256,
    prefill_budget=128,
    max_running=1,
)


class TestTTFTSimulation(unittest.TestCase):
    def test_first_token_and_serial_admission(self):
        requests = [
            WorkloadRequest("a", 0, [1] * 100, 3),
            WorkloadRequest("b", 0, [2] * 20, 1),
        ]
        result = simulate(requests, "fcfs", CONFIG)
        self.assertEqual(result.requests["a"].first_token_ms, 100)
        self.assertEqual(result.requests["a"].finished_ms, 120)
        self.assertEqual(result.requests["b"].first_token_ms, 140)
        self.assertEqual(result.summary()["ttft"]["mean_ms"], 120)
        self.assertEqual(result.summary()["ttft"]["p50_ms"], 120)

    def test_shared_batch_cannot_reuse_its_own_output(self):
        trace = [
            WorkloadRequest(rid, ts, [1] * 8, 1)
            for rid, ts in (("a", 0), ("b", 0), ("c", 16))
        ]
        result = simulate(trace, "fcfs", replace(CONFIG, max_running=2, kv_capacity=16))
        self.assertEqual([r.cached_tokens for r in result.requests.values()], [0, 0, 7])
        self.assertEqual(
            [r.first_token_ms for r in result.requests.values()], [16, 16, 17]
        )
        self.assertEqual(result.evicted_tokens, 0)

    def test_execution_order_changes_hits_only_under_pressure(self):
        prefix = list(range(8))
        trace = [
            WorkloadRequest("a1", 0, prefix + [8], 1, max_new_tokens=3),
            WorkloadRequest("b", 0, [90] * 9, 1),
            WorkloadRequest("a2", 0, prefix + [9], 1, max_new_tokens=2),
        ]
        for capacity, expected in ((40, [8, 8]), (12, [0, 8])):
            with self.subTest(capacity=capacity):
                results = [
                    simulate(trace, policy, replace(CONFIG, kv_capacity=capacity))
                    for policy in ("fcfs", "lof")
                ]
                self.assertEqual(
                    [r.requests["a2"].cached_tokens for r in results], expected
                )
                self.assertEqual(
                    [r.evicted_tokens > 0 for r in results], [capacity == 12] * 2
                )

    def test_decode_kv_and_live_prefix_protection(self):
        trace = [
            WorkloadRequest("a", 0, [1] * 4, 3),
            WorkloadRequest("b", 1, [2] * 4, 1),
        ]
        result = simulate(trace, "fcfs", replace(CONFIG, kv_capacity=6, max_running=2))
        self.assertEqual(result.requests["a"].finished_ms, 24)
        self.assertEqual(result.requests["b"].first_token_ms, 28)
        self.assertGreaterEqual(result.evicted_tokens, 4)

    def test_decode_batch_advances_together(self):
        trace = [
            WorkloadRequest("a", 0, [1], 3),
            WorkloadRequest("b", 0, [2], 3),
            WorkloadRequest("c", 5, [3], 1),
        ]
        sizes = []

        def batch_ms(n):
            sizes.append(n)
            return 10 * n

        result = simulate(
            trace, "fcfs", replace(CONFIG, max_running=2, decode_batch_ms=batch_ms)
        )
        self.assertEqual(sizes, [2, 2])
        self.assertEqual(result.requests["c"].first_token_ms, 43)

    def test_calibrated_timing_tracks_shrinking_decode_batch(self):
        trace = [
            WorkloadRequest("a", 0, [1] * 128, 2),
            WorkloadRequest("b", 0, [2] * 64, 3),
        ]
        result = simulate(trace, "fcfs", TIMING_PROFILES["qwen3-0.6b-rtx3090ti"])
        a, b = result.requests.values()
        self.assertAlmostEqual(a.first_token_ms, 192 * 1000 / 20006.934, places=5)
        self.assertEqual(a.first_token_ms, b.first_token_ms)
        self.assertAlmostEqual(a.finished_ms - a.first_token_ms, 6.215038, places=5)
        self.assertAlmostEqual(b.finished_ms - a.finished_ms, 5.815856, places=5)

    def test_prefill_attention_counts_prefix_and_continuing_chunk_per_row(self):
        batches = []

        def cost(tokens, pairs):
            batches.append((tokens, pairs))
            return pairs

        trace = [
            WorkloadRequest("a", 0, [1] * 7, 1),
            WorkloadRequest("b", 0, [2] * 3, 1),
        ]
        config = replace(CONFIG, prefill_budget=4, max_running=2, prefill_batch_ms=cost)
        result = simulate(trace, "fcfs", config, warm_prefixes=[[1, 1]])
        self.assertEqual(batches, [(4, 18), (4, 13)])
        self.assertEqual(result.requests["a"].first_token_ms, 31)
        self.assertEqual(result.requests["b"].first_token_ms, 31)

    def test_decode_context_includes_cached_prefix_and_generated_tokens(self):
        trace = [
            WorkloadRequest("a", 0, [1] * 4, 2),
            WorkloadRequest("b", 0, [2] * 7, 3),
        ]
        cost = ContextDecodeTiming(base_ms=1, per_request_ms=2, per_context_token_ms=1)
        config = replace(CONFIG, max_running=2, decode_batch_ms=cost)
        result = simulate(trace, "fcfs", config, warm_prefixes=[[2] * 6])
        a, b = result.requests["a"], result.requests["b"]
        self.assertEqual(b.cached_tokens, 6)
        self.assertEqual(b.first_token_ms, 5)
        self.assertEqual(a.finished_ms - b.first_token_ms, 18)  # contexts 5 and 8
        self.assertEqual(b.finished_ms - a.finished_ms, 12)  # context 9

    def test_custom_rank_observes_current_cache_and_running_requests(self):
        seen = []

        def rank(waiting_queue, engine_view):
            seen.append(
                (
                    engine_view.kv_free_tokens,
                    tuple(req.rid for req in engine_view.running_reqs),
                )
            )
            waiting_queue.sort(key=lambda req: -len(req.origin_input_ids))

        trace = [WorkloadRequest("a", 0, [1] * 5, 2), WorkloadRequest("b", 2, [2], 1)]
        result = simulate(trace, "probe", replace(CONFIG, max_running=2), rank_fn=rank)
        self.assertEqual(seen, [(256, ()), (251, ("a",))])
        self.assertEqual(result.requests["b"].first_token_ms, 6)

    def test_uniboost_refit_changes_admission_after_256_completions(self):
        # Identical E2E samples raise gamma from 10 to 67. The older long
        # prompt then outranks the short prompt that arrived 100 ms later.
        warmup = [WorkloadRequest(str(i), 2 * i, [i], 1) for i in range(256)]
        trace = warmup + [
            WorkloadRequest("blocker", 600, [300] * 1000, 1),
            WorkloadRequest("old", 800, [400] * 1000, 1),
            WorkloadRequest("short", 900, [500], 1),
        ]
        config = replace(CONFIG, kv_capacity=2048, prefill_budget=2048)
        for policy, first in (("uniboost", "short"), ("uniboost-ada", "old")):
            with self.subTest(policy=policy):
                requests = simulate(trace, policy, config).requests
                pair = [requests["old"], requests["short"]]
                self.assertEqual(min(pair, key=lambda r: r.first_token_ms).rid, first)

    def test_uniboost_reserves_chunk_budget_by_score(self):
        trace = [
            WorkloadRequest("long", 0, list(range(12)), 1),
            WorkloadRequest("short", 2, [0, 1, 99], 1),
        ]
        config = replace(CONFIG, prefill_budget=4, max_running=2)
        result = simulate(trace, "uniboost-ada", config)
        self.assertEqual(result.requests["short"].first_token_ms, 8)
        self.assertEqual(result.requests["short"].cached_tokens, 2)

    def test_completed_chunk_visible_and_spf_shares_budget(self):
        trace = [
            WorkloadRequest("long", 0, list(range(12)), 1),
            WorkloadRequest("short", 2, [0, 1, 99], 1),
        ]
        config = replace(CONFIG, prefill_budget=4, max_running=2)
        result = simulate(trace, "shortest-prefill-first", config)
        self.assertEqual(result.requests["short"].cached_tokens, 2)
        self.assertEqual(result.requests["short"].first_token_ms, 8)
        self.assertEqual(result.requests["long"].first_token_ms, 13)

    def test_warm_start_page_alignment_and_decode_tail_reuse(self):
        trace = [
            WorkloadRequest("a", 0, [1, 2, 3, 4, 5], 5, output_ids=[6, 7, 8, 9, 10]),
            WorkloadRequest("b", 100, list(range(1, 11)), 1),
        ]
        config = replace(CONFIG, page_size=4, kv_capacity=12)
        result = simulate(trace, "fcfs", config, warm_prefixes=[[1, 2, 3, 4, 5]])
        self.assertEqual(result.requests["a"].cached_tokens, 4)
        self.assertEqual(result.requests["b"].cached_tokens, 8)
        self.assertEqual(result.prefill_tokens, 3)

    def test_lru_and_fifo_choose_different_leaves(self):
        # Insert A, B, touch A without adding a child, then evict for C.
        warm = [[1] * 3, [2] * 3, [1] * 3]
        trace = [
            WorkloadRequest("c", 20, [3] * 3, 1),
            WorkloadRequest("b", 40, [2] * 3 + [8], 1),
        ]
        for eviction, expected in (("lru", 0), ("fifo", 3)):
            with self.subTest(eviction=eviction):
                result = simulate(
                    trace,
                    "fcfs",
                    replace(CONFIG, kv_capacity=6, eviction=eviction),
                    warm_prefixes=warm,
                )
                self.assertEqual(result.requests["b"].cached_tokens, expected)

    def test_arrival_window_and_prefill_only(self):
        trace = [
            WorkloadRequest("a", 299999, [1, 2], 1),
            WorkloadRequest("b", 600000, [3], 0),
        ]
        result = simulate(trace, "fcfs", CONFIG)
        a, b = result.windows
        self.assertEqual(a.request_distribution.arrival_count, 1)
        self.assertEqual(a.pending_first_token_requests, 1)
        self.assertEqual(a.ttft.samples, 0)
        self.assertAlmostEqual(b.ttft.mean_ms, 2)
        self.assertEqual(b.ttft_by_input_length[0], b.ttft)
        self.assertEqual(a.ttft_by_input_length[0].samples, 0)
        self.assertEqual(b.pending_first_token_requests, 0)
        self.assertEqual(result.summary()["ttft"]["samples"], 1)
        self.assertIsNone(result.requests["b"].first_token_ms)

    def test_unserviceable_request_and_empty_trace(self):
        with self.assertRaisesRegex(ValueError, "exceeds KV capacity"):
            simulate(
                [WorkloadRequest("a", 0, [1] * 8, 2)],
                "fcfs",
                replace(CONFIG, kv_capacity=8),
            )
        self.assertIsNone(simulate([], "fcfs", CONFIG).summary()["ttft"]["p99_ms"])

    def test_window_switch_keeps_running_chunk_queue_and_prefix(self):
        trace = [
            WorkloadRequest("decoder", 0, [9, 9], 4),
            WorkloadRequest("chunk", 1, [1] * 12, 1),
            WorkloadRequest("queued", 3, [2, 3], 1),
            WorkloadRequest("at-start", 5, [1, 1, 7], 1),
            WorkloadRequest("at-end", 7, [8], 1),
        ]
        config = replace(CONFIG, max_running=3, prefill_budget=4)
        for policy in ("fcfs", "hrrn", "uniboost-ada"):
            with self.subTest(policy=policy):
                full = simulate(trace[:-1], policy, config)
                cohort = simulate_window(
                    trace,
                    policy,
                    config,
                    start_ms=5,
                    duration_ms=2,
                    history_policy=policy,
                )
                self.assertEqual(cohort, {"at-start": full.requests["at-start"]})
                self.assertEqual(cohort["at-start"].cached_tokens, 2)
                self.assertGreater(cohort["at-start"].finished_ms, 7)

        observations = []

        def rank(waiting_queue, engine_view):
            observations.append((
                [r.rid for r in waiting_queue],
                [r.rid for r in engine_view.running_reqs],
            ))
            waiting_queue.sort(key=lambda r: r.rid)

        switched = simulate_window(
            trace, "probe", config, start_ms=5, duration_ms=2, rank_fn=rank,
        )
        self.assertEqual(observations[0], (["queued", "at-start"], ["decoder"]))
        self.assertEqual(set(switched), {"at-start"})
        self.assertEqual(switched["at-start"].cached_tokens, 2)
        # Chunk [2, 6) finishes its in-flight step and the next two chunks
        # consume [6, 14). The selected request needs one uncached token.
        self.assertEqual(switched["at-start"].first_token_ms, 17)

    def test_window_during_decode_and_idle_gap(self):
        trace = [
            WorkloadRequest("running", 0, [1], 3),
            WorkloadRequest("boundary", 5, [2], 1),
            WorkloadRequest("future", 6, [3], 1),
        ]
        rows = simulate_window(trace, "lof", CONFIG, start_ms=5, duration_ms=1)
        self.assertEqual(set(rows), {"boundary"})
        self.assertEqual(rows["boundary"].first_token_ms, 22)
        self.assertEqual(simulate_window(trace, "fcfs", CONFIG, start_ms=100), {})
        rows = simulate_window(
            [WorkloadRequest("boundary", 10, [1], 1)],
            "fcfs",
            CONFIG,
            start_ms=10,
            duration_ms=5,
        )
        self.assertEqual(rows["boundary"].first_token_ms, 11)

    def test_same_window_candidates_count_arrivals_and_drain_outputs(self):
        trace = [
            WorkloadRequest("history", 0, [1], 1),
            WorkloadRequest("long", 10, [2] * 1025, 2),
            WorkloadRequest("short", 10, [3] * 2, 1),
            WorkloadRequest("prefill-only", 10, [4], 0),
            WorkloadRequest("at-end", 11, [5], 1),
        ]
        result = compare_window(
            iter(trace), replace(CONFIG, kv_capacity=2048), start_ms=10,
            duration_ms=1, current_policy="shortest-prefill-first",
            history_policy="fcfs", candidate_policies=["fcfs", "lof"],
        )
        self.assertEqual(result.arrival_count, 3)
        self.assertEqual(result.baseline_policy, result.candidate_policies[0])
        for arm in result.by_policy.values():
            self.assertEqual(arm.ttft.samples, 2)
            self.assertEqual([b.samples for b in arm.ttft_by_input_length], [1, 1, 0, 0, 0])
            self.assertIsNone(arm.ttft_by_input_length[2].p99_ms)
        baseline = result.by_policy["fcfs"]
        self.assertEqual(baseline.ttft_by_input_length[0].p99_ms, 1037)
        self.assertEqual(baseline.ttft_by_input_length[1].max_ms, 1025)
        self.assertEqual(baseline.ttft.p50_ms, 1031)
        self.assertLess(result.by_policy[result.current_policy].ttft.mean_ms, 1031)

    def test_window_metrics_reject_incomplete_candidate_output(self):
        # Broken custom rankers can drop or mutate requests. Such arms must
        # not score as faster by completing less work.
        from sglang.srt.debug_utils.schedule_simulator.ttft import _window_metrics

        trace = [WorkloadRequest("r", 0, [1], 2)]
        results = simulate_window(trace, "fcfs", CONFIG, start_ms=0)
        self.assertEqual(results["r"].output_tokens, 2)
        cohort = {"r": trace[0]}
        with self.assertRaisesRegex(ValueError, "IDs"):
            _window_metrics(cohort, {})
        with self.assertRaisesRegex(ValueError, "output length"):
            _window_metrics(cohort, {"r": replace(results["r"], output_tokens=1)})


class TestWindowSelection(unittest.TestCase):
    @staticmethod
    def metrics(short, long):
        return WindowPolicyMetrics(
            TTFTStats.from_samples(short + long),
            tuple(TTFTStats.from_samples(group) for group in (short, (), (), (), long)),
        )

    def compare(self, baseline, current, **candidates):
        return WindowComparison(
            0, 300_000, baseline.ttft.samples, "current", "fcfs", "current",
            tuple(candidates), {"fcfs": baseline, "current": current, **candidates},
        )

    def test_faster_mean_cannot_hide_single_sample_or_tail_regression(self):
        base = self.metrics([100, 100, 200], [150])
        comparison = self.compare(
            base, base,
            singleton=self.metrics([80, 80, 90], [151]),
            tail=self.metrics([20, 20, 205], [100]),
        )
        decision = select_window_policy(comparison)
        self.assertEqual(decision.selected_policy, "current")
        singleton = decision.candidates["singleton"]
        self.assertGreater(singleton.mean_gain_pct, 5)
        self.assertEqual(len(singleton.violations), 5)
        self.assertEqual({v.scope for v in singleton.violations}, {"(16384,inf)"})
        tail = decision.candidates["tail"]
        self.assertIn(("overall", "max_ms"), {(v.scope, v.metric) for v in tail.violations})
        self.assertGreater(tail.mean_gain_pct, 5)

    def test_gain_threshold_and_lowest_eligible_mean(self):
        base = self.metrics([120], [])
        current = self.metrics([100], [])
        comparison = self.compare(
            base, current, slow=self.metrics([105], []), edge=self.metrics([95], []),
            fast=self.metrics([90], []), tied=self.metrics([90], []),
        )
        decision = select_window_policy(comparison)
        self.assertEqual(decision.selected_policy, "fast")
        self.assertEqual(decision.candidates["edge"].reason, "eligible")
        self.assertEqual(decision.candidates["slow"].reason, "insufficient_gain")
        strict = select_window_policy(comparison, min_gain_pct=11)
        self.assertEqual(strict.selected_policy, "current")
        self.assertEqual(strict.candidates["fast"].reason, "insufficient_gain")
        # Both the incumbent gain and the FCFS ceiling are inclusive at equality.
        fallback = self.compare(self.metrics([95], []), current)
        fallback = replace(fallback, candidate_policies=("fcfs",))
        self.assertEqual(select_window_policy(fallback).selected_policy, "fcfs")

    def test_no_samples_or_no_positive_gain_keeps_current(self):
        for values, reason in (([], "no_ttft_samples"), ([0], "insufficient_gain")):
            metrics = self.metrics(values, [])
            decision = select_window_policy(
                self.compare(metrics, metrics, same=metrics), min_gain_pct=0
            )
            self.assertEqual(decision.selected_policy, "current")
            self.assertEqual(decision.candidates["same"].reason, reason)

    def test_candidate_simulation_failure_isolated_in_selection_mode(self):
        trace = [WorkloadRequest("r", 0, [1], 1)]
        comparison = compare_window(
            trace, CONFIG, start_ms=0, current_policy="fcfs",
            candidate_policies=("missing", "lof"), collect_candidate_errors=True,
        )
        decision = select_window_policy(comparison)
        self.assertEqual(decision.candidates["missing"].reason, "simulation_failed")
        self.assertIn("Unsupported scheduling policy", decision.candidates["missing"].error)
        self.assertEqual(decision.candidates["lof"].reason, "insufficient_gain")
        with self.assertRaisesRegex(ValueError, "Unsupported scheduling policy"):
            compare_window(
                trace, CONFIG, start_ms=0, current_policy="missing",
                candidate_policies=("lof",), collect_candidate_errors=True,
            )
