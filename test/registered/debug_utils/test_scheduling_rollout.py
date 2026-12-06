"""Guarded online registration, cutover and rollback through the scheduler handlers."""

import hashlib
import json
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.debug_utils.schedule_simulator.ttft import Config
from sglang.srt.managers.io_struct import (
    SchedulePolicyRegisterReqInput,
    SchedulePolicySwitchReqInput,
    SchedulePolicyUnregisterReqInput,
)
from sglang.srt.managers.scheduler_components import (
    schedule_policy_register,
    schedule_policy_switch,
    schedule_policy_unregister,
)
from sglang.srt.observability.scheduling_rollout import SchedulingRollout
from sglang.srt.observability.scheduling_shadow import (
    SchedulingShadow,
    ShadowEvaluator,
    WindowDelta,
)
from sglang.srt.observability.scheduling_state import (
    PolicySnapshot,
    SchedulingStateCollector,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSchedulingRollout(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.source = self.path / "trial_candidate.py"
        self.source.write_text(
            "def rank(waiting_queue):\n    waiting_queue.sort(key=lambda req: req.time_stats.wait_queue_entry_time)\n"
        )
        self.ref = "trial_candidate:rank"
        search = patch.object(sys, "path", [self.tmp.name, *sys.path])
        search.start()
        self.addCleanup(search.stop)
        self.rollout = SchedulingRollout(
            {"control_url": "http://localhost:1"}, self.path
        )
        self.policy = PolicySnapshot("lof", "test", {})
        self.previous = PolicySnapshot("fcfs", "test", {})
        self.delta = WindowDelta(
            window_token="test", previous=self.previous, activated_at=300.1
        )
        self.queue = Queue()
        clock = time.perf_counter()
        conf = self.path / "config.json"
        conf.write_text(json.dumps({"online": {}}))
        with patch("multiprocessing.get_context") as ctx:
            ctx.return_value.Queue.return_value = self.queue
            self.shadow = SchedulingShadow(str(conf))
        self.state = SchedulingStateCollector(
            start_time=clock - 300, shadow=self.shadow
        )
        self.state.record_policy_change(self.previous, clock - 300)
        self.state.advance_window(clock)
        self.token = self.shadow.window_token

    def test_versioned_rank_and_idempotent_registration(self):
        self.rollout.rank(self.ref)
        first = self.rollout.candidates[self.ref]
        self.source.write_text(
            "def rank(waiting_queue):\n    waiting_queue.reverse()\n"
        )
        self.rollout.rank(self.ref)
        second = self.rollout.candidates[self.ref]
        self.assertNotEqual(first.name, second.name)
        self.assertIs(self.rollout.rank(first.name), first.function)
        scheduler = self.make_scheduler()
        args = dict(
            register_path=str(first.path),
            rank_fn_name="rank",
            policy_name=first.name,
            window_token=self.token,
            source_sha256=first.version,
        )

        def register():
            return schedule_policy_register.handle_schedule_policy_register(
                scheduler, SchedulePolicyRegisterReqInput(**args)
            )

        self.assertTrue(register().success)
        self.assertTrue(register().success)
        self.assertEqual(len(scheduler.policy.policy_registry), 3)
        args["source_sha256"] = second.version
        self.assertFalse(register().success)

    def make_scheduler(self):
        from sglang.srt.managers.schedule_policy import SchedulePolicy
        from sglang.srt.managers.scheduler_components.schedule_events import (
            SchedulingEngineView,
        )
        from sglang.srt.mem_cache.radix_cache import RadixCache

        tree = RadixCache.create_simulated()
        view = SchedulingEngineView(
            tree_cache=tree,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            kv_capacity_tokens=64,
            kv_free_tokens=64,
            kv_evictable_tokens=0,
            running_reqs=(),
        )
        policy = SchedulePolicy("fcfs", view)
        policy.policy_registry = {
            name: entry
            for name, entry in policy.policy_registry.items()
            if name in ("lof", "fcfs")
        }
        return SimpleNamespace(
            policy=policy,
            tree_cache=tree,
            scheduling_state=self.state,
            schedule_policy="fcfs",
            chunked_prefill_size=512,
            max_prefill_tokens=1024,
            get_running_request_limit=lambda: 8,
            is_mixed_chunk=False,
            _schedule_policy_register_in_progress=False,
            _schedule_policy_switch_in_progress=False,
            _schedule_policy_switch_sequence=0,
            enable_overlap=False,
            running_batch=None,
            get_scheduling_engine_view=lambda batch: view,
        )

    def test_stale_window_and_rollback_version_checked_before_mutation(self):
        s = self.make_scheduler()

        def switch(name, token, **kw):
            with (
                patch.object(schedule_policy_switch, "get_context"),
                patch.object(
                    schedule_policy_switch,
                    "get_memory",
                    return_value=SimpleNamespace(radix_eviction_policy="lru"),
                ),
            ):
                return schedule_policy_switch.handle_schedule_policy_switch(
                    s,
                    SchedulePolicySwitchReqInput(
                        new_schedule_policy=name, window_token=token, **kw
                    ),
                )

        self.assertTrue(switch("lof", self.token).success)
        previous = self.shadow.previous
        self.assertEqual(previous.name, "fcfs")
        self.assertFalse(switch("fcfs", self.token).success)
        rejection = schedule_policy_unregister.handle_schedule_policy_unregister(
            s, SchedulePolicyUnregisterReqInput(policy_name="fcfs")
        )
        self.assertFalse(rejection.success)
        self.assertIn("retained", rejection.message)
        self.shadow.submit(
            self.state.latest_snapshot(), time.perf_counter() - 300, time.perf_counter()
        )
        token = self.shadow.window_token
        self.assertFalse(
            switch("fcfs", token, target_version="wrong", restore_previous=True).success
        )
        self.assertEqual(s.policy.policy.name, "lof")
        self.assertTrue(
            switch(
                "fcfs",
                token,
                target_version=previous.version,
                target_source_ref=previous.source_ref,
                restore_previous=True,
            ).success
        )
        self.assertIsNone(self.shadow.previous)
        self.assertEqual(s.schedule_policy, "fcfs")

    def test_rollback_uses_post_activation_samples_and_a_complete_window(self):
        self.shadow.previous = self.previous
        self.shadow.activated_at = 300.1
        self.shadow.first_token(299.9, 0, 9000)
        self.shadow.first_token(301, 1, 7)
        self.delta.post_switch_ttft = self.shadow.delta.post_switch_ttft
        report = {"observed": {"policy": {"name": "lof"}}}
        self.rollout.rollback = Mock(return_value="measured limit exceeded")
        self.assertEqual(
            self.rollout.check_window(report, self.delta, 300, 600)["reason"],
            "awaiting_full_window",
        )
        self.rollout.rollback.assert_not_called()
        with patch.object(
            self.rollout,
            "_post",
            return_value={"old_schedule_policy": "lof", "new_schedule_policy": "fcfs"},
        ) as post:
            result = self.rollout.check_window(report, self.delta, 600, 900)
        self.assertEqual(result["action"], "rollback")
        self.assertTrue(post.call_args.args[1]["restore_previous"])
        self.assertEqual(report["post_switch"]["ttft"]["max_ms"], 7)
        self.assertEqual(report["post_switch"]["ttft_by_input_length"][1]["samples"], 1)

    def test_history_replays_the_pinned_custom_policy(self):
        self.rollout.rank(self.ref)
        pinned = self.rollout.candidates[self.ref]
        policy = PolicySnapshot(
            pinned.name, pinned.version, {}, source_ref=pinned.source_ref
        )
        self.source.unlink()
        evaluator = ShadowEvaluator(
            Config(1000, 2), lambda payload: [], 5, self.rollout
        )
        self.delta.previous = None
        self.delta.switches = [(0, self.previous), (0.5, policy)]
        self.delta.arrivals = [(0, 0.6, [1, 2], 1)]
        self.delta.outputs = {0: [8]}
        snapshot = self.state.latest_snapshot()
        evaluator.evaluate(0, 1, snapshot, self.delta)
        report = evaluator.evaluate(
            1,
            2,
            replace(snapshot, policy=policy),
            WindowDelta(arrivals=[(1, 1.5, [2, 3], 1)], outputs={1: [9]}),
        )
        self.assertEqual(report["application"]["action"], "keep")
        self.assertEqual(report["simulated"][pinned.name]["ttft"]["samples"], 1)

    def test_registered_history_uses_versioned_bytes_and_reports_public_name(self):
        policy = PolicySnapshot(
            "my_fifo",
            hashlib.sha256(self.source.read_bytes()).hexdigest(),
            {},
            source_ref=f"{self.source}:rank",
        )
        proposer = Mock(return_value=["my_fifo", "absent"])
        evaluator = ShadowEvaluator(Config(1000, 2), proposer, 5, self.rollout)
        snapshot = replace(self.state.latest_snapshot(), policy=policy)
        delta = WindowDelta(
            switches=[(0, policy)],
            arrivals=[(0, 0.2, [1], 1)],
            outputs={0: [2]},
            builtin_names=("fcfs",),
        )
        report = evaluator.evaluate(0, 1, snapshot, delta)
        self.assertEqual(
            set(proposer.call_args.args[0]["simulated_references"]), {"my_fifo", "fcfs"}
        )
        self.assertEqual(report["decision"]["selected_policy"], "my_fifo")
        self.assertEqual(
            report["decision"]["candidates"]["my_fifo"]["reason"], "already_current"
        )
        self.assertEqual(
            report["decision"]["candidates"]["absent"]["reason"], "simulation_failed"
        )
        self.source.write_text("raise AssertionError('updated on disk')")
        self.assertEqual(evaluator.switches[0][1], self.rollout.replay_name(policy))

    def test_failed_control_has_no_success_acknowledgement(self):
        self.rollout.rank(self.ref)
        with patch.object(
            self.rollout, "_post", side_effect=RuntimeError("expired")
        ) as post:
            result = self.rollout.switch(self.ref, self.delta, 600)
        self.assertEqual(result["action"], "unconfirmed")
        self.assertEqual(post.call_count, 1)
        self.assertEqual(post.call_args.args[0], "schedule_policy_register")

    def test_expiry_and_manual_round_trip_invalidate_pending_recommendation(self):
        with patch("time.perf_counter", return_value=self.shadow.expires_at):
            self.assertFalse(self.shadow.accepts(self.token))
        self.shadow.policy_change(self.policy, time.perf_counter())
        self.shadow.policy_change(self.previous, time.perf_counter())
        self.assertFalse(self.shadow.accepts(self.token))

    def test_register_rejects_changed_source_before_executing_it(self):
        self.rollout.rank(self.ref)
        pinned = self.rollout.candidates[self.ref]
        pinned.path.write_text("raise AssertionError('unexpected source execution')")
        scheduler = self.make_scheduler()
        response = schedule_policy_register.handle_schedule_policy_register(
            scheduler,
            SchedulePolicyRegisterReqInput(
                register_path=str(pinned.path),
                rank_fn_name="rank",
                policy_name=pinned.name,
                source_sha256=pinned.version,
                window_token=self.token,
            ),
        )
        self.assertFalse(response.success)
        self.assertIn("differs from the evaluated version", response.message)
        self.assertNotIn(pinned.name, scheduler.policy.policy_registry)
