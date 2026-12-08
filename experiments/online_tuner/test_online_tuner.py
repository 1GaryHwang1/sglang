import json
import math
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

from .agent import Agent, DEFAULT, History, effects, validate
from .baselines import (
    ARMS,
    Bandit,
    Heuristic,
    OUTCOMES,
    POLICY_ACTIONS,
    oracle_schedule,
    proposal,
    scalar_reward,
)
from .controller import Controller, Watchdog, disaster, recovered
from .deb import ACCEPT, Score, bounded, decide
from .observation import Observation, PrefixHistory, cosine, pooled, shift
from .traffic import EngineError


def score(token=0, ttft=0, ret=0, j=1, n=10000, **kwargs):
    return Score({"token": (token, n), "ttft": (ttft, n), "ret": (ret, n)}, j, **kwargs)


def view(s=None, coord=0, waiting=0):
    s = s or score()
    e = dict(
        j2=s.j,
        itl_p99=90.0,
        mean_output=96.0,
        cv_output=0.2,
        completed_cohort=100,
        arrivals=100,
        waiting=waiting,
        waiting_first=waiting,
        waiting_last=waiting,
        retract=0,
        eviction_count=1,
        cache_hit_rate=0.4,
    )
    return dict(phi=(coord, 0, 0, 0, 0, 0), score=s, e=e, pending=[], frozen=[])


class ObservationTests(unittest.TestCase):
    def test_prefix_matches_full_trie_on_split_expire_and_duplicates(self):
        rng = random.Random(19)
        p = PrefixHistory(capacity=16)
        history = []
        for t in range(0, 1400, 7):
            ids = tuple(rng.randrange(3) for _ in range(rng.randrange(1, 9)))
            history = [(at, row) for at, row in history if at >= t - 300]
            paths = Counter(
                row[:i] for _, row in history for i in range(1, len(row) + 1)
            )
            self.assertEqual(
                p.arrive(t, ids),
                (
                    sum(ids[:i] in paths for i in range(1, len(ids) + 1)),
                    sum(v >= 2 for v in paths.values()) / 16,
                ),
            )
            history.append((t, ids))

    def test_pooled_intervals_keep_their_own_iats_and_censored_cohort(self):
        store = Observation(capacity=16)
        for i, t in enumerate([1, 2, 3, 11, 12, 13, 21, 22, 23]):
            r = store.arrive(str(i), t, [10, 10, i])
            store.admitted[str(i)] = t
            r.times = [t + 0.5, t + 0.7]
            r.end = t + 0.7
            r.out = 2
        r.times = [40]
        r.end = 40
        r.out = 1
        parts = pooled(((0, 5),), ((20, 25),))
        v = store.view(parts, 25)
        self.assertEqual(v["score"].counts["ttft"][1], 6)
        self.assertEqual(v["score"].pending, 1)
        self.assertEqual(v["pending"], ["8"])
        self.assertAlmostEqual(v["phi"][0], math.log(0.6))
        self.assertAlmostEqual(v["phi"][2], 0)
        self.assertAlmostEqual(v["phi"][4], 10 / 18)
        later = store.view(parts, 41)
        self.assertEqual(later["frozen"], ["8"])
        self.assertEqual(later["pending"], [])
        self.assertEqual(later["e"]["completed_cohort"], 6)
        self.assertGreater(later["score"].j, v["score"].j)
        self.assertAlmostEqual(cosine(shift(v["phi"], later["phi"]), (1,) * 6), 0)


class DebTests(unittest.TestCase):
    def test_layers_and_d_boundary(self):
        self.assertEqual(decide(score(token=400), score()), "repair")
        self.assertEqual(decide(score(), score(ret=500)), "new_breach")
        self.assertEqual(decide(score(), score(j=0.9)), "gain")
        self.assertEqual(decide(score(), score(j=0.91)), "keep")
        self.assertEqual(
            decide(
                score(token=117, ttft=9810, j=14.705, n=10000),
                score(token=104, ttft=9810, j=16.929),
            ),
            "still_breached",
        )
        self.assertEqual(
            decide(score(ttft=10000, j=120), score(ttft=10000, j=50)), "severity_gain"
        )
        self.assertEqual(
            decide(score(ttft=10000, j=50), score(ttft=10000, j=120)), "still_breached"
        )

    def test_tail_can_flip_guard_or_severity_not_just_j(self):
        self.assertEqual(
            bounded(score(token=500), score(j=10, pending=1, undecided=0)), "repair"
        )
        self.assertEqual(
            bounded(score(), score(j=0.8, pending=1, undecided=1)), "inconclusive"
        )
        self.assertEqual(bounded(score(), score(j=1.1, pending=1, undecided=1)), "keep")
        self.assertEqual(
            bounded(score(token=500), score(ttft=520, pending=350, undecided=350)),
            "inconclusive",
        )
        old = score(ttft=10000, j=50)
        self.assertEqual(
            bounded(old, score(ttft=10000, j=20, pending=1)), "inconclusive"
        )
        self.assertEqual(bounded(old, score(ttft=10000, j=20)), "severity_gain")

    def test_bounds_never_guess_when_finite_completions_disagree(self):
        for old in (
            score(),
            score(ttft=750, j=15),
            score(token=400, pending=50, undecided=50),
        ):
            for new in (
                score(ttft=520, pending=200, undecided=200),
                score(j=0.7, pending=1, undecided=1),
            ):
                verdict = bounded(old, new)
                options = set()
                for k in (0, new.undecided // 2, new.undecided):
                    for j in (new.j, 3, 1000):
                        copy = Score(
                            new.counts | {"ttft": (new.counts["ttft"][0] + k, 10000)}, j
                        )
                        options.add(decide(old, copy) in ACCEPT)
                if len(options) > 1:
                    self.assertEqual(verdict, "inconclusive")


class ControllerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.t = 240.0
        self.io = Mock()
        self.io.obs.slo_ms = 120
        self.io.seconds = 1440
        self.io.now.side_effect = lambda: self.t
        self.io.wait.side_effect = lambda t: setattr(self, "t", max(self.t, t))
        self.io.server.limits = {}
        self.io.server.switch.return_value = {}
        self.io.view.side_effect = lambda *_: view()
        self.ctl = Controller(self.io, Agent("mock"), DEFAULT, self.root)
        self.ctl.anchor = (0,) * 6

    def test_two_distinct_guard_windows_and_entry_windows(self):
        self.t = 0
        self.io.seconds = 900
        self.ctl.view = Mock(
            side_effect=lambda parts, label, *unused: (
                view(score(token=400)) if label == "guard" else view()
            )
        )
        self.ctl.episode = Mock()
        self.ctl.run()
        self.assertEqual(
            self.ctl.episode.call_args_list[0].args, (((135, 240),), "guard:token")
        )
        self.ctl.prev_flags = set()
        self.ctl.prev_shift = None
        self.ctl.anchor = (0,) * 6
        self.ctl.episode.reset_mock()
        self.t = 0
        self.ctl.view = Mock(
            side_effect=lambda parts, label, *unused: view(
                coord=1 if parts[-1][1] >= 360 else 0
            )
        )
        self.ctl.run()
        self.assertEqual(
            self.ctl.episode.call_args_list[0].args, (((435, 540),), "arrival_drift")
        )

    def test_persistent_watchdog_requires_same_condition_in_both_windows(self):
        baseline = view()
        current = view()
        current["e"]["itl_p99"] = 300
        self.ctl.view = Mock(side_effect=[view(), current, current])
        with self.assertRaises(Watchdog):
            self.ctl.block(DEFAULT, baseline, "New1")
        self.assertEqual(self.t, 285)

    def test_retry_requires_fresh_old_after_divergence(self):
        b = view()
        b["e"].update(waiting_first=1, waiting_last=20)
        blocks = []

        def block(config, base, label):
            blocks.append(label)
            self.t += 120
            return ((self.t - 105, self.t),)

        self.ctl.block = block
        self.ctl.view = Mock(
            side_effect=lambda parts, label, *args: b if label == "before" else view()
        )
        self.ctl.evaluate = Mock(
            side_effect=[("keep", b, view()), ("gain", view(), view())]
        )
        self.ctl.episode(((135, 240),), "guard")
        self.assertEqual(blocks, ["New1", "Old-refresh", "New1"])

    def test_agent_protocol_with_no_external_service(self):
        import os

        expected = {
            "bottleneck_diagnosis": "decode",
            "candidate_config": DEFAULT,
            "predicted_effects": {"itl_p99": "down"},
            "rationale": "chunk size",
        }
        response = Mock()
        response.json.return_value = {
            "choices": [{"message": {"content": json.dumps(expected)}}]
        }
        with (
            patch.dict(
                os.environ,
                OPENAI_API_KEY="dummy",
                OPENAI_BASE_URL="http://example.invalid/v1",
            ),
            patch("requests.post", return_value=response) as transport,
        ):
            result = Agent("gpt", "test-model").propose({"current": DEFAULT})
        self.assertEqual(result, expected)
        self.assertEqual(
            transport.call_args.args, ("http://example.invalid/v1/chat/completions",)
        )
        kwargs = transport.call_args.kwargs
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer dummy")
        self.assertEqual(kwargs["json"]["model"], "test-model")
        self.assertEqual(kwargs["json"]["response_format"], {"type": "json_object"})
        response.raise_for_status.assert_called_once_with()

    def test_transient_transport_backoff_and_four_call_limit(self):
        import requests

        errors = []
        for status in (403, 429, 503):
            response = requests.Response()
            response.status_code = status
            errors.append(requests.HTTPError(response=response))
        agent = Agent("gpt")
        for final in ({"ok": True}, requests.Timeout()):
            with self.subTest(final=type(final).__name__):
                simulated = [0.0]

                def advance(seconds):
                    self.assertLessEqual(seconds, 0.1)
                    simulated[0] += seconds

                called = []
                outcomes = iter([*errors, final])

                def attempt(*args):
                    called.append(simulated[0])
                    value = next(outcomes)
                    if isinstance(value, Exception):
                        raise value
                    return value

                watchdog = Mock()
                with (
                    patch.object(agent, "_online_attempt", side_effect=attempt),
                    patch(
                        "experiments.online_tuner.agent.time.monotonic",
                        side_effect=lambda: simulated[0],
                    ),
                    patch(
                        "experiments.online_tuner.agent.time.sleep", side_effect=advance
                    ),
                ):
                    if isinstance(final, Exception):
                        with self.assertRaises(requests.Timeout):
                            agent.propose_online({}, watchdog)
                    else:
                        self.assertEqual(agent.propose_online({}, watchdog), final)
                self.assertEqual(called, [0.0, 2.0, 7.0, 17.0])
                self.assertGreaterEqual(watchdog.call_count, 170)

    def test_backoff_stops_on_watchdog_or_permanent_http_error(self):
        import requests

        agent = Agent("gpt")
        with patch.object(
            agent, "_online_attempt", side_effect=requests.ConnectionError()
        ) as attempt:
            with self.assertRaises(EngineError):
                agent.propose_online({}, Mock(side_effect=EngineError("engine exited")))
            attempt.assert_called_once()
        response = requests.Response()
        response.status_code = 401
        with patch.object(
            agent, "_online_attempt", side_effect=requests.HTTPError(response=response)
        ) as attempt:
            self.ctl.agent = agent
            self.ctl.reason = "test"
            self.assertEqual(self.ctl.propose(view(), []), (None, None))
            attempt.assert_called_once()

    def test_history_slo_filter_nearest_and_blacklist(self):
        for x, slo in [(1, 120), (0.3, 120), (0, 60)]:
            self.ctl.history.record(dict(W_6d=[x] * 6, slo_profile=slo))
        self.assertEqual(self.ctl.history.nearest([0] * 6, 120, 1)[0]["W_6d"][0], 0.3)
        prop = Agent("mock").propose(dict(W_6d=[0] * 6, current=DEFAULT, reflection=[]))
        c = validate(prop, {}, [], DEFAULT)
        self.ctl.history.block(c, "allocation failure")
        with self.assertRaisesRegex(ValueError, "blacklist"):
            validate(prop, {}, History(self.root, mode="mock").blocked, DEFAULT)
        prop["candidate_config"]["max_running_requests"] = True
        with self.assertRaises(ValueError):
            validate(prop, {}, [], DEFAULT)
        _, matched, verified = effects(
            {"j2": 2}, {"j2": 1}, {"j2": "down", "retract": "down"}
        )
        self.assertTrue(matched["j2"])
        self.assertIsNone(verified)

    def test_retry_then_commit_and_anchor_only_on_evidence(self):
        self.ctl.evaluate = Mock(
            side_effect=[
                ("keep", view(), view()),
                ("gain", view(), view(score(j=0.7), 0.01)),
            ]
        )
        self.ctl.episode(((135, 240),), "guard:token")
        self.assertEqual(
            [r["verdict"] for r in self.ctl.history.rows], ["keep", "gain"]
        )
        self.assertEqual(
            [
                x.args[0]["chunked_prefill_size"]
                for x in self.io.server.switch.call_args_list
            ],
            [1024, 4096, 512],
        )
        self.assertEqual(self.ctl.anchor[0], 0.01)
        self.ctl.exit("inconclusive", view(coord=8))
        self.assertEqual(self.ctl.anchor[0], 0.01)
        self.ctl.exit("budget_exhausted", view(score(token=500), 0.02))
        self.assertEqual(self.ctl.anchor[0], 0.02)
        self.assertGreater(self.ctl.hold_until, self.t)

    def test_watchdog_recovery_and_attribution(self):
        self.assertFalse(disaster(view(), view(), 120))
        bad = view(waiting=30)
        bad["e"].update(waiting_first=2, waiting_last=50)
        self.assertIn("waiting", disaster(view(), bad, 120))
        self.assertFalse(recovered(view(), bad))
        persistent_itl = view()
        persistent_itl["e"]["itl_p99"] = 350
        for recovery, expected in [
            (view(), "watchdog_reject"),
            (bad, "inconclusive"),
            (persistent_itl, "inconclusive"),
        ]:
            self.ctl.block = Mock(side_effect=Watchdog(view(), {"itl"}))
            self.ctl.view = Mock(
                side_effect=lambda parts, label, *args: (
                    recovery if label == "recovery" else view()
                )
            )
            self.ctl.propose = Mock(
                side_effect=[
                    (
                        dict(predicted_effects={}, bottleneck_diagnosis="queue"),
                        DEFAULT | {"chunked_prefill_size": 512},
                    ),
                    (None, None),
                ]
            )
            self.ctl.episode(((135, 240),), "guard")
            self.assertEqual(self.ctl.history.rows[-1]["verdict"], expected)

    def test_switchback_pools_raw_wings_and_holds_anchor_on_drift(self):
        first = ((100, 205),)
        old = ((0, 95),)
        middle = ((220, 325),)
        last = ((340, 445),)
        self.ctl.block = Mock(side_effect=[middle, last])

        def read(parts, label, asof=None):
            return (
                view(score(j=0.6), 0.1)
                if len(parts) == 2
                else view(coord={old: 0, first: 0.3, middle: 0.1}[parts])
            )

        self.ctl.view = read
        self.assertEqual(
            self.ctl.evaluate(
                old, first, DEFAULT, DEFAULT | {"chunked_prefill_size": 1024}
            )[0],
            "gain",
        )
        self.assertEqual(self.ctl.block.call_count, 2)

    def test_cache_eviction_activation_and_tier0_restart(self):
        v = view()
        v["e"]["eviction_count"] = 0
        self.ctl.view = Mock(return_value=v)
        self.assertEqual(
            self.ctl.evaluate(
                ((0, 105),),
                ((120, 225),),
                DEFAULT,
                DEFAULT | {"radix_eviction_policy": "lfu"},
            )[0],
            "inconclusive",
        )
        self.io.server.alive.return_value = False
        tried = DEFAULT | {"radix_eviction_policy": "lfu"}
        self.ctl.fault(tried, DEFAULT, "scheduler exited")
        self.io.server.restart.assert_called_once_with(DEFAULT)
        self.assertIn(tried, self.ctl.history.blocked)

    def test_failed_atomic_switch_blacklists_submitted_configuration(self):
        tried = DEFAULT | {"chunked_prefill_size": 512}
        draft = dict(predicted_effects={"j2": "down"}, bottleneck_diagnosis="queue")
        self.ctl.propose = Mock(return_value=(draft, tried))
        self.io.server.switch.side_effect = [RuntimeError("allocator error"), {}]
        self.io.server.alive.return_value = True
        self.ctl.episode(((135, 240),), "guard")
        self.assertEqual(self.ctl.history.blocked, [tried])
        self.assertEqual(self.ctl.history.rows[-1]["verdict"], "tier0")
        self.assertEqual(self.io.server.switch.call_args_list[-1].args, (DEFAULT,))
        self.assertEqual(self.ctl.anchor, (0,) * 6)

    def test_separate_run_recalls_trials_and_blacklist(self):
        state = self.root / "state"
        one, two = self.root / "one", self.root / "two"
        one.mkdir()
        two.mkdir()
        a = History(one, state, mode="gpt")
        row = {"W_6d": [1] * 6, "slo_profile": 120}
        a.record(row)
        a.block(DEFAULT, "engine exited")
        b = History(two, state, mode="gpt")
        self.assertEqual(b.nearest([0] * 6, 120), [row | {"agent_mode": "gpt"}])
        self.assertEqual(b.blocked, [DEFAULT])
        self.assertEqual((two / "history.jsonl").read_text(), "")

    def test_history_defaults_to_run_local_and_shared_state_separates_modes(self):
        shared = self.root / "shared"
        for name in ("mock", "gpt", "isolated"):
            (self.root / name).mkdir()
        fake = History(self.root / "mock", shared, mode="mock")
        row = {"W_6d": [0] * 6, "slo_profile": 120}
        fake.record(row)
        fake.block(DEFAULT, "fault")
        live = History(self.root / "gpt", shared, mode="gpt")
        self.assertEqual((live.rows, live.blocked), ([], []))
        live.record(row)
        live.block(DEFAULT, "fault")
        local = History(self.root / "isolated", mode="gpt")
        self.assertEqual((local.rows, local.blocked), ([], []))
        self.assertEqual(local.path, local.shared_history)
        self.assertEqual(local.blacklist, local.shared_blacklist)
        self.assertEqual(
            len(History(self.root / "isolated", shared, mode="gpt").rows), 1
        )

    def test_effects_deadbands(self):
        old = dict(j2=100, cache_hit_rate=0.0, waiting=0.0, retract=0)
        for new, direction in [
            (dict(j2=105, cache_hit_rate=0.009, waiting=0.19, retract=0), "flat"),
            (dict(j2=106, cache_hit_rate=0.011, waiting=0.21, retract=1), "up"),
        ]:
            _, matches, verified = effects(old, new, dict.fromkeys(old, direction))
            self.assertTrue(verified)
            self.assertTrue(all(matches.values()))

    def test_banked_gain_becomes_next_baseline_then_repair(self):
        base = view(score(token=1000))
        improved = view(score(token=400), coord=0.03)
        improved["e"].update(itl_p99=151.0, kv_usage=0.45)
        # A switchback can have two scoring wings belonging to the candidate.
        wings = ((255, 360), (495, 600))
        improved["parts"] = wings
        fixed = view(score())
        self.ctl.evaluate = Mock(
            side_effect=[("severity_gain", base, improved), ("repair", improved, fixed)]
        )
        self.ctl.episode(((135, 240),), "guard:token")
        first, second = self.ctl.history.rows
        self.assertEqual(
            [first["verdict"], second["verdict"]], ["severity_gain", "repair"]
        )
        self.assertEqual(first["tried_cfg"], second["old_cfg"])
        self.assertEqual(self.ctl.evaluate.call_args_list[1].args[0], wings)
        self.assertEqual(first["trigger_reason"], "guard:token")
        self.assertNotIn("reason", first)
        self.assertNotIn("hypothesis_verified", first)
        self.assertTrue(first["accepted"])
        self.assertFalse(first["prediction_all_matched"])
        self.assertEqual(first["after_breaches"], ["token"])
        self.assertEqual(second["after_breaches"], [])
        self.assertEqual(
            first["after_metrics"],
            dict(
                itl_p99=151.0,
                j2=1.0,
                cache_hit_rate=0.4,
                retract=0,
                waiting=0,
                kv_usage=0.45,
                token_breach_pct=4.0,
                ttft_breach_pct=0.0,
                ret_breach_pct=0.0,
            ),
        )
        contexts = [
            json.loads(l)["input"]
            for l in (self.root / "agent.jsonl").read_text().splitlines()
        ]
        self.assertEqual(contexts[1]["current"], first["tried_cfg"])
        self.assertEqual(contexts[1]["E"], improved["e"])
        self.assertEqual(contexts[1]["reflection"][0]["after_breaches"], ["token"])
        self.assertEqual(self.ctl.current, second["tried_cfg"])
        self.assertEqual(self.ctl.hold_until, 0)

    def test_retain_banked_config_after_inconclusive(self):
        improved = view(score(token=400), coord=0.03)
        improved["parts"] = ((255, 360),)
        self.ctl.evaluate = Mock(
            side_effect=[
                ("severity_gain", view(), improved),
                ("inconclusive", improved, None),
            ]
        )
        self.ctl.episode(((135, 240),), "guard:token")
        first, second = self.ctl.history.rows
        self.assertFalse(second["accepted"])
        self.assertFalse(second["after_assessed"])
        self.assertIsNone(second["after_metrics"]["token_breach_pct"])
        self.assertEqual(self.ctl.current, first["tried_cfg"])
        self.assertEqual(self.ctl.last_safe, first["tried_cfg"])
        self.assertEqual(self.ctl.anchor, improved["phi"])
        self.assertGreater(self.ctl.hold_until, self.t)
        self.assertEqual(
            json.loads((self.root / "events.jsonl").read_text().splitlines()[-1])[
                "event"
            ],
            "commit",
        )

    def test_tier0_rolls_back_to_banked_config(self):
        improved = view(score(token=400))
        improved["parts"] = ((255, 360),)
        self.ctl.evaluate = Mock(
            side_effect=[
                ("severity_gain", view(), improved),
                EngineError("allocation failed"),
            ]
        )
        self.io.server.alive.return_value = True
        self.ctl.episode(((135, 240),), "guard:token")
        banked, failed = self.ctl.history.rows
        self.assertEqual(failed["verdict"], "tier0")
        self.assertEqual(self.ctl.history.blocked, [failed["tried_cfg"]])
        self.assertEqual(self.ctl.current, banked["tried_cfg"])
        self.assertGreater(self.ctl.hold_until, self.t)

    def test_three_attempt_budget_keeps_banked_winner(self):
        improved = view(score(token=400))
        improved["parts"] = ((255, 360),)
        self.ctl.evaluate = Mock(
            side_effect=[
                ("severity_gain", view(), improved),
                ("still_breached", improved, improved),
                ("still_breached", improved, improved),
            ]
        )
        self.ctl.episode(((135, 240),), "guard:token")
        trials = self.ctl.history.rows
        self.assertEqual([r["accepted"] for r in trials], [True, False, False])
        self.assertEqual(self.ctl.current, trials[0]["tried_cfg"])
        self.assertGreater(self.ctl.hold_until, self.t)

    def test_hold_allows_abrupt_j2_deterioration(self):
        self.t = 0
        self.io.seconds = 500
        self.ctl.hold_until = 900
        self.ctl.hold_baseline = view(score(token=500))
        self.ctl.episode = Mock()
        self.ctl.view = Mock(
            side_effect=lambda parts, *_: view(
                score(token=500, j=2 if parts[-1][1] >= 240 else 1)
            )
        )
        self.ctl.run()
        self.assertEqual(
            self.ctl.episode.call_args_list[0].args, (((135, 240),), "guard:token")
        )

    def test_hold_requires_consecutive_drift_windows(self):
        self.t = 0
        self.io.seconds = 960
        self.ctl.hold_until = 900
        self.ctl.hold_baseline = view(score(token=500))
        self.ctl.episode = Mock()

        # Guard breach throughout. An isolated excursion and a missing window
        # must not prime the detector for a later excursion.
        def read(parts, label, *args):
            end = parts[-1][1]
            if label == "guard" and end == 360:
                return None
            return view(
                score(token=500), coord=0.8 if end in (240, 480, 720, 840) else 0
            )

        self.ctl.view = Mock(side_effect=read)
        self.io.seconds = 1000
        self.ctl.run()
        self.assertEqual(
            self.ctl.episode.call_args_list[0].args, (((735, 840),), "guard:token")
        )

    def test_steady_fault_restarts_sampling_without_using_old_windows(self):
        tried = DEFAULT | {"chunked_prefill_size": 512}
        self.ctl.current = tried
        self.io.server.alive.return_value = False
        self.ctl.steady = Mock(side_effect=[EngineError("process exited"), None])
        self.ctl.run()
        self.io.server.restart.assert_called_once_with(DEFAULT)
        self.assertEqual(self.ctl.steady.call_args_list[-1].args, (240.0,))
        self.assertEqual(self.ctl.history.blocked, [tried])

    def test_policy_only_constrains_proposal_and_validator(self):
        ctl = Controller(self.io, self.ctl.agent, DEFAULT, self.root, policy_only=True)
        ctl.reason = "guard:token"
        good = DEFAULT | {"schedule_policy": "spf"}
        with patch.object(
            ctl.agent,
            "propose_online",
            side_effect=[
                proposal(good | {"chunked_prefill_size": 512}, "bad"),
                proposal(good, "ok"),
            ],
        ) as mocked:
            self.assertEqual(ctl.propose(view(), [])[1], good)
        sent = mocked.call_args.args[0]
        self.assertEqual(sent["actions"], POLICY_ACTIONS)
        self.assertIn("unsupported", sent["rejection_feedback"][0])

    def test_hidden_telemetry_redacted_from_history_and_reflection(self):
        ctl = Controller(self.io, self.ctl.agent, DEFAULT, self.root, whitebox=False)
        ctl.reason = "guard:token"
        row = dict(
            slo_profile=120,
            W_6d=[0] * 6,
            tried_cfg=DEFAULT,
            bottleneck_diagnosis="hidden",
            L_out_diag={"mean_output": 21},
            after_metrics={"waiting": 1, "j2": 1},
            observed_effects={"cache_hit_rate": 0.1},
        )
        ctl.history.record(row)
        with patch.object(
            ctl.agent,
            "propose_online",
            return_value=proposal(DEFAULT | {"schedule_policy": "spf"}, "trial"),
        ) as m:
            ctl.propose(view(), [row])
        ctx = m.call_args.args[0]
        self.assertTrue(set(ctx["E"]) <= OUTCOMES)
        for key in ("history", "reflection"):
            self.assertEqual(ctx[key][0]["after_metrics"], {"j2": 1})
            self.assertNotIn("hidden", json.dumps(ctx[key]))
            self.assertNotIn("L_out_diag", ctx[key][0])
        self.assertTrue(set(ctx["metric_names"]) <= OUTCOMES)

    def test_no_history_preserves_episode_reflection(self):
        self.ctl.k = 0
        self.ctl.reason = "arrival_drift"
        row = dict(slo_profile=120, W_6d=[0] * 6, tried_cfg=DEFAULT)
        self.ctl.history.record(row)
        with patch.object(
            self.ctl.agent,
            "propose_online",
            return_value=proposal(DEFAULT | {"schedule_policy": "spf"}, "trial"),
        ) as m:
            self.ctl.propose(view(), [row])
        ctx = m.call_args.args[0]
        self.assertEqual(ctx["history"], [])
        self.assertEqual(ctx["reflection"], [row])

    def test_no_watchdog_keeps_engine_checks(self):
        self.ctl.watchdog = False
        self.ctl.view = Mock()
        self.ctl.block(DEFAULT, view(), "New1")
        self.ctl.view.assert_not_called()
        self.assertEqual(self.io.wait.call_count, 8)
        self.io.wait.side_effect = EngineError("engine down")
        with self.assertRaises(EngineError):
            self.ctl.block(DEFAULT, view(), "New1")

    def test_no_switchback_scores_original_parts_on_drift(self):
        self.ctl.switchback = False
        self.ctl.block = Mock()
        self.ctl.view = lambda parts, *_: (
            view(score(j=0.5), coord=1) if parts[0][0] else view()
        )
        decision, _, _ = self.ctl.evaluate(
            ((0, 105),), ((120, 225),), DEFAULT, DEFAULT | {"schedule_policy": "spf"}
        )
        self.assertEqual(decision, "gain")
        self.ctl.block.assert_not_called()

    def test_http_call_accounting_includes_failures(self):
        import requests

        calls = []
        agent = Agent("gpt", on_call=calls.append)
        response = Mock(status_code=200)
        response.json.return_value = {
            "choices": [{"message": {"content": "{}"}}],
            "usage": {"prompt_tokens": 97, "completion_tokens": 18},
        }
        with patch("requests.post", side_effect=[requests.Timeout(), response]):
            with self.assertRaises(requests.Timeout):
                agent.propose({})
            agent.propose({})
        self.assertIsNone(calls[0]["prompt_tokens"])
        self.assertEqual(calls[1]["completion_tokens"], 18)
        self.assertEqual(calls[1]["prompt_tokens"], 97)
        self.assertTrue(all(r["latency_ms"] >= 0 for r in calls))


class BaselineTests(unittest.TestCase):
    def test_heuristic_rules_and_dedup(self):
        agent = Heuristic()
        e = dict(
            counts=score(token=500).counts,
            running=32,
            j2=0.7,
            cache_capture_gap=0,
            eviction_count=0,
            waiting_first=0,
            waiting_last=9,
        )
        ctx = dict(
            current=DEFAULT, W_6d=[0, 0, 0, 0.55, 0, 0], E=e, excluded=[], startup={}
        )
        pick = lambda: agent.propose_online(ctx, None)["candidate_config"]
        first = pick()
        self.assertEqual(first["chunked_prefill_size"], 2048)
        ctx["excluded"] = [first]
        self.assertNotEqual(pick(), first)
        ctx.update(current=DEFAULT | {"chunked_prefill_size": 1024}, excluded=[])
        self.assertFalse(pick()["enable_mixed_chunk"])
        e["counts"] = score(ttft=900).counts
        self.assertEqual(pick()["schedule_policy"], "hrrn")
        ctx["current"] = ctx["current"] | {"schedule_policy": "hrrn"}
        self.assertEqual(pick()["schedule_policy"], "fcfs")
        ctx["current"] = DEFAULT
        e.update(counts=score().counts, cache_capture_gap=0.2, eviction_count=8)
        self.assertEqual(
            (pick()["radix_eviction_policy"], pick()["max_running_requests"]),
            ("lfu", 32),
        )
        e.update(counts=score(ret=800).counts, cache_capture_gap=0)
        self.assertEqual(pick()["max_running_requests"], 64)

    def test_ucb_uses_scalar_rewards_and_exclusions(self):
        agent = Bandit()
        self.assertEqual(len({tuple(sorted(c.items())) for c in ARMS.values()}), 16)
        ctx = dict(current=DEFAULT, W_6d=[0] * 6, excluded=[], startup={})
        pick = lambda: agent.propose_online(ctx, None)["candidate_config"]
        first = pick()
        agent.observe(first, ctx["W_6d"], scalar_reward(score(token=500)))
        self.assertNotEqual(pick(), first)
        second = pick()
        agent.observe(second, ctx["W_6d"], scalar_reward(score(j=0.1)))
        self.assertEqual(pick(), second)
        ctx["excluded"] = [first, second]
        self.assertNotIn(pick(), ctx["excluded"])

    def test_oracle_boundaries(self):
        names = ("A", "B", "C_pressure", "D_stable", "A2")
        stages = [
            dict(name=k, seconds=(i * 720, (i + 1) * 720)) for i, k in enumerate(names)
        ]
        plan = oracle_schedule(stages, "spf16")
        self.assertEqual([t for t, c in plan], [0, 720, 1440, 2160, 2880])
        self.assertEqual(
            [c["schedule_policy"] for t, c in plan],
            ["hrrn", "spf", "fcfs", "fcfs", "hrrn"],
        )
        self.assertEqual(plan[3][1]["max_running_requests"], 64)


if __name__ == "__main__":
    unittest.main()
