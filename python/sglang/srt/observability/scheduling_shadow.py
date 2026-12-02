"""Collect closed window deltas for an isolated, CPU-only scheduling evaluator."""

from __future__ import annotations

import json
import logging
import multiprocessing
import secrets
import time
from array import array
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from pkgutil import resolve_name
from queue import Full
from typing import TYPE_CHECKING, Callable, Sequence

if TYPE_CHECKING:
    from sglang.srt.debug_utils.schedule_simulator.ttft import Config, WorkloadRequest
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.observability.scheduling_rollout import SchedulingRollout
    from sglang.srt.observability.scheduling_state import (
        PolicySnapshot,
        SchedulingStateSnapshot,
    )


@dataclass
class WindowDelta:
    arrivals: list[tuple[int, float, array, int]] = field(default_factory=list)
    outputs: dict[int, array] = field(default_factory=dict)
    switches: list[tuple[float, PolicySnapshot]] = field(default_factory=list)
    window_token: str | None = None
    builtin_names: tuple[str, ...] | None = None
    previous: PolicySnapshot | None = None
    activated_at: float | None = None
    post_switch_ttft: list[tuple[int, float]] = field(default_factory=list)


class SchedulingShadow:
    """Copy each admitted prompt and terminal output once on the scheduler thread."""

    def __init__(
        self, config_path: str, *, tp_size: int = 1, builtin_names=None, **limits
    ):
        settings = json.loads(Path(config_path).read_text())
        self.online = "online" in settings
        self.builtin_names = builtin_names
        if self.online and tp_size != 1:
            raise ValueError("Online rollout currently uses one scheduler rank (TP=1)")
        self.previous: PolicySnapshot | None = None
        self.activated_at: float | None = None
        self.window_token: str | None = None
        self.expires_at = 0.0
        context = multiprocessing.get_context("spawn")
        self.queue = context.Queue(maxsize=2)
        self.worker = context.Process(
            target=_run_worker, args=(self.queue, settings, limits), daemon=True
        )
        self.worker.start()
        self.delta = WindowDelta()
        self.live: dict[str, int] = {}
        self.sequence = 0
        self.enabled = True

    def arrive(self, req: Req, now: float) -> None:
        if self.enabled and req.rid not in self.live:
            # IDs in a replay identify lifecycles, even when a client reuses an ID.
            index = self.sequence
            self.sequence += 1
            self.live[req.rid] = index
            self.delta.arrivals.append(
                (
                    index,
                    now,
                    array("q", req.origin_input_ids),
                    req.sampling_params.max_new_tokens,
                )
            )

    def finish(self, req: Req) -> None:
        index = self.live.pop(req.rid, None)
        if index is not None:
            ids = (
                req.output_ids_through_stop
                if req.sampling_params.max_new_tokens
                else ()
            )
            self.delta.outputs[index] = array("q", ids)

    def policy_change(self, policy: PolicySnapshot, now: float) -> None:
        if self.enabled:
            self.delta.switches.append((now, policy))
            self.previous = None
            self.window_token = None
            self.activated_at = now
            self.delta.post_switch_ttft.clear()

    def accepts(self, token: str) -> bool:
        return (
            self.enabled
            and token == self.window_token
            and time.perf_counter() < self.expires_at
        )

    def first_token(self, received_at: float, bucket: int, ttft_ms: float) -> None:
        if (
            self.enabled
            and self.previous is not None
            and received_at >= self.activated_at
        ):
            self.delta.post_switch_ttft.append((bucket, ttft_ms))

    def submit(
        self, snapshot: SchedulingStateSnapshot, start: float, end: float
    ) -> None:
        if not self.enabled:
            return
        try:
            if not self.worker.is_alive():
                raise RuntimeError(f"worker exited with code {self.worker.exitcode}")
            if self.online:
                self.window_token = secrets.token_hex(16)
                self.expires_at = end + (end - start)
                if self.builtin_names is not None:
                    self.delta.builtin_names = self.builtin_names()
                self.delta.window_token = self.window_token
                self.delta.previous = self.previous
                self.delta.activated_at = self.activated_at
            self.queue.put_nowait((start, end, snapshot, self.delta))
            self.delta = WindowDelta()
        except (Full, RuntimeError) as exc:
            # Dropping a delta would invalidate every later replay's cache history.
            logging.getLogger(__name__).error(
                "Stopping shadow evaluation: %r (pending window limit 2)", exc
            )
            self.enabled = False
            self.previous = None
            self.live.clear()
            self.delta = WindowDelta()
            if self.worker.is_alive():
                self.worker.terminate()

    def close(self) -> None:
        if self.worker.is_alive():
            try:
                self.queue.put_nowait(None)
                self.worker.join(timeout=1)
            except Full:
                pass
            if self.worker.is_alive():
                self.worker.terminate()
                self.worker.join(timeout=1)
        self.queue.cancel_join_thread()
        self.queue.close()


class ShadowEvaluator:
    """The worker owns the replay history. Only aggregated metrics reach the proposer."""

    def __init__(
        self,
        config: Config,
        propose: Callable[[dict], Sequence[str]],
        min_gain_pct: float,
        rollout: SchedulingRollout | None = None,
    ):
        self.config = config
        self.propose = propose
        self.rollout = rollout
        self.min_gain_pct = min_gain_pct
        self.origin: float | None = None
        self.history: dict[int, WorkloadRequest] = {}
        self.pending: set[int] = set()
        self.switches: list[tuple[float, str]] = []
        self.unsupported_history: str | None = None

    def evaluate(
        self,
        start: float,
        end: float,
        snapshot: SchedulingStateSnapshot,
        delta: WindowDelta,
    ) -> dict:
        from sglang.srt.debug_utils.schedule_simulator.policy_selection import (
            select_window_policy,
        )
        from sglang.srt.debug_utils.schedule_simulator.ttft import (
            WorkloadRequest,
            compare_window,
        )

        if self.origin is None:
            self.origin = start
        start_ms = (start - self.origin) * 1000
        for when, policy in delta.switches:
            replay_name = policy.name
            if self.rollout is not None:
                try:
                    replay_name = self.rollout.replay_name(policy)
                except Exception as exc:
                    self.unsupported_history = f"{policy.name}@{policy.version}: {exc}"
            elif policy.source_ref and policy.source_ref.rpartition(":")[0].endswith(
                ".py"
            ):
                self.unsupported_history = (
                    f"runtime-registered policy {policy.name}@{policy.version}"
                )
            self.switches.append(((when - self.origin) * 1000, replay_name))
        for index, now, ids, budget in delta.arrivals:
            self.history[index] = WorkloadRequest(
                str(index), (now - self.origin) * 1000, ids, budget, budget
            )
            self.pending.add(index)
        for index, ids in delta.outputs.items():
            self.history[index] = replace(
                self.history[index], output_length=len(ids), output_ids=ids
            )
            self.pending.remove(index)

        observed = snapshot.to_dict()
        report = {
            "observed": observed,
            "estimated_output_lengths": len(self.pending),
        }
        if self.rollout is not None:
            action = self.rollout.check_window(report, delta, start, end)
            if action is not None:
                report["application"] = action
                return report
        if snapshot.policy is None or not delta.arrivals:
            report["reason"] = (
                "mixed_or_unknown_policy" if snapshot.policy is None else "empty_window"
            )
            return report

        if self.unsupported_history:
            report["reason"] = f"unsupported replay history: {self.unsupported_history}"
            return report

        incumbent = snapshot.policy.name
        replay_incumbent = self.switches[-1][1]

        def propose(references):
            proposals = self.propose(
                {
                    "observed": snapshot.to_dict(),
                    "simulated_references": {
                        (incumbent if name == replay_incumbent else name): asdict(value)
                        for name, value in references.items()
                    },
                    "objective": {
                        "min_mean_ttft_gain_pct": self.min_gain_pct,
                        "limits": "FCFS overall and per nonempty length bucket, all five TTFT metrics",
                    },
                }
            )

            if replay_incumbent == incumbent or isinstance(proposals, str):
                return proposals
            return [
                replay_incumbent if name == incumbent else name for name in proposals
            ]

        comparison = compare_window(
            self.history.values(),
            self.config,
            start_ms=start_ms,
            duration_ms=(end - start) * 1000,
            current_policy=replay_incumbent,
            history_policy=self.switches[0][1],
            history_switches=self.switches[1:],
            candidate_policies=propose,
            collect_candidate_errors=True,
            **({"resolve_rank": self.rollout.rank} if self.rollout is not None else {}),
        )
        if replay_incumbent != incumbent:
            metrics = dict(comparison.by_policy)
            metrics[incumbent] = metrics.pop(replay_incumbent)
            comparison = replace(
                comparison,
                current_policy=incumbent,
                by_policy=metrics,
                candidate_policies=tuple(
                    incumbent if name == replay_incumbent else name
                    for name in comparison.candidate_policies
                ),
            )
        report["simulated"] = {
            name: asdict(metrics) for name, metrics in comparison.by_policy.items()
        }
        report["decision"] = asdict(
            select_window_policy(comparison, min_gain_pct=self.min_gain_pct)
        )
        if self.rollout is not None:
            selected = report["decision"]["selected_policy"]
            if selected == snapshot.policy.name:
                report["application"] = {
                    "action": "keep",
                    "reason": report["decision"]["reason"],
                }
            else:
                report["application"] = self.rollout.switch(selected, delta, end)
        return report


def _run_worker(queue, settings, limits):
    from sglang.srt.debug_utils.schedule_simulator.ttft import TIMING_PROFILES

    config = replace(TIMING_PROFILES[settings["timing_profile"]], **limits)
    rollout = None
    if "online" in settings:
        from sglang.srt.observability.scheduling_rollout import SchedulingRollout

        rollout = SchedulingRollout(
            settings["online"], Path(settings["result_path"]).parent
        )
    evaluator = ShadowEvaluator(
        config,
        resolve_name(settings["proposer"]),
        settings.get("min_gain_pct", 5.0),
        rollout,
    )
    with Path(settings["result_path"]).open("a", buffering=1) as stream:
        while (item := queue.get()) is not None:
            start, end, snapshot, delta = item
            begin = time.perf_counter()
            try:
                report = evaluator.evaluate(start, end, snapshot, delta)
            except Exception as exc:
                logging.getLogger(__name__).exception("Shadow evaluation failed")
                report = {
                    "observed": snapshot.to_dict(),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            report["replay_config"] = {
                "timing_profile": settings["timing_profile"],
                **limits,
            }
            if rollout is not None:
                report["window_closed_monotonic_s"] = end
            report["window_start_ms"] = round((start - evaluator.origin) * 1000)
            finished = time.perf_counter()
            report["evaluation_s"] = finished - begin
            report["since_window_close_s"] = finished - end
            stream.write(json.dumps(report, allow_nan=False) + "\n")
