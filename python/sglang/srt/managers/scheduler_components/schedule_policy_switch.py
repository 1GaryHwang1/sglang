"""Runtime schedule policy switch."""

from __future__ import annotations

import json
import logging
import os
from typing import TYPE_CHECKING

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.io_struct import (
    SchedulePolicySwitchReqInput,
    SchedulePolicySwitchReqOutput,
)
from sglang.srt.mem_cache.evict_policy import EvictionStrategy
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.srt.mem_cache.utils import get_eviction_strategy
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.runtime_context import get_context, get_memory, get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)


def record_waiting_snapshot(
    scheduler: Scheduler,
    *,
    switch_id: int,
    phase: str,
    new_schedule_policy: str,
) -> None:
    """Check whether the hot-switching function for statistical monitoring is working properly."""
    path = os.environ.get("SGLANG_SCHEDULE_SWITCH_TRACE")
    if not path:
        return

    record = {
        "switch_id": switch_id,
        "phase": phase,
        "policy": scheduler.policy.policy.name,
        "new_schedule_policy": new_schedule_policy,
        "waiting": [
            {
                "rid": req.rid,
                "max_new_tokens": req.sampling_params.max_new_tokens,
                "enqueue_time": req.time_stats.wait_queue_entry_time,
            }
            for req in scheduler.waiting_queue
        ],
    }

    try:
        with open(path, "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        logger.exception("Failed to write scheduling snapshot")


def current_knobs(scheduler: Scheduler) -> dict:
    return {
        "chunked_prefill_size": scheduler.chunked_prefill_size,
        "max_prefill_tokens": scheduler.max_prefill_tokens,
        "max_running_requests": scheduler.get_running_request_limit(),
        "enable_mixed_chunk": scheduler.is_mixed_chunk,
        "radix_eviction_policy": get_memory().radix_eviction_policy,
    }


def _validate_knobs(
    scheduler: Scheduler, target: dict, changes: dict
) -> EvictionStrategy | None:
    """Prepare any new eviction strategy before publishing the settings."""
    parallel = get_parallel()
    if (
        max(parallel.tp_size, parallel.dp_size, parallel.pp_size) != 1
        or scheduler.disaggregation_mode != DisaggregationMode.NULL
        or not scheduler.is_generation
        or not scheduler.spec_algorithm.is_none()
        or scheduler.dllm_config is not None
    ):
        raise ValueError(
            "Scheduling knob updates require single-GPU ordinary generation"
        )
    if not changes:
        return None
    if (
        scheduler.scheduling_state is not None
        and scheduler.scheduling_state.shadow is not None
    ):
        raise ValueError("Shadow evaluation uses fixed scheduler budgets")
    chunk = target["chunked_prefill_size"]
    if "chunked_prefill_size" in changes:
        if not scheduler.startup_chunked_prefill_size:
            raise ValueError("Chunked prefill was disabled at startup")
        if (
            not (0 < chunk <= scheduler.startup_chunked_prefill_size)
            or chunk % scheduler.page_size
        ):
            raise ValueError(
                f"chunked_prefill_size must be a multiple of {scheduler.page_size} "
                f"in [1, {scheduler.startup_chunked_prefill_size}]"
            )
    if not 0 < target["max_prefill_tokens"] <= scheduler.startup_max_prefill_tokens:
        raise ValueError(
            f"max_prefill_tokens must be in [1, {scheduler.startup_max_prefill_tokens}]"
        )
    if (
        "max_running_requests" in changes
        and target["max_running_requests"] > parallel.pp_max_micro_batch_size
    ):
        raise ValueError(
            f"max_running_requests exceeds pp_max_micro_batch_size ({parallel.pp_max_micro_batch_size})"
        )
    if not 0 < target["max_running_requests"] <= scheduler.max_running_requests:
        raise ValueError(
            f"max_running_requests must be in [1, {scheduler.max_running_requests}]"
        )
    if changes.get("enable_mixed_chunk"):
        if not chunk:
            raise ValueError("Mixed batching requires chunked prefill")
        runner = scheduler.tp_worker.model_runner.prefill_cuda_graph_runner
        if (
            runner is not None
            and not isinstance(runner, EagerRunner)
            and (getattr(runner, "prefill_backend_name", None) != Backend.BREAKABLE)
        ):
            raise ValueError(
                "Mixed batching requires a breakable prefill graph or eager prefill"
            )
    if "radix_eviction_policy" in changes:
        name = target["radix_eviction_policy"]
        if name not in ("lru", "lfu") or get_memory().radix_eviction_policy not in (
            "lru",
            "lfu",
        ):
            raise ValueError("Runtime eviction switching supports LRU and LFU")
        if not isinstance(
            getattr(scheduler.tree_cache, "tree_core", None), UnifiedTreeCore
        ):
            raise ValueError(
                "Runtime eviction switching requires the Python Unified Radix Tree"
            )
        return get_eviction_strategy(name)
    return None


def handle_schedule_policy_switch(
    scheduler: Scheduler, recv_req: SchedulePolicySwitchReqInput
) -> SchedulePolicySwitchReqOutput:
    """Publish one validated configuration between scheduler iterations."""
    old_policy = scheduler.policy.policy.name
    old_knobs = current_knobs(scheduler)
    old_config = {"new_schedule_policy": old_policy, **old_knobs}
    name = (
        old_policy
        if recv_req.new_schedule_policy is None
        else recv_req.new_schedule_policy.strip().lower()
    )
    supplied = {
        k: getattr(recv_req, k) for k in old_knobs if getattr(recv_req, k) is not None
    }
    changes = {k: v for k, v in supplied.items() if v != old_knobs[k]}
    target = old_knobs | changes

    def fail(message: str) -> SchedulePolicySwitchReqOutput:
        return SchedulePolicySwitchReqOutput(
            success=False,
            message=message,
            old_schedule_policy=old_policy,
            new_schedule_policy=name,
            old_config=old_config,
        )

    if recv_req.new_schedule_policy is None and not supplied:
        return fail("Supply a policy or at least one scheduling knob")
    if scheduler._schedule_policy_switch_in_progress:
        return fail("another schedule policy switch is already in progress")
    if recv_req.window_token is None and (
        recv_req.restore_previous
        or recv_req.target_version is not None
        or recv_req.target_source_ref is not None
    ):
        return fail("a version-checked rollout requires a window token")

    try:
        entry = scheduler.policy._validate_and_adjust_policy(name, scheduler.tree_cache)
        # Multi-rank requests must reject everywhere, including ranks already
        # at the target configuration.
        eviction = _validate_knobs(scheduler, target, changes) if supplied else None
    except ValueError as exc:
        return fail(str(exc))

    shadow = None
    if recv_req.window_token is not None:
        state = scheduler.scheduling_state
        shadow = state.shadow if state is not None else None
        if shadow is None or not shadow.accepts(recv_req.window_token):
            return fail("window decision expired or current policy changed")
        if entry.name != name:
            return fail("target policy is unavailable with this cache configuration")
        snapshot = entry.snapshot()
        if recv_req.target_version is not None and (
            snapshot.version != recv_req.target_version
            or snapshot.source_ref != recv_req.target_source_ref
        ):
            return fail("target policy version or source changed")
        if recv_req.target_version is None and entry.registered_snapshot is not None:
            return fail("expected an engine-provided target policy")
        if recv_req.restore_previous and snapshot != shadow.previous:
            return fail("rollback target is no longer the retained version")
        prior = scheduler.policy.policy.snapshot()

    policy_changed = entry.name != old_policy
    updates = dict(changes)
    if policy_changed:
        updates["schedule_policy"] = entry.name

    if updates:
        scheduler._schedule_policy_switch_in_progress = True
        try:
            # override validates every bag and leaf before its first write.
            try:
                get_context().override("scheduler.schedule_policy_switch", **updates)
            except ValueError as exc:
                return fail(str(exc))
            if policy_changed:
                scheduler._schedule_policy_switch_sequence += 1
                switch_id = scheduler._schedule_policy_switch_sequence
                record_waiting_snapshot(
                    scheduler,
                    switch_id=switch_id,
                    phase="before_switch",
                    new_schedule_policy=entry.name,
                )
                scheduler.policy.policy = entry
                scheduler.schedule_policy = entry.name
                scheduler._pending_policy_switch_snapshot = (switch_id, entry.name)
            if eviction is not None:
                scheduler.tree_cache.tree_core.eviction_strategy = eviction
            if changes:
                scheduler.chunked_prefill_size = target["chunked_prefill_size"]
                scheduler.max_prefill_tokens = target["max_prefill_tokens"]
                scheduler.is_mixed_chunk = target["enable_mixed_chunk"]
                if "max_running_requests" in changes:
                    scheduler.running_request_limit = target["max_running_requests"]
                # last_batch may become running_batch during the next extend merge.
                for batch in (scheduler.running_batch, scheduler.last_batch):
                    if batch is not None:
                        batch.batch_is_full = False
            if policy_changed and scheduler.scheduling_state is not None:
                scheduler.scheduling_state.record_policy_change(entry.snapshot())
                if shadow is not None and not recv_req.restore_previous:
                    shadow.previous = prior
            logger.info("Updated scheduler configuration: %s", updates)
        finally:
            scheduler._schedule_policy_switch_in_progress = False
    return SchedulePolicySwitchReqOutput(
        success=True,
        message="ok" if updates else "already in target configuration",
        old_schedule_policy=old_policy,
        new_schedule_policy=entry.name,
        old_config=old_config,
        new_config={"new_schedule_policy": entry.name, **target},
    )
