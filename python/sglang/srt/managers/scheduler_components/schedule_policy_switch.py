"""Runtime schedule policy switch."""


from __future__ import annotations

import json
import os

import logging
from typing import TYPE_CHECKING

from sglang.srt.managers.io_struct import (
    SchedulePolicySwitchReqInput, 
    SchedulePolicySwitchReqOutput,
)
from sglang.srt.runtime_context import get_context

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

def handle_schedule_policy_switch(scheduler: Scheduler, recv_req: SchedulePolicySwitchReqInput
) -> SchedulePolicySwitchReqOutput:
    """Switch the scheduler's policy at runtime. The instance do not need to be
    idle."""
    old_schedule_policy = scheduler.policy.policy.name
    new_schedule_policy = (recv_req.new_schedule_policy or "").lower()

    def _fail(msg: str) -> SchedulePolicySwitchReqOutput:
        logger.warning(
            "Schedule policy switch rejected (%s -> %s): %s", old_schedule_policy, new_schedule_policy, msg
        )
        return SchedulePolicySwitchReqOutput(
            success=False,
            message=msg,
            old_schedule_policy=old_schedule_policy,
            new_schedule_policy=new_schedule_policy,
        )

    if recv_req.window_token is None and (
        recv_req.restore_previous or recv_req.target_version is not None
        or recv_req.target_source_ref is not None
    ):
        return _fail("a version-checked rollout requires a window token")
    shadow = None
    if recv_req.window_token is not None:
        state = scheduler.scheduling_state
        shadow = state.shadow if state is not None else None
        if shadow is None or not shadow.accepts(recv_req.window_token):
            return _fail("window decision expired or current policy changed")
        entry = scheduler.policy.policy_registry.get(new_schedule_policy)
        if entry is None:
            return _fail("target policy is not registered")
        target = entry.snapshot()
        if recv_req.target_version is not None and (
            target.version != recv_req.target_version
            or target.source_ref != recv_req.target_source_ref
        ):
            return _fail("target policy version or source changed")
        if recv_req.target_version is None and entry.registered_snapshot is not None:
            return _fail("expected an engine-provided target policy")
        if recv_req.restore_previous and target != shadow.previous:
            return _fail("rollback target is no longer the retained version")
        try:
            effective = scheduler.policy._validate_and_adjust_policy(
                new_schedule_policy, scheduler.tree_cache
            )
        except ValueError as exc:
            return _fail(str(exc))
        if effective is not entry:
            return _fail("target policy is unavailable with this cache configuration")
        prior = scheduler.policy.policy.snapshot()

    if scheduler._schedule_policy_switch_in_progress:
        return _fail("another schedule policy switch is already in progress") 
    
    if new_schedule_policy == old_schedule_policy:
        return SchedulePolicySwitchReqOutput(
            success=True,
            message="already in target policy",
            old_schedule_policy=old_schedule_policy,
            new_schedule_policy=new_schedule_policy,
        )

    scheduler._schedule_policy_switch_sequence += 1
    switch_id = scheduler._schedule_policy_switch_sequence

    record_waiting_snapshot(
        scheduler=scheduler,
        switch_id=switch_id,
        phase="before_switch",
        new_schedule_policy=new_schedule_policy,
    )

    scheduler._schedule_policy_switch_in_progress = True

    try:
        scheduler.policy.activate(new_schedule_policy)
        new_schedule_policy = scheduler.policy.policy.name
        scheduler.schedule_policy = new_schedule_policy
        get_context().override(
            "scheduler.schedule_policy_switch", 
            schedule_policy=new_schedule_policy,
        )
        if scheduler.scheduling_state is not None:
            scheduler.scheduling_state.record_policy_change(
                scheduler.policy.policy.snapshot()
            )

        if shadow is not None and not recv_req.restore_previous:
            shadow.previous = prior

        scheduler._pending_policy_switch_snapshot = (
            switch_id,
            new_schedule_policy,
        )

        logger.info(
            "Schedule policy switch succeeded: %s -> %s", 
            old_schedule_policy, 
            new_schedule_policy,
        )

        return SchedulePolicySwitchReqOutput(
            success=True, 
            message="ok", 
            old_schedule_policy=old_schedule_policy, 
            new_schedule_policy=new_schedule_policy
        )
    except Exception as e:
        logger.critical(
                "Schedule policy switch (%s -> %s) failed; "
                "%s",
                old_schedule_policy,
                new_schedule_policy,
                e,
            )
        return _fail(f"schedule policy switch failed; restart required: {e}")
    finally:
        scheduler._schedule_policy_switch_in_progress = False
