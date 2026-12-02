"""Runtime schedule policy register."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from sglang.srt.managers.io_struct import (
    SchedulePolicyRegisterReqInput,
    SchedulePolicyRegisterReqOutput,
)
from sglang.srt.managers.scheduler_components.schedule_events import (
    SchedulingEvent,
)
from sglang.srt.observability.scheduling_state import PolicySnapshot

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)


def handle_schedule_policy_register(
    scheduler: Scheduler, recv_req: SchedulePolicyRegisterReqInput
) -> SchedulePolicyRegisterReqOutput:
    """Register the scheduler's policy at runtime. The instance do not need to be
    idle."""
    register_policy_name = recv_req.policy_name.strip().lower()
    module_name = None

    def _fail(msg: str) -> SchedulePolicyRegisterReqOutput:
        logger.warning(
            "Schedule policy %s register rejected: %s", register_policy_name, msg
        )
        return SchedulePolicyRegisterReqOutput(
            success=False,
            message=msg,
            new_register_schedule_policy=register_policy_name,
        )

    if recv_req.window_token is not None:
        state = scheduler.scheduling_state
        if (
            state is None or state.shadow is None
            or not state.shadow.accepts(recv_req.window_token)
        ):
            return _fail("window decision expired or current policy changed")

    if scheduler._schedule_policy_register_in_progress:
        return _fail("another schedule policy register is already in progress")

    if not register_policy_name:
        return _fail("policy_name must not be empty")

    scheduler._schedule_policy_register_in_progress = True

    try:
        path = Path(recv_req.register_path).resolve(strict=True)
        if not path.is_file() or path.suffix != ".py":
            raise ValueError("register_path must point to a Python file")

        if register_policy_name in scheduler.policy.policy_registry:
            existing = scheduler.policy.policy_registry[register_policy_name].snapshot()
            if (
                recv_req.source_sha256 is not None
                and existing.version == recv_req.source_sha256
                and existing.source_ref == f"{path}:{recv_req.rank_fn_name}"
            ):
                return SchedulePolicyRegisterReqOutput(
                    success=True,
                    message="already registered",
                    new_register_schedule_policy=register_policy_name,
                )
            raise ValueError(f"Policy name already registered: {register_policy_name}")

        if not recv_req.register_path.strip():
            raise ValueError("register_path must not be empty")

        module_name = f"_sglang_schedule_policy_{register_policy_name}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load Python module: {path}")

        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        source = path.read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        if recv_req.source_sha256 is not None and digest != recv_req.source_sha256:
            raise ValueError("Policy source differs from the evaluated version")
        exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)

        rank_fn = getattr(module, recv_req.rank_fn_name, None)
        if not callable(rank_fn):
            raise ValueError(f"{recv_req.rank_fn_name!r} is missing or is not callable")

        initialize_request_fn = getattr(module, "initialize_request", None)
        initialize_policy_fn = getattr(module, "initialize_policy", None)
        hooks = {
            event: getattr(module, event.value)
            for event in SchedulingEvent
            if hasattr(module, event.value)
        }

        # Only explicitly published configuration goes into the agent snapshot.
        parameters = getattr(module, "POLICY_PARAMETERS", {})
        if not isinstance(parameters, dict):
            raise ValueError("POLICY_PARAMETERS must be a JSON object")
        snapshot = PolicySnapshot(
            name=register_policy_name,
            version=digest,
            source_ref=f"{path}:{recv_req.rank_fn_name}",
            parameters=json.loads(json.dumps(parameters, allow_nan=False)),
        )

        if scheduler.enable_overlap:
            while scheduler.result_queue:
                batch, result = scheduler.result_queue.popleft()
                scheduler.process_batch_result(batch, result)

        scheduler.policy.engine_view = scheduler.get_scheduling_engine_view(scheduler.running_batch)

        scheduler.policy.register(
            register_policy_name,
            rank_fn,
            initialize_request_fn=initialize_request_fn,
            initialize_policy_fn=initialize_policy_fn,
            registered_snapshot=snapshot,
            hooks=hooks,
        )

        entry = scheduler.policy.policy_registry[register_policy_name]

        try:
            if entry.initialize_request_fn is not None:
                live_reqs = set(scheduler.waiting_queue)
                live_reqs.update(scheduler.collect_inflight_reqs())
                live_reqs.update(scheduler.grammar_manager.grammar_queue)

                if scheduler.chunked_req is not None:
                    live_reqs.add(scheduler.chunked_req)

                for req in sorted(live_reqs, key =lambda req: req.rid):
                    if not req.finished():
                        entry.initialize_request(
                            req,
                            engine_view=scheduler.policy.engine_view,
                        )
        except Exception:
            scheduler.policy.policy_registry.pop(register_policy_name)
            raise

        logger.info("Registered custom schedule policy: %s", register_policy_name)
        return SchedulePolicyRegisterReqOutput(
            success=True,
            message="ok",
            new_register_schedule_policy=register_policy_name,
        )
    except Exception as e:
        if module_name is not None:
            sys.modules.pop(module_name, None)

        logger.exception("Failed to register schedule policy: %s", register_policy_name)
        return SchedulePolicyRegisterReqOutput(
            success=False,
            message=str(e),
            new_register_schedule_policy=register_policy_name,
        )
    finally:
        scheduler._schedule_policy_register_in_progress = False
