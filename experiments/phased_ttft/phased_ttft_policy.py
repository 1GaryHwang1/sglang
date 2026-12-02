"""Experiment-only phase changes for the frozen baseline scheduler.

The benchmark publishes its monotonic measurement epoch after warmup/flush.
Call maybe_switch_phase before the scheduler constructs its next batch.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import time

logger = logging.getLogger(__name__)
PHASES = (
    ("low", "shortest-prefill-first"),
    ("medium", "hrrn"),
    ("high", "uniboost-ada"),
)


class PhasePolicySwitcher:
    def __init__(self, config):
        self.clock_path = Path(config["clock_path"])
        self.events_path = Path(config["events_path"])
        self.phase_seconds = config["phase_seconds"]
        self.epoch = None
        self.phase_index = -1

    def tick(self, scheduler, running_batch, last_batch):
        if self.epoch is None:
            if not self.clock_path.exists():
                return
            self.epoch = json.loads(self.clock_path.read_text())["monotonic"]
        elapsed = time.perf_counter() - self.epoch
        index = min(int(elapsed // self.phase_seconds), len(PHASES) - 1)
        if index == self.phase_index:
            return
        if index != self.phase_index + 1:
            raise RuntimeError("Scheduler missed a complete experiment phase")

        from sglang.srt.managers.schedule_policy import CacheAwarePolicy
        from sglang.srt.runtime_context import get_context

        phase, label = PHASES[index]
        target = "uniboost" if label == "uniboost-ada" else label
        policy = scheduler.policy
        old = policy.policy.value
        if target == "uniboost":
            # Start adaptation when this policy becomes active. Requests already
            # in flight can contribute a finish sample after the switch.
            policy._init_uniboost(True, lambda: scheduler.forward_ct)
        policy.policy = CacheAwarePolicy(target)
        scheduler.schedule_policy = target
        scheduler.request_retirer.release_observer = (
            policy.uniboost_gamma_ada.record_finish if target == "uniboost" else None
        )
        get_context().override(
            "experiment.phased_ttft", schedule_policy=target,
            enable_uniboost_gamma_ada=target == "uniboost",
        )
        self.phase_index = index
        record = {
            "phase": phase, "policy": label, "old_policy": old,
            "engine_policy": target, "target_elapsed_s": index * self.phase_seconds,
            "actual_elapsed_s": elapsed,
            "scheduler_step": scheduler.forward_ct,
            "waiting": len(scheduler.waiting_queue),
            "running": len(running_batch.reqs),
            "last_batch_requests": len(last_batch.reqs) if last_batch else 0,
            "pending_results": len(getattr(scheduler, "result_queue", ())),
            "chunked_rid": scheduler.chunked_req.rid if scheduler.chunked_req else None,
            "processed_tokens": scheduler.processed_tokens_counter,
        }
        with self.events_path.open("a") as output:
            output.write(json.dumps(record) + "\n")
        logger.info("TTFT phase policy applied: %s", json.dumps(record))


def maybe_switch_phase(scheduler, running_batch, last_batch):
    config_path = os.environ.get("SGLANG_TTFT_PHASE_CONFIG")
    if not config_path:
        return
    switcher = getattr(scheduler, "_ttft_phase_switcher", None)
    if switcher is None:
        switcher = PhasePolicySwitcher(json.loads(Path(config_path).read_text()))
        scheduler._ttft_phase_switcher = switcher
    switcher.tick(scheduler, running_batch, last_batch)
