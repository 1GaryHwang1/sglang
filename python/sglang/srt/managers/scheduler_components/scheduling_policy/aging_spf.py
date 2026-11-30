"""Shortest uncached prefill first, with aging and an overdue FIFO group.

Register this file at runtime and switch to ``aging-spf``. Ordinary requests
use uncached_tokens / (1 + age / 5s); requests aged at least 15s take precedence
in original enqueue order. User priority, when enabled, remains the first key.

This policy only ranks waiting requests. Normal chunk continuation and resource
admission stay with the engine, so the protection threshold is not a TTFT bound.
The original enqueue timestamp survives admission, chunk execution and retraction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import (
    MatchPrefixParams,
    zero_match_result,
)
from sglang.srt.mem_cache.radix_cache import RadixKey

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.managers.scheduler_components.schedule_events import (
        SchedulingEngineView,
    )
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


@dataclass
class PolicyData:
    aging_seconds: float = 5.0
    max_wait_seconds: float = 15.0


@dataclass
class RequestData:
    first_enqueued_at: float


def initialize_policy() -> PolicyData:
    return PolicyData()


def initialize_request(req: Req) -> RequestData:
    return RequestData(
        first_enqueued_at=req.time_stats.wait_queue_entry_time or time.perf_counter()
    )


def enable(req: Req, request_data: dict[str, RequestData]) -> None:
    # Registration can initialize a grammar-queued request before first enqueue.
    request_data[req.rid] = initialize_request(req)


def rank(
    waiting_queue: list[Req],
    engine_view: SchedulingEngineView,
    request_data: dict[str, RequestData],
    policy_data: PolicyData,
) -> None:
    if not waiting_queue:
        return

    cache = engine_view.tree_cache
    if not cache.disable:
        for req in waiting_queue:
            _match_prefix_for_req(cache, req)
    now = time.perf_counter()

    def sort_key(req: Req):
        entered = request_data[req.rid].first_enqueued_at
        waited = max(0.0, now - entered)
        matched = 0 if cache.disable else req.num_matched_prefix_tokens
        uncached = max(1, len(req.origin_input_ids) + len(req.output_ids) - matched)
        score = uncached / (1 + waited / policy_data.aging_seconds)
        overdue = waited >= policy_data.max_wait_seconds
        priority = (
            req.priority * (1 if engine_view.schedule_low_priority_values_first else -1)
            if engine_view.enable_priority_scheduling
            else 0
        )
        return priority, not overdue, entered if overdue else score, entered, req.rid

    waiting_queue.sort(key=sort_key)


def _match_prefix_for_req(tree_cache: BasePrefixCache, req: Req) -> None:
    """Refresh prefix facts without allocating or locking KV memory."""
    token_ids = req.origin_input_ids + req.output_ids
    tail = tree_cache.swa_reprefill_tail_tokens()
    limit = max(0, len(token_ids) - tail) if tail else None
    result = tree_cache.match_prefix(
        MatchPrefixParams(
            key=RadixKey(
                token_ids=token_ids,
                extra_key=req.extra_key,
                limit=limit,
                cache_salt=req.cache_salt,
            ),
            cow_mamba=False,
            req=req,
        )
    )
    if envs.SGLANG_RADIX_FORCE_MISS.get():
        result = zero_match_result(tree_cache, result, extra_key=req.extra_key)
    req.prefix_indices = result.device_indices
    req.last_node = result.last_device_node
    req.last_host_node = result.last_host_node
    req.best_match_node = result.best_match_node
    req.host_hit_length = result.host_hit_length
    req.swa_host_hit_length = result.swa_host_hit_length
    req.mamba_host_hit_length = result.mamba_host_hit_length
    req.num_matched_prefix_tokens = min(
        len(req.prefix_indices) + req.host_hit_length,
        req._compute_max_prefix_len(len(token_ids)),
    )
    req.swa_branching_seqlen = result.swa_branching_seqlen
    if result.mamba_branching_seqlen is not None:
        req.mamba_branching_seqlen = result.mamba_branching_seqlen
    if result.cache_protected_len is not None:
        req.kv.cache_protected_len = result.cache_protected_len
