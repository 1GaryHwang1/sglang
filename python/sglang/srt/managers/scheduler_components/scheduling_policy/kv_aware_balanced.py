"""Experimental KV-aware ranking with a weaker reward for long outputs.

This variant uses the square root of the remaining output budget as its reward.
All cost estimates and lifecycle hooks match kv_aware.py for a direct comparison.
Load this module through schedule_policy_register and select its registered name.
KV availability is an observation for ranking, not an admission reservation.
Output budgets estimate remaining decode length; they are not length predictions.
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
    # Relative cost of a decode token versus an uncached prefill token.
    decode_weight: float = 4.0
    # Convert estimated token-round occupancy to a token-cost penalty.
    occupancy_scale: float = 1024.0
    aging_seconds: float = 30.0
    max_wait_seconds: float = 120.0


@dataclass
class RequestData:
    first_enqueued_at: float
    preemptions: int = 0


def initialize_policy() -> PolicyData:
    return PolicyData()


def initialize_request(req: Req) -> RequestData:
    return RequestData(first_enqueued_at=req.time_stats.wait_queue_entry_time)


def enable(req: Req, request_data: dict[str, RequestData]) -> None:
    # Grammar-queue backfill may precede the first actual waiting-queue entry.
    request_data[req.rid] = initialize_request(req)


def on_preempt(req: Req, request_data: dict[str, RequestData]) -> None:
    # Keep the original wait baseline across retractions to avoid starvation.
    request_data[req.rid].preemptions += 1


def rank(
    waiting_queue: list[Req],
    engine_view: SchedulingEngineView,
    request_data: dict[str, RequestData],
    policy_data: PolicyData,
) -> None:
    """Balance output reward and first-token latency under KV pressure."""
    if not waiting_queue:
        return

    capacity = max(1, engine_view.kv_capacity_tokens)
    reclaimable = engine_view.kv_free_tokens + engine_view.kv_evictable_tokens
    pressure = min(1.0, max(0.0, 1.0 - reclaimable / capacity))
    # Evictable cache is reclaimable; count it as headroom, not active KV use.
    memory_weight = pressure / max(0.05, 1.0 - pressure)
    now = time.perf_counter()
    cache = engine_view.tree_cache
    if not cache.disable:
        for req in waiting_queue:
            _match_prefix_for_req(cache, req)

    def sort_key(req: Req):
        state = request_data[req.rid]
        entered = state.first_enqueued_at or req.time_stats.wait_queue_entry_time
        waited = max(0.0, now - entered)
        total_input = len(req.origin_input_ids) + len(req.output_ids)
        matched = 0 if cache.disable else req.num_matched_prefix_tokens
        uncached = max(1, total_input - matched)
        remaining = max(1, req.sampling_params.max_new_tokens - len(req.output_ids))

        # Charge long contexts more for decoding, including their cached prefix.
        decode_cost = policy_data.decode_weight * remaining * (1 + total_input / 8192)
        # Approximate incremental KV occupancy over the remaining decode rounds.
        occupancy = remaining * (uncached + remaining / 2)
        cost = (
            uncached
            + decode_cost
            + memory_weight * occupancy / policy_data.occupancy_scale
        )
        boost = 1 + waited / policy_data.aging_seconds + 0.25 * state.preemptions
        # Reduce the preference for long outputs while preserving KV penalties.
        score = boost * remaining**0.5 / cost

        # User priority remains the primary ordering constraint when enabled.
        priority = (
            req.priority * (1 if engine_view.schedule_low_priority_values_first else -1)
            if engine_view.enable_priority_scheduling
            else 0
        )
        overdue = waited >= policy_data.max_wait_seconds
        return (
            priority,
            not overdue,
            entered if overdue else -score,
            entered,
            req.rid,
        )

    waiting_queue.sort(key=sort_key)


def _match_prefix_for_req(tree_cache: BasePrefixCache, req: Req) -> None:
    """Refresh this module's cache inputs without allocating or locking KV."""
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
