"""CPU-only, logical-time TTFT simulation for a single prefill-first replica.

See ttft.md for the trace format, timing model and KV admission assumptions.
"""

from __future__ import annotations

import argparse
import json
import math
from array import array
from bisect import bisect_left
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from itertools import chain
from pathlib import Path
from pkgutil import resolve_name
from types import SimpleNamespace
from typing import Callable, Iterable, Sequence

from sglang.srt.debug_utils.schedule_simulator.policy_selection import select_window_policy
from sglang.srt.debug_utils.schedule_simulator.uniboost import SimulatedUniBoost
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import SchedulePolicy
from sglang.srt.managers.scheduler_components.schedule_events import (
    SchedulingEngineView,
    SchedulingEvent,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode
from sglang.srt.observability.scheduling_state import (
    INPUT_TOKEN_BOUNDS,
    SchedulingStateCollector,
    SchedulingStateSnapshot,
    TTFTStats,
)
from sglang.srt.sampling.sampling_params import SamplingParams

POLICIES = (
    "fcfs",
    "lpm",
    "lof",
    "shortest-prefill-first",
    "hrrn",
    "uniboost",
    "uniboost-ada",
)
EVICTIONS = ("lru", "lfu", "fifo", "mru")


@dataclass(frozen=True)
class WorkloadRequest:
    rid: str
    arrival_ms: float
    input_ids: Sequence[int]
    output_length: int
    max_new_tokens: int | None = None
    output_ids: Sequence[int] | None = None

    def __post_init__(self):
        if not math.isfinite(self.arrival_ms) or self.arrival_ms < 0:
            raise ValueError(f"{self.rid}: invalid arrival time")
        if not isinstance(self.output_length, int) or self.output_length < 0:
            raise ValueError(f"{self.rid}: invalid output_length")
        if self.max_new_tokens is not None and (
            not isinstance(self.max_new_tokens, int)
            or self.max_new_tokens < self.output_length
        ):
            raise ValueError(f"{self.rid}: max_new_tokens must cover output_length")
        if self.output_ids is not None and (
            len(self.output_ids) != self.output_length
            or any(t < 0 for t in self.output_ids)
        ):
            raise ValueError(f"{self.rid}: invalid output_ids")
        if not len(self.input_ids) or any(t < 0 for t in self.input_ids):
            raise ValueError(f"{self.rid}: expected nonempty, nonnegative input_ids")


def load_trace(path: Path) -> list[WorkloadRequest]:
    """Read exact-token JSONL. Timestamps are milliseconds from trace start."""
    requests = []
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                ids = array("q", row["input_ids"])
                if row.get("input_length", len(ids)) != len(ids):
                    raise ValueError("input_length disagrees with input_ids")
                requests.append(
                    WorkloadRequest(
                        row["rid"],
                        row["timestamp"],
                        ids,
                        row["output_length"],
                        row.get("max_new_tokens"),
                        row.get("output_ids"),
                    )
                )
            except (KeyError, ValueError, TypeError, OverflowError) as e:
                raise ValueError(f"{path}:{line_number}: {e}") from e
    return requests


@dataclass(frozen=True)
class ContextDecodeTiming:
    base_ms: float
    per_request_ms: float
    per_context_token_ms: float

    def __call__(self, batch_size: int, context_tokens: int) -> float:
        return (
            self.base_ms
            + self.per_request_ms * batch_size
            + self.per_context_token_ms * context_tokens
        )


@dataclass(frozen=True)
class Config:
    prefill_tokens_per_second: float
    decode_batch_ms: float | Callable[[int], float] | ContextDecodeTiming
    kv_capacity: int = 131072
    prefill_budget: int = 4096
    max_running: int = 2048
    page_size: int = 1
    eviction: str = "lru"
    prefill_batch_ms: Callable[[int, int], float] | None = None

    def __post_init__(self):
        if (
            not math.isfinite(self.prefill_tokens_per_second)
            or self.prefill_tokens_per_second <= 0
        ):
            raise ValueError("prefill_tokens_per_second must be positive and finite")
        if not callable(self.decode_batch_ms) and (
            not math.isfinite(self.decode_batch_ms) or self.decode_batch_ms <= 0
        ):
            raise ValueError("decode_batch_ms must be positive and finite")
        if self.page_size <= 0 or self.max_running <= 0:
            raise ValueError("page_size and max_running must be positive")
        for size in (self.kv_capacity, self.prefill_budget):
            if size <= 0 or size % self.page_size:
                raise ValueError(
                    "kv_capacity and prefill_budget must be positive page multiples"
                )
        if self.eviction not in EVICTIONS:
            raise ValueError(f"Unsupported eviction policy: {self.eviction}")


def _qwen3_0_6b_3090ti_decode_ms(batch_size: int) -> float:
    """Decode launch interval fitted to the FCFS scheduler's decode moments."""
    return 5.416673149751535 + 0.3991823638320117 * batch_size


def _qwen3_0_6b_3090ti_prefill_ms(new_tokens: int, attention_pairs: int) -> float:
    return (
        14.015993541289255
        + 0.014012003189625721 * new_tokens
        + 0.0000034973276685733934 * attention_pairs
    )


TIMING_PROFILES = {
    "qwen3-0.6b-rtx3090ti": Config(
        prefill_tokens_per_second=20006.933990801877,
        decode_batch_ms=_qwen3_0_6b_3090ti_decode_ms,
    ),
    "qwen3-0.6b-rtx3090ti-context": Config(
        prefill_tokens_per_second=20006.933990801877,
        decode_batch_ms=ContextDecodeTiming(
            base_ms=2.1837301074010482,
            per_request_ms=0.023536446282985676,
            per_context_token_ms=0.0001221656977698181,
        ),
    ),
}
TIMING_PROFILES["qwen3-0.6b-rtx3090ti-prefill-decode"] = replace(
    TIMING_PROFILES["qwen3-0.6b-rtx3090ti-context"],
    prefill_batch_ms=_qwen3_0_6b_3090ti_prefill_ms,
)


@dataclass
class RequestResult:
    rid: str
    arrival_ms: float
    cached_tokens: int
    first_token_ms: float | None = None
    finished_ms: float | None = None
    output_tokens: int = 0


@dataclass
class Result:
    requests: dict[str, RequestResult] = field(default_factory=dict)
    windows: list[SchedulingStateSnapshot] = field(default_factory=list)
    prefill_tokens: int = 0
    evicted_tokens: int = 0
    duration_ms: float = 0.0

    def summary(self) -> dict:
        ttft = TTFTStats.from_samples(
            r.first_token_ms - r.arrival_ms
            for r in self.requests.values()
            if r.first_token_ms is not None
        )
        return dict(
            requests=len(self.requests),
            ttft=asdict(ttft),
            cached_tokens=sum(r.cached_tokens for r in self.requests.values()),
            prefill_tokens=self.prefill_tokens,
            evicted_tokens=self.evicted_tokens,
            duration_ms=self.duration_ms,
        )


class _TokenPool:
    """Token-slot accounting. RadixCache calls free_segment on evicted leaves."""

    device = "cpu"

    def __init__(self, capacity: int):
        self.free = capacity

    def free_segment(self, value, *, start_pos):
        self.free += len(value)


@dataclass
class _Active:
    req: Req
    node: TreeNode
    cached_length: int  # Shared, page-aligned, pinned in the tree.
    computed: int  # All KV computed, including privately held decode KV.
    peak: int  # Page-rounded admission reservation.


class _Simulation:
    def __init__(self, trace, policy: str, config: Config, warm_prefixes, rank_fn):
        self.config = config
        self.pool = _TokenPool(config.kv_capacity)
        self.tree = RadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=self.pool,
                page_size=config.page_size,
                eviction_policy=config.eviction,
            )
        )
        self.result = Result()
        self.promised = 0  # Unallocated slots already promised to active requests.
        for ids in warm_prefixes:
            self.seed_prefix(ids)
        self.result.evicted_tokens = 0
        view = SchedulingEngineView(
            tree_cache=self.tree,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            kv_capacity_tokens=config.kv_capacity,
            kv_free_tokens=self.pool.free,
            kv_evictable_tokens=self.tree.evictable_size(),
            running_reqs=(),
        )
        self.now = 0.0
        self.policy = SchedulePolicy("fcfs", view)
        self.stats = SchedulingStateCollector(
            start_time=0, on_window_closed=self.result.windows.append
        )
        self.uniboost_states: dict[str, SimulatedUniBoost] = {}
        self.activate(policy, rank_fn)
        self.incoming = deque(sorted(trace, key=lambda r: r.arrival_ms))
        self.inputs = {r.rid: r for r in self.incoming}
        if len(self.inputs) != len(self.incoming):
            raise ValueError("Duplicate request ID")
        self.private_token = {rid: -index for index, rid in enumerate(self.inputs, 1)}
        self.waiting: list[Req] = []
        self.running: list[_Active] = []
        self.chunk: _Active | None = None

    def activate(self, policy, rank_fn):
        if rank_fn is None and policy not in POLICIES:
            raise ValueError(f"Unsupported scheduling policy: {policy}")
        if policy not in self.policy.policy_registry:
            snapshot = None
            if rank_fn is None and policy in ("uniboost", "uniboost-ada"):
                state = SimulatedUniBoost(self.tree, adaptive=policy == "uniboost-ada")
                self.uniboost_states[policy] = state
                rank_fn = state.rank
                snapshot = state.snapshot(policy)
            self.policy.register(policy, rank_fn, registered_snapshot=snapshot)
        elif rank_fn is not None and self.policy.policy_registry[policy].rank_fn != rank_fn:
            raise ValueError(f"Policy {policy} already has a different rank function")
        self.uniboost = self.uniboost_states.get(policy)
        self.policy.activate(policy)
        self.chunk_limit = (
            self.uniboost.chunk_limit
            if self.uniboost
            else self.policy.shortest_prefill_chunk_limit
        )
        self.stats.record_policy_change(self.policy.policy.snapshot(), self.now / 1000)

    def rounded(self, tokens):
        page = self.config.page_size
        return (tokens + page - 1) // page * page

    def allocate(self, tokens):
        if tokens > self.pool.free:
            evicted = self.tree.evict(EvictParams(num_tokens=tokens - self.pool.free))
            self.result.evicted_tokens += evicted.num_tokens_evicted
        if tokens > self.pool.free:
            raise RuntimeError(
                "KV reservation exceeded available and evictable capacity"
            )
        self.pool.free -= tokens

    def seed_prefix(self, ids):
        ids = array("q", ids)
        aligned = len(ids) // self.config.page_size * self.config.page_size
        if aligned > self.config.kv_capacity or any(token < 0 for token in ids):
            raise ValueError("Invalid warm prefix for this KV pool")
        key = RadixKey(ids)
        match = self.tree.match_prefix(MatchPrefixParams(key=key))
        self.tree.inc_lock_ref(match.last_device_node)
        self.allocate(aligned - len(match.device_indices))
        self.tree.insert(InsertParams(key=key))
        self.tree.dec_lock_ref(match.last_device_node)

    def advance(self, end_ms):
        # Arrivals during a forward retain their arrival timestamp. They become
        # eligible for selection only when that forward has completed.
        while self.incoming and self.incoming[0].arrival_ms <= end_ms:
            item = self.incoming.popleft()
            budget = (
                item.max_new_tokens
                if item.max_new_tokens is not None
                else item.output_length
            )
            if (
                self.rounded(len(item.input_ids) + max(0, budget - 1))
                > self.config.kv_capacity
            ):
                raise ValueError(f"{item.rid}: request budget exceeds KV capacity")
            req = Req(
                item.rid,
                None,
                array("q", item.input_ids),
                SamplingParams(max_new_tokens=budget),
            )
            req.time_stats.wait_queue_entry_time = item.arrival_ms / 1000
            req.full_untruncated_fill_ids = req.origin_input_ids
            self.waiting.append(req)
            self.policy.trigger_event(
                SchedulingEvent.ENABLE, req=req, engine_view=self.policy.engine_view
            )
            self.stats.record_arrival(
                req.rid,
                len(req.origin_input_ids),
                item.arrival_ms / 1000,
                expects_first_token=item.output_length > 0,
            )
        self.now = end_ms
        self.stats.advance_window(self.now / 1000)

    def grow(self, active, tokens):
        end = active.computed + tokens
        charge = self.rounded(end) - self.rounded(active.computed)
        self.allocate(charge)
        self.promised -= charge
        active.computed = end

    def publish(self, active, ids, *, chunked=False):
        # Two cold rows in the same batch may have computed the same prefix.
        # Insertion returns the already resident part, whose duplicate slots
        # become free once the row switches to the canonical cached prefix.
        inserted = self.tree.insert(
            InsertParams(key=RadixKey(ids, limit=active.computed), chunked=chunked)
        )
        self.pool.free += inserted.prefix_len - active.cached_length
        self.tree.dec_lock_ref(active.node)
        active.node = inserted.last_device_node
        active.cached_length = (
            active.computed // self.config.page_size * self.config.page_size
        )
        self.tree.inc_lock_ref(active.node)

    def finish(self, active):
        req = active.req
        if active.computed > len(req.origin_input_ids):
            self.publish(active, req.origin_input_ids + req.output_ids)
        self.tree.dec_lock_ref(active.node)
        self.pool.free += self.rounded(active.computed) - active.cached_length
        self.promised -= active.peak - self.rounded(active.computed)
        self.stats.record_terminal(req.rid, self.now / 1000)
        result = self.result.requests[req.rid]
        result.finished_ms = self.now
        result.output_tokens = len(req.output_ids)
        if self.uniboost is not None:
            self.uniboost.record_finish(
                (self.now - self.inputs[req.rid].arrival_ms) / 1000
            )
        for entry in self.policy.policy_registry.values():
            entry.release_request(req)

    def emit_token(self, active):
        req = active.req
        item = self.inputs[req.rid]
        if item.output_length:
            token = (
                self.private_token[req.rid]
                if item.output_ids is None
                else item.output_ids[len(req.output_ids)]
            )
            req.output_ids.append(token)
            if len(req.output_ids) == 1:
                self.result.requests[req.rid].first_token_ms = self.now
                self.stats.record_first_token(req.rid, self.now / 1000)
        if len(req.output_ids) == item.output_length:
            self.finish(active)
        else:
            self.running.append(active)

    def plan_prefill(self):
        budget = self.config.prefill_budget
        page = self.config.page_size
        batch = []
        if self.waiting and (self.chunk or len(self.running) < self.config.max_running):
            rank_inputs = {}
            if "engine_view" in self.policy.policy.rank_fn_parameters:
                rank_inputs["engine_view"] = replace(
                    self.policy.engine_view,
                    running_reqs=tuple(a.req for a in self.running),
                    kv_free_tokens=self.pool.free,
                    kv_evictable_tokens=self.tree.evictable_size(),
                )
            self.policy.calc_priority(self.waiting, **rank_inputs)
        if self.chunk is not None:
            active = self.chunk
            req = active.req
            limit = self.chunk_limit(req, self.waiting, budget, page)
            count = min(len(req.origin_input_ids) - active.computed, limit or budget)
            batch.append((active, count))
            budget -= self.rounded(count)
            if active.computed + count == len(req.origin_input_ids):
                self.chunk = None
        admitted = 0
        for req in self.waiting:
            if budget <= 0 or len(self.running) + len(batch) >= self.config.max_running:
                break
            prompt = len(req.origin_input_ids)
            match = self.tree.match_prefix(
                MatchPrefixParams(key=RadixKey(req.origin_input_ids, limit=prompt - 1))
            )
            hit = len(match.device_indices)
            count = min(prompt - hit, budget)
            incomplete = hit + count < prompt
            if self.chunk is not None and incomplete:
                break
            node = match.last_device_node
            self.tree.inc_lock_ref(node)
            peak = self.rounded(prompt + max(0, req.sampling_params.max_new_tokens - 1))
            if self.promised + peak - hit > self.pool.free + self.tree.evictable_size():
                self.tree.dec_lock_ref(node)
                break
            self.promised += peak - hit
            active = _Active(req, node, hit, hit, peak)
            batch.append((active, count))
            self.result.requests[req.rid] = RequestResult(
                req.rid, self.inputs[req.rid].arrival_ms, hit
            )
            self.stats.record_prefix_match(req.rid, hit, self.now / 1000)
            budget -= self.rounded(count)
            admitted += 1
            if incomplete:
                self.chunk = active
        del self.waiting[:admitted]
        return batch

    def run_until(self, boundary_ms):
        """Stop before planning the next step at or after the boundary."""
        while self.now < boundary_ms:
            if not (self.waiting or self.running or self.chunk):
                if not self.incoming or self.incoming[0].arrival_ms >= boundary_ms:
                    if math.isfinite(boundary_ms):
                        self.advance(boundary_ms)
                    break
                self.advance(self.incoming[0].arrival_ms)
            batch = self.plan_prefill()
            if batch:
                work = sum(count for _, count in batch)
                self.result.prefill_tokens += work
                self.policy.trigger_event(
                    SchedulingEvent.ON_COMPUTE,
                    reqs=(),
                    batch=SimpleNamespace(extend_num_tokens=work),
                )
                if self.config.prefill_batch_ms is None:
                    ms = work * 1000 / self.config.prefill_tokens_per_second
                else:
                    # Each new query attends to the existing prefix and its causal
                    # share of this chunk. Each row has its own attention context.
                    pairs = sum(
                        q * active.computed + q * (q + 1) // 2 for active, q in batch
                    )
                    ms = self.config.prefill_batch_ms(work, pairs)
                    if not math.isfinite(ms) or ms <= 0:
                        raise ValueError("Prefill step duration must be finite and positive")
                for active, count in batch:
                    self.grow(active, count)
                self.advance(self.now + ms)
                for active, _ in batch:
                    req = active.req
                    partial = active.computed < len(req.origin_input_ids)
                    self.publish(active, req.origin_input_ids, chunked=partial)
                    if partial:
                        req.prefix_indices = range(active.computed)
                    else:
                        self.emit_token(active)
            elif self.running:
                batch, self.running = self.running, []
                cost = self.config.decode_batch_ms
                if isinstance(cost, ContextDecodeTiming):
                    # Each row attends to its existing KV and this step's input token.
                    context_tokens = sum(active.computed + 1 for active in batch)
                    ms = cost(len(batch), context_tokens)
                else:
                    ms = cost(len(batch)) if callable(cost) else cost
                if not math.isfinite(ms) or ms <= 0:
                    raise ValueError("Decode step duration must be finite and positive")
                for active in batch:
                    self.grow(active, 1)
                self.advance(self.now + ms)
                for active in batch:
                    self.emit_token(active)
            else:
                raise RuntimeError("No runnable request despite an empty running batch")

    def run(self):
        self.run_until(math.inf)
        self.result.duration_ms = self.now
        assert self.promised == 0 and self.tree.protected_size() == 0
        assert self.pool.free + self.tree.evictable_size() == self.config.kv_capacity
        return self.result


def simulate(
    trace: Iterable[WorkloadRequest],
    policy: str,
    config: Config,
    *,
    warm_prefixes: Iterable[Sequence[int]] = (),
    rank_fn: Callable[..., None] | None = None,
) -> Result:
    """Simulate an independent candidate, seeding resident prefixes oldest first."""
    return _Simulation(trace, policy, config, warm_prefixes, rank_fn).run()


def _resolve_rank(name: str):
    return resolve_name(name) if ":" in name else None


def simulate_window(
    trace: Iterable[WorkloadRequest],
    policy: str,
    config: Config,
    *,
    start_ms: float,
    duration_ms: float = 300_000,
    history_policy: str = "fcfs",
    warm_prefixes: Iterable[Sequence[int]] = (),
    rank_fn: Callable[..., None] | None = None,
    history_rank_fn: Callable[..., None] | None = None,
    history_switches: Sequence[tuple[float, str]] = (),
    resolve_rank: Callable[[str], Callable | None] = _resolve_rank,
) -> dict[str, RequestResult]:
    """Replay common history, then return results for arrivals in [start, end).

    Each call rebuilds the queue, active batch and KV tree from the same trace
    prefix. A forward already in progress at start_ms finishes under the old
    policy. Stop admitting new arrivals at end_ms and drain the cohort.
    """
    end_ms = start_ms + duration_ms
    if not math.isfinite(start_ms) or start_ms < 0:
        raise ValueError("start_ms must be finite and nonnegative")
    if not math.isfinite(end_ms) or end_ms <= start_ms:
        raise ValueError("the window must have a finite end after its start")
    if policy == history_policy:
        if rank_fn and history_rank_fn and rank_fn is not history_rank_fn:
            raise ValueError("Use distinct policy names for different rank functions")
        history_rank_fn = history_rank_fn or rank_fn
    arrivals = (r for r in trace if r.arrival_ms < end_ms)
    sim = _Simulation(arrivals, history_policy, config, warm_prefixes, history_rank_fn)
    active_policy = history_policy
    for when, name in history_switches:
        if when >= start_ms:
            break
        sim.run_until(when)
        if active_policy != name:
            sim.activate(name, resolve_rank(name))
            active_policy = name
    sim.run_until(start_ms)
    if policy != active_policy:
        sim.activate(policy, rank_fn)
    result = sim.run()
    return {
        rid: req for rid, req in result.requests.items() if req.arrival_ms >= start_ms
    }


@dataclass(frozen=True)
class WindowPolicyMetrics:
    ttft: TTFTStats
    ttft_by_input_length: tuple[TTFTStats, ...]


def _window_metrics(
    cohort: dict[str, WorkloadRequest], results: dict[str, RequestResult]
) -> WindowPolicyMetrics:
    if results.keys() != cohort.keys():
        raise ValueError("Window result IDs differ from the arrival cohort")
    buckets: list[list[float]] = [[] for _ in range(len(INPUT_TOKEN_BOUNDS) + 1)]
    for rid, req in cohort.items():
        row = results[rid]
        if row.rid != rid or row.arrival_ms != req.arrival_ms:
            raise ValueError(f"{rid}: result does not match the trace arrival")
        if row.finished_ms is None or row.output_tokens != req.output_length:
            raise ValueError(f"{rid}: incomplete request or incorrect output length")
        if (row.first_token_ms is None) != (req.output_length == 0):
            raise ValueError(f"{rid}: first-token result disagrees with output length")
        if not math.isfinite(row.finished_ms) or row.finished_ms < req.arrival_ms:
            raise ValueError(f"{rid}: invalid completion time")
        if row.first_token_ms is not None:
            if not req.arrival_ms <= row.first_token_ms <= row.finished_ms:
                raise ValueError(f"{rid}: invalid first-token time")
            bucket = bisect_left(INPUT_TOKEN_BOUNDS, len(req.input_ids))
            buckets[bucket].append(row.first_token_ms - req.arrival_ms)
    return WindowPolicyMetrics(
        ttft=TTFTStats.from_samples(chain.from_iterable(buckets)),
        ttft_by_input_length=tuple(TTFTStats.from_samples(b) for b in buckets),
    )


@dataclass(frozen=True)
class WindowComparison:
    start_ms: float
    end_ms: float
    arrival_count: int
    history_policy: str
    baseline_policy: str
    current_policy: str
    candidate_policies: tuple[str, ...]
    by_policy: dict[str, WindowPolicyMetrics]
    input_token_bounds: tuple[int, ...] = INPUT_TOKEN_BOUNDS
    candidate_errors: dict[str, str] = field(default_factory=dict)


def compare_window(
    trace: Iterable[WorkloadRequest],
    config: Config,
    *,
    start_ms: float,
    current_policy: str,
    candidate_policies: (
        Sequence[str] | Callable[[dict[str, WindowPolicyMetrics]], Sequence[str]]
    ),
    duration_ms: float = 300_000,
    history_policy: str | None = None,
    warm_prefixes: Iterable[Sequence[int]] = (),
    collect_candidate_errors: bool = False,
    history_switches: Sequence[tuple[float, str]] = (),
    resolve_rank: Callable[[str], Callable | None] = _resolve_rank,
) -> WindowComparison:
    """Score all policies on the same arrivals, including first tokens after the end.

    Policy names can be built-ins or importable module:rank functions. Roles
    using the same policy share one simulation result. A proposer can supply
    the candidates after seeing the two reference results.
    """
    if history_policy is None:
        history_policy = current_policy
    end_ms = start_ms + duration_ms
    history_and_window = [r for r in trace if r.arrival_ms < end_ms]
    cohort = {r.rid: r for r in history_and_window if r.arrival_ms >= start_ms}
    warm = tuple(warm_prefixes)
    history_rank = resolve_rank(history_policy)
    by_policy = {}
    errors = {}

    def score(name: str) -> None:
        if name in by_policy or name in errors:
            return
        try:
            rank = resolve_rank(name)
            results = simulate_window(
                history_and_window,
                name,
                config,
                start_ms=start_ms,
                duration_ms=duration_ms,
                history_policy=history_policy,
                history_rank_fn=history_rank,
                history_switches=history_switches,
                resolve_rank=resolve_rank,
                rank_fn=rank,
                warm_prefixes=warm,
            )
            by_policy[name] = _window_metrics(cohort, results)
        except Exception as exc:
            # A failed reference invalidates the comparison. An individual
            # candidate can fail without preventing its peers from being scored.
            if not collect_candidate_errors or name in ("fcfs", current_policy):
                raise
            errors[name] = f"{type(exc).__name__}: {exc}"

    score("fcfs")
    score(current_policy)
    if callable(candidate_policies):
        candidate_policies = candidate_policies(by_policy.copy())
    if isinstance(candidate_policies, str) or not isinstance(
        candidate_policies, Sequence
    ):
        raise ValueError("Expected a sequence of candidate policy names")
    for name in candidate_policies:
        if not isinstance(name, str):
            raise ValueError("Each candidate must be a policy name or module:rank")
        score(name)
    return WindowComparison(
        start_ms=start_ms,
        end_ms=end_ms,
        arrival_count=len(cohort),
        history_policy=history_policy,
        baseline_policy="fcfs",
        current_policy=current_policy,
        candidate_policies=tuple(candidate_policies),
        by_policy=by_policy,
        candidate_errors=errors,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["fcfs"],
        help=f"Built-ins ({', '.join(POLICIES)}) or an importable module:rank function",
    )
    parser.add_argument(
        "--timing-profile", choices=TIMING_PROFILES, help="Use calibrated batch timing"
    )
    parser.add_argument("--prefill-tokens-per-second", type=float)
    parser.add_argument("--decode-batch-ms", type=float, help="Fixed decode step in ms")
    parser.add_argument("--kv-capacity", type=int, default=131072)
    parser.add_argument("--prefill-budget", type=int, default=4096)
    parser.add_argument("--max-running", type=int, default=2048)
    parser.add_argument("--page-size", type=int, default=1)
    parser.add_argument("--eviction", choices=EVICTIONS, default="lru")
    parser.add_argument(
        "--warm-prefixes", type=Path, help="JSONL with input_ids, oldest first"
    )
    window_mode = parser.add_mutually_exclusive_group()
    window_mode.add_argument(
        "--windows",
        action="store_true",
        help="Include complete 5-minute agent snapshots",
    )
    window_mode.add_argument(
        "--window-start-ms", type=float,
        help="Compare FCFS, the current policy and --policies on five minutes of arrivals",
    )
    parser.add_argument(
        "--current-policy", help="Incumbent for window comparison (default: fcfs)"
    )
    parser.add_argument(
        "--history-policy", help="Common warmup policy (default: current policy)"
    )
    parser.add_argument(
        "--select-policy", action="store_true",
        help="Include an offline policy decision for the arrival window",
    )
    parser.add_argument(
        "--min-gain-pct", type=float,
        help="Minimum mean TTFT reduction from the incumbent for selection (default: 5%%)",
    )
    args = parser.parse_args()
    if args.select_policy and args.window_start_ms is None:
        parser.error("--select-policy requires --window-start-ms")
    if args.min_gain_pct is not None:
        if not args.select_policy or not 0 <= args.min_gain_pct <= 100:
            parser.error("--min-gain-pct requires --select-policy and a value from 0 to 100")
    if args.window_start_ms is None and (args.current_policy or args.history_policy):
        parser.error("--current-policy and --history-policy require --window-start-ms")
    prefill_rate = args.prefill_tokens_per_second
    prefill_batch_ms = None
    decode_batch_ms = args.decode_batch_ms
    if args.timing_profile:
        timing = TIMING_PROFILES[args.timing_profile]
        if prefill_rate is None:
            prefill_rate = timing.prefill_tokens_per_second
            prefill_batch_ms = timing.prefill_batch_ms
        if decode_batch_ms is None:
            decode_batch_ms = timing.decode_batch_ms
    if prefill_rate is None or decode_batch_ms is None:
        parser.error("provide --timing-profile or both explicit timing parameters")
    config = Config(
        prefill_tokens_per_second=prefill_rate,
        prefill_batch_ms=prefill_batch_ms,
        decode_batch_ms=decode_batch_ms,
        kv_capacity=args.kv_capacity,
        prefill_budget=args.prefill_budget,
        max_running=args.max_running,
        page_size=args.page_size,
        eviction=args.eviction,
    )
    trace = load_trace(args.trace)
    warm = []
    if args.warm_prefixes:
        with args.warm_prefixes.open() as stream:
            warm = [json.loads(line)["input_ids"] for line in stream if line.strip()]
    if args.window_start_ms is not None:
        comparison = compare_window(
            trace,
            config,
            start_ms=args.window_start_ms,
            current_policy=args.current_policy or "fcfs",
            candidate_policies=args.policies,
            history_policy=args.history_policy,
            warm_prefixes=warm,
            collect_candidate_errors=args.select_policy,
        )
        output = asdict(comparison)
        if args.select_policy:
            decision = select_window_policy(
                comparison,
                min_gain_pct=5.0 if args.min_gain_pct is None else args.min_gain_pct,
            )
            output["decision"] = asdict(decision)
        print(json.dumps(output, indent=2, allow_nan=False))
        return
    output = {}
    for policy in args.policies:
        rank_fn = resolve_name(policy) if ":" in policy else None
        result = simulate(trace, policy, config, warm_prefixes=warm, rank_fn=rank_fn)
        output[policy] = result.summary()
        if args.windows:
            output[policy]["windows"] = [s.to_dict() for s in result.windows]
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
