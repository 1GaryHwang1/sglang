"""Single-replica UniBoost from baseline 57f3402, driven by simulated time."""

from __future__ import annotations

import math
import statistics
from collections import deque

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import match_prefix_for_req
from sglang.srt.managers.scheduler_components.scheduling_policy.shortest_prefill_first import (
    IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD,
    IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD,
)
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.observability.scheduling_state import PolicySnapshot


class SimulatedUniBoost:
    alpha_s_per_token = 64e-6
    initial_gamma = 10.0
    match_window = 64

    def __init__(self, tree: RadixCache, adaptive: bool):
        self.tree = tree
        self.adaptive = adaptive
        self.gamma = self.initial_gamma
        self.samples = deque(maxlen=2000)
        self.completions = 0
        self.rank_calls = 0

    def snapshot(self, name: str) -> PolicySnapshot:
        return PolicySnapshot(
            name=name,
            version="57f3402",
            parameters=dict(
                gamma_init=self.initial_gamma,
                alpha_us_per_token=self.alpha_s_per_token * 1e6,
                gamma_ada=self.adaptive,
            ),
            source_ref=f"{__name__}:SimulatedUniBoost",
        )

    def record_finish(self, e2e_seconds: float) -> None:
        if not self.adaptive or e2e_seconds <= 0:
            return
        self.samples.append(e2e_seconds)
        self.completions += 1
        if self.completions % 256 == 0:
            cuts = statistics.quantiles(self.samples, n=100, method="inclusive")
            excess = max(cuts[98] / cuts[94] - 1.0, 0.0)
            target = max(200.0 / (1.0 + 4.0 * excess), 1.0)
            self.gamma += 0.3 * (target - self.gamma)

    @staticmethod
    def _work(req: Req) -> int:
        return max(
            1,
            len(req.origin_input_ids)
            + len(req.output_ids)
            - req.num_matched_prefix_tokens,
        )

    def _score(self, req: Req, work: int | None = None) -> float:
        if work is None:
            work = self._work(req)
        gamma_w = self.gamma * self.alpha_s_per_token * max(1, work)
        return (
            req.time_stats.wait_queue_entry_time
            + math.log(-math.expm1(-gamma_w)) / self.gamma
        )

    def rank(self, waiting_queue: list[Req]) -> None:
        if len(waiting_queue) > self.match_window:
            for req in waiting_queue:
                if req.last_node is None:
                    match_prefix_for_req(self.tree, req, include_req=True)
            waiting_queue.sort(key=self._score)

        head = waiting_queue[: self.match_window]
        for req in head:
            match_prefix_for_req(self.tree, req, include_req=True)
        head.sort(key=self._score)
        leaders, deferred = [], []
        seen = set()
        threshold = IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD
        for req in head:
            if (
                len(req.prefix_indices) <= IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD
                and len(req.origin_input_ids) >= threshold
            ):
                # Matching the first threshold tokens suffices on a waiting prompt.
                prefix = (
                    req.extra_key,
                    req.cache_salt,
                    tuple(req.origin_input_ids[:threshold]),
                )
                if prefix in seen:
                    deferred.append(req)
                    continue
                seen.add(prefix)
            leaders.append(req)
        waiting_queue[:] = leaders + waiting_queue[self.match_window :] + deferred

        # The baseline's default periodic LRU refresh touches the head last.
        if self.tree.eviction_policy == "lru" and self.rank_calls % 32 == 0:
            for req in reversed(waiting_queue[:128]):
                self.tree.match_prefix(
                    MatchPrefixParams(
                        key=RadixKey(
                            req.origin_input_ids,
                            extra_key=req.extra_key,
                            cache_salt=req.cache_salt,
                        )
                    )
                )
        self.rank_calls += 1

    def chunk_limit(
        self, chunk: Req, waiting: list[Req], budget: int, page: int
    ) -> int | None:
        if budget < 2 * page:
            return None
        remaining = len(chunk.full_untruncated_fill_ids) - len(chunk.prefix_indices)
        chunk_score = self._score(chunk, remaining)
        reserved = 0
        for req in waiting:
            work = self._work(req)
            charge = (work + page - 1) // page * page
            if (
                self._score(req, work) >= chunk_score
                or reserved + charge > budget - page
            ):
                break
            reserved += charge
        return budget - reserved if reserved else None
