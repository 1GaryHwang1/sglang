"""Windowed scheduling observations, independent of policies and model execution.

All event timestamps and window boundaries use the same monotonic clock, in
seconds. TTFT and pending wait durations are exported in milliseconds. Callers
deliver events in timestamp order on the Scheduler thread.

Set SGLANG_SCHEDULING_AGENT_CALLBACK to an importable module:callable to
receive one dictionary per complete window on a local background thread.
"""

from __future__ import annotations

import inspect
import logging
import math
import pkgutil
import time
from bisect import bisect_left, bisect_right
from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import chain
from queue import SimpleQueue
from statistics import fmean
from threading import Thread
from typing import TYPE_CHECKING, Any, Callable, Iterable

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.observability.scheduling_shadow import SchedulingShadow

INPUT_TOKEN_BOUNDS = (1024, 4096, 8192, 16384)
CACHE_HIT_BOUNDS = (0.0, 0.5, 0.9, 1.0)
CACHE_HIT_LABELS = ("0", "(0, 0.5)", "[0.5, 0.9)", "[0.9, 1]", "unknown")
_UNKNOWN_COLUMN = len(CACHE_HIT_LABELS) - 1


@dataclass(frozen=True, slots=True)
class RequestDistribution:
    """Arrivals grouped by input token count and first-prefill cache hit ratio.

    Input bounds are inclusive upper bounds; the final row is the overflow bin.
    Cache columns follow cache_hit_labels, including an explicit unknown column.
    Every arrival occupies exactly one cell, so all cells sum to arrival_count.
    """

    arrival_count: int
    input_token_bounds: tuple[int, ...]
    cache_hit_bounds: tuple[float, ...]
    cache_hit_labels: tuple[str, ...]
    counts: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class TTFTStats:
    """Requests whose first output token was committed during this window."""

    samples: int
    mean_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None
    max_ms: float | None = None
    p50_ms: float | None = None

    @classmethod
    def from_samples(cls, samples_ms: Iterable[float]) -> TTFTStats:
        values = sorted(samples_ms)
        if not values:
            return cls(samples=0)
        return cls(
            samples=len(values),
            mean_ms=fmean(values),
            p50_ms=_percentile(values, 0.5),
            p95_ms=_percentile(values, 0.95),
            p99_ms=_percentile(values, 0.99),
            max_ms=values[-1],
        )


@dataclass(frozen=True, slots=True)
class PolicySnapshot:
    """Policy identity and configuration for one complete statistics window.

    Supply code or a source_ref readable by the consumer. Parameters must contain
    JSON-serializable configuration values, rather than arbitrary policy state.
    The collector copies them when this snapshot becomes active.
    """

    name: str
    version: str
    parameters: dict[str, Any]
    code: str | None = None
    source_ref: str | None = None


@dataclass(frozen=True, slots=True)
class SchedulingStateSnapshot:
    """Agent-facing observations for one closed window, without clock metadata."""

    request_distribution: RequestDistribution
    ttft: TTFTStats
    pending_first_token_requests: int
    oldest_pending_wait_ms: float | None
    policy: PolicySnapshot | None
    # Same row order as request_distribution, including the overflow bucket.
    ttft_by_input_length: tuple[TTFTStats, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return detached data suitable for json.dumps()."""
        return asdict(self)


class SchedulingAgentCallback:
    """Run a local def callback(state: dict) serially outside the scheduling loop."""

    def __init__(self, path: str):
        self._callback = pkgutil.resolve_name(path)
        if not callable(self._callback) or inspect.iscoroutinefunction(self._callback):
            raise ValueError(f"Expected a synchronous scheduling callback at {path!r}")
        inspect.signature(self._callback).bind({})
        self._queue: SimpleQueue[SchedulingStateSnapshot | None] = SimpleQueue()
        Thread(target=self._run, name="scheduling-agent", daemon=True).start()

    def submit(self, snapshot: SchedulingStateSnapshot) -> None:
        self._queue.put(snapshot)

    def close(self) -> None:
        self._queue.put(None)

    def _run(self) -> None:
        while (snapshot := self._queue.get()) is not None:
            try:
                self._callback(snapshot.to_dict())
            except Exception:
                logging.getLogger(__name__).exception(
                    "Scheduling agent callback failed"
                )


@dataclass(slots=True)
class _RequestState:
    received_at: float
    input_tokens: int
    arrival_window: int
    input_bucket: int
    prefix_match_recorded: bool = False
    awaiting_first_token: bool = True


def _percentile(sorted_values: list[float], fraction: float) -> float:
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (
        position - lower
    )


class SchedulingStateCollector:
    """Collect non-overlapping windows, retaining only the latest closed snapshot.

    record_* calls advance the window before applying their event. An event
    exactly at a boundary belongs to the new window. advance_window() also lets
    idle loops close windows and returns every snapshot closed by that call.

    Arrival and prefix observations belong to the request's arrival window;
    first-token observations belong to the window containing that event. A
    prefix learned after its arrival window closes leaves that window's unknown
    count unchanged. Published snapshots are never revised.

    Each window uses one policy. Policy decisions happen after a window closes;
    record the chosen policy before collecting events for the next window.

    Duplicate arrival, match and first-token notifications are ignored while the
    request is live. Call record_terminal() for completion, cancellation or abort
    to remove its bookkeeping. Retraction is not a terminal event. Request IDs
    must identify a request lifecycle and may be reused after termination.
    """

    def __init__(
        self,
        window_seconds: float = 300.0,
        *,
        start_time: float | None = None,
        clock: Callable[[], float] = time.perf_counter,
        on_window_closed: Callable[[SchedulingStateSnapshot], None] | None = None,
        shadow: SchedulingShadow | None = None,
    ):
        if not math.isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("window_seconds must be finite and positive")
        self.shadow = shadow
        self._clock = clock
        self._on_window_closed = on_window_closed
        self._window_seconds = window_seconds
        self._last_time = clock() if start_time is None else start_time
        if not math.isfinite(self._last_time):
            raise ValueError("start_time must be finite")
        self._window_index = 0
        self._window_end = self._last_time + window_seconds
        self._counts = self._empty_counts()
        self._arrival_count = 0
        self._ttft_ms_by_bucket: list[list[float]] = [
            [] for _ in range(len(INPUT_TOKEN_BOUNDS) + 1)
        ]
        self._requests: dict[str, _RequestState] = {}
        self._active_policy: PolicySnapshot | None = None
        self._mixed_policy = False
        self._latest: SchedulingStateSnapshot | None = None

    @staticmethod
    def _empty_counts() -> list[list[int]]:
        return [[0] * len(CACHE_HIT_LABELS) for _ in range(len(INPUT_TOKEN_BOUNDS) + 1)]

    def record_engine_arrival(self, req: Req) -> None:
        self.record_arrival(
            req.rid,
            len(req.origin_input_ids),
            req.time_stats.scheduler_recv_time,
            expects_first_token=req.sampling_params.max_new_tokens > 0,
        )
        if self.shadow is not None:
            self.shadow.arrive(req, self._last_time)

    def record_engine_terminal(self, req: Req) -> None:
        self.record_terminal(req.rid)
        if self.shadow is not None:
            self.shadow.finish(req)

    def record_arrival(
        self,
        request_id: str,
        input_tokens: int,
        received_at: float | None = None,
        *,
        expects_first_token: bool = True,
    ) -> None:
        if input_tokens <= 0:
            raise ValueError("input_tokens must be positive")
        self.advance_window(received_at)
        if request_id in self._requests:
            return
        bucket = bisect_left(INPUT_TOKEN_BOUNDS, input_tokens)
        self._requests[request_id] = _RequestState(
            received_at=self._last_time,
            input_tokens=input_tokens,
            arrival_window=self._window_index,
            input_bucket=bucket,
            awaiting_first_token=expects_first_token,
        )
        self._arrival_count += 1
        self._counts[bucket][_UNKNOWN_COLUMN] += 1

    def record_prefix_match(
        self, request_id: str, matched_tokens: int, now: float | None = None
    ) -> None:
        """Record the match actually used for the first prefill, before any chunks."""
        self.advance_window(now)
        request = self._requests.get(request_id)
        if request is None or request.prefix_match_recorded:
            return
        if not 0 <= matched_tokens <= request.input_tokens:
            raise ValueError("matched_tokens must be between zero and input_tokens")
        request.prefix_match_recorded = True
        if request.arrival_window != self._window_index:
            return
        ratio = matched_tokens / request.input_tokens
        column = 0 if matched_tokens == 0 else 1 + bisect_right((0.5, 0.9), ratio)
        self._counts[request.input_bucket][_UNKNOWN_COLUMN] -= 1
        self._counts[request.input_bucket][column] += 1

    def record_first_token(self, request_id: str, now: float | None = None) -> None:
        self.advance_window(now)
        request = self._requests.get(request_id)
        if request is None or not request.awaiting_first_token:
            return
        ttft_ms = (self._last_time - request.received_at) * 1000
        self._ttft_ms_by_bucket[request.input_bucket].append(ttft_ms)
        if self.shadow is not None:
            self.shadow.first_token(request.received_at, request.input_bucket, ttft_ms)
        request.awaiting_first_token = False

    def record_terminal(self, request_id: str, now: float | None = None) -> None:
        self.advance_window(now)
        self._requests.pop(request_id, None)

    def record_policy_change(
        self, policy_snapshot: PolicySnapshot, now: float | None = None
    ) -> None:
        """Set the policy for the new window without shifting the five-minute clock.

        An out-of-band switch after observations under the old policy makes
        that window's policy attribution unknown. All observations are retained.
        """
        self.advance_window(now)
        if policy_snapshot == self._active_policy:
            return
        if self._active_policy is not None and (
            self._arrival_count
            or any(self._ttft_ms_by_bucket)
            or (
                self._requests
                and self._last_time > self._window_end - self._window_seconds
            )
        ):
            self._mixed_policy = True
        self._active_policy = deepcopy(policy_snapshot)
        if self.shadow is not None:
            self.shadow.policy_change(policy_snapshot, self._last_time)

    def advance_window(self, now: float | None = None) -> list[SchedulingStateSnapshot]:
        now = self._clock() if now is None else now
        if not math.isfinite(now) or now < self._last_time:
            raise ValueError("Event times must be finite and nondecreasing")
        self._last_time = now
        closed = []
        while now >= self._window_end:
            self._close_window(self._window_end)
            closed.append(deepcopy(self._latest))
            if self.shadow is not None:
                self.shadow.submit(
                    closed[-1], self._window_end - self._window_seconds, self._window_end
                )
            self._window_index += 1
            self._window_end += self._window_seconds
            if self._on_window_closed is not None:
                self._on_window_closed(closed[-1])
        return closed

    def tick(self) -> None:
        """Advance idle windows without allocating a list on every scheduler tick."""
        now = self._clock()
        if now >= self._window_end:
            self.advance_window(now)

    def latest_snapshot(self) -> SchedulingStateSnapshot | None:
        """Return the latest closed window, without advancing the clock."""
        return deepcopy(self._latest)

    def _close_window(self, end: float) -> None:
        pending = [
            request
            for request in self._requests.values()
            if request.awaiting_first_token
        ]
        self._latest = SchedulingStateSnapshot(
            request_distribution=RequestDistribution(
                arrival_count=self._arrival_count,
                input_token_bounds=INPUT_TOKEN_BOUNDS,
                cache_hit_bounds=CACHE_HIT_BOUNDS,
                cache_hit_labels=CACHE_HIT_LABELS,
                counts=tuple(tuple(row) for row in self._counts),
            ),
            ttft=TTFTStats.from_samples(chain.from_iterable(self._ttft_ms_by_bucket)),
            ttft_by_input_length=tuple(
                TTFTStats.from_samples(bucket) for bucket in self._ttft_ms_by_bucket
            ),
            pending_first_token_requests=len(pending),
            oldest_pending_wait_ms=(
                (end - min(request.received_at for request in pending)) * 1000
                if pending
                else None
            ),
            policy=None if self._mixed_policy else deepcopy(self._active_policy),
        )
        self._mixed_policy = False
        self._counts = self._empty_counts()
        self._arrival_count = 0
        for bucket in self._ttft_ms_by_bucket:
            bucket.clear()
