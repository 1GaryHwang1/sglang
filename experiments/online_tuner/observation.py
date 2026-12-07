"""Arrival-time radix history and as-of window views of an open-loop stream."""

from array import array
from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import dataclass, field
from math import hypot, log, sqrt
from statistics import fmean, pstdev

from .deb import Score

VERIFY = (0.15, 0.15, 0.075, 0.075, 0.075, 0.075)
TRIGGER = (log(1.5), log(1.5), 0.15, 0.15, 0.15, 0.15)


def shift(a, b, theta=VERIFY):
    return tuple((y - x) / z for x, y, z in zip(a, b, theta, strict=True))


def cosine(a, b):
    norm = hypot(*a) * hypot(*b)
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0


def avg(values):
    return fmean(values) if values else 0.0


def cv(values):
    mean = avg(values)
    return pstdev(values) / mean if mean else 0.0


def q(values, fraction):
    if not values:
        return None
    data = sorted(values)
    i = (len(data) - 1) * fraction
    j = int(i)
    return data[j] + (data[min(j + 1, len(data) - 1)] - data[j]) * (i - j)


@dataclass
class Node:
    label: array
    count: int
    children: dict = field(default_factory=dict)


class PrefixHistory:
    def __init__(self, capacity=65536):
        self.root = {}
        self.recent = deque()
        self.hot = 0
        self.capacity = capacity

    def arrive(self, t, ids):
        ids = array("I", ids)
        if not ids:
            raise ValueError("empty prompt")
        while self.recent and self.recent[0][0] < t - 300:
            _, old = self.recent.popleft()
            children = self.root
            i = 0
            while i < len(old):
                node = children[old[i]]
                if node.count == 2:
                    self.hot -= len(node.label)
                node.count -= 1
                if not node.count:
                    del children[old[i]]
                    break
                i += len(node.label)
                children = node.children
        eta = self.hot / self.capacity
        children = self.root
        i = 0
        while i < len(ids):
            node = children.get(ids[i])
            if node is None:
                children[ids[i]] = Node(ids[i:], 1)
                break
            limit = min(len(node.label), len(ids) - i)
            if node.label[:limit] == ids[i : i + limit]:
                n = limit
            else:
                n = next(j for j in range(limit) if node.label[j] != ids[i + j])
            if n < len(node.label):
                parent = Node(node.label[:n], node.count)
                node.label = node.label[n:]
                parent.children[node.label[0]] = node
                children[ids[i]] = parent
                node = parent
            if node.count == 1:
                self.hot += n
            node.count += 1
            i += n
            children = node.children
        self.recent.append((t, ids))
        return i, eta


@dataclass
class Request:
    rid: str
    start: float
    length: int
    reuse: int
    eta: float
    times: list = field(default_factory=list)
    end: float | None = None
    out: int | None = None


def pooled(*windows):
    parts = tuple(p for w in windows for p in w)
    assert all(a < b for a, b in parts)
    assert all(b <= c for (_, b), (c, _) in zip(parts, parts[1:]))
    return parts


class Observation:
    def __init__(self, capacity=65536, slo_ms=120):
        self.history = PrefixHistory(capacity)
        self.slo_ms = slo_ms
        self.requests = {}
        self.samples = []
        self.admitted = {}
        self.finished = {}
        self.preempts = []

    def arrive(self, rid, t, ids):
        reuse, eta = self.history.arrive(t, ids)
        r = Request(rid, t, len(ids), reuse, eta)
        self.requests[rid] = r
        return r

    def view(self, parts, asof):
        """Pool raw intervals, including their own IATs, with a frozen arrival cohort."""
        requests = list(self.requests.values())
        in_window = lambda t: any(a <= t < b for a, b in parts)
        cohort = [r for r in requests if in_window(r.start)]
        if not cohort:
            return None
        total = sum(b - a for a, b in parts)
        lengths = [r.length for r in cohort]
        iats = []
        for a, b in parts:
            arr = sorted(r.start for r in cohort if a <= r.start < b)
            iats.extend(y - x for x, y in zip(arr, arr[1:]))
        squash = lambda x: x / (1 + x)
        reuse = sum(r.reuse for r in cohort) / sum(lengths)
        phi = (
            log(len(cohort) / total),
            log(avg(lengths)),
            squash(cv(iats)),
            squash(cv(lengths)),
            reuse,
            squash(avg([r.eta for r in cohort])),
        )
        scores = []
        delays = []
        outputs = []
        pending = []
        frozen = []
        undecided = 0
        for r in cohort:
            first = r.times[0] if r.times else float("inf")
            if first > next(b for a, b in parts if a <= r.start < b):
                frozen.append(r.rid)
            ttft = min(first, asof) - r.start
            s = ttft / (1 + r.length / 20000)
            scores.append(s)
            delays.append(ttft)
            if first > asof:
                pending.append(r.rid)
                undecided += s <= 2
            if r.out is not None and r.end <= asof:
                outputs.append(r.out)
        gaps = []
        generated = 0
        tpots = []
        for r in requests:
            ts = r.times
            if not ts or ts[0] >= parts[-1][1] or ts[-1] < parts[0][0]:
                continue
            for a, b in parts:
                lo, hi = bisect_left(ts, a), bisect_left(ts, b)
                generated += hi - lo
                gaps.extend((ts[i] - ts[i - 1]) * 1000 for i in range(max(1, lo), hi))
            if r.end is not None and in_window(r.end) and len(ts) > 1:
                tpots.append(1000 * (ts[-1] - ts[0]) / (len(ts) - 1))
        active = {
            rid
            for rid, t in self.admitted.items()
            if any(
                t < b and self.finished.get(rid, float("inf")) >= a for a, b in parts
            )
        }
        ret = {rid for t, rid in self.preempts if in_window(t)}
        counts = {
            "token": (sum(g > self.slo_ms for g in gaps), len(gaps)),
            "ttft": (sum(s > 2 for s in scores), len(scores)),
            "ret": (len(ret), len(active)),
        }
        j = sqrt(avg([s * s for s in scores]))
        score = Score(counts, j, len(pending), undecided)
        samples = [s for s in self.samples if in_window(s["t"])]

        def vals(key):
            return [s[key] for s in samples]

        def change(key):
            stamps = [s["t"] for s in self.samples]
            result = 0
            for a, b in parts:
                lo = bisect_right(stamps, a) - 1
                hi = bisect_right(stamps, b) - 1
                if lo < 0 or hi < lo:
                    return None
                x, y = self.samples[lo], self.samples[hi]
                if x["generation"] != y["generation"]:
                    return None
                result += y[key] - x[key]
            return result

        hit = change("hit")
        miss = change("miss")
        capture = (
            hit / (hit + miss)
            if hit is not None and miss is not None and hit + miss
            else None
        )
        waiting = vals("waiting")
        e = dict(
            j2=j,
            itl_p99=q(gaps, 0.99),
            ttft_p50=q(delays, 0.5),
            ttft_p95=q(delays, 0.95),
            tpot_ms=avg(tpots),
            waiting=avg(waiting),
            waiting_peak=max(waiting, default=0),
            waiting_first=avg(waiting[: max(1, len(waiting) // 3)]),
            waiting_last=avg(waiting[-max(1, len(waiting) // 3) :]),
            running=avg(vals("running")),
            kv_usage=avg(vals("kv")),
            kv_peak=max(vals("kv"), default=0),
            kv_evictable_tokens=avg(vals("evictable")),
            cache_hit_rate=capture,
            cache_capture_gap=None if capture is None else reuse - capture,
            eviction_count=change("evictions"),
            evicted_tokens=change("evicted"),
            retract=change("retract"),
            output_tps=generated / total,
            mean_output=avg(outputs) if outputs else None,
            cv_output=cv(outputs) if outputs else None,
            completed_cohort=len(outputs),
            arrivals=len(scores),
            counts=counts,
        )
        return dict(phi=phi, e=e, score=score, pending=pending, frozen=frozen)
