"""Deb decisions for complete observations and bounded first-token censoring."""

from dataclasses import dataclass
from math import hypot, inf, isfinite, sqrt
from statistics import NormalDist

ALPHA = {"token": 0.01, "ttft": 0.05, "ret": 0.02}
ACCEPT = {"repair", "gain", "severity_gain"}


def lower(k, n, delta=0.01):
    if not n:
        raise ValueError("empty exposure")
    p = k / n
    if not k or not delta:
        return p
    z = NormalDist().inv_cdf(1 - delta)
    return (p + z * z / (2 * n) - z * sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / (
        1 + z * z / n
    )


@dataclass
class Score:
    counts: dict
    j: float
    pending: int = 0
    # Pending requests whose current lower bound is still within the TTFT budget.
    undecided: int = 0

    def flags(self, delta=0.01):
        return {m for m, (k, n) in self.counts.items() if lower(k, n, delta) > ALPHA[m]}

    def severity(self):
        errors = {m: max(0, k / n / ALPHA[m] - 1) for m, (k, n) in self.counts.items()}
        errors["ttft"] = max(errors["ttft"], self.j / 2 - 1)
        return hypot(1, *errors.values())

    def extremes(self, delta):
        # Within a fixed significance class each Deb branch is monotone.
        # Split the uncertain TTFT count at its only Wilson transition.
        a, n = self.counts["ttft"]
        b = a + self.undecided
        low, high = a, b + 1
        while low < high:
            mid = (low + high) // 2
            if lower(mid, n, delta) > ALPHA["ttft"]:
                high = mid
            else:
                low = mid + 1
        for k in sorted({a, b, min(low, b), max(a, low - 1)}):
            for j in ([self.j, inf] if self.pending else [self.j]):
                yield Score(self.counts | {"ttft": (k, n)}, j)


def decide(old, new, delta=0.01, margin=0.1):
    was, now = old.flags(delta), new.flags(delta)
    if was and not now:
        for m in was:
            k, n = new.counts[m]
            ko, no = old.counts[m]
            if k / n > ALPHA[m] and k / n > 0.8 * ko / no:
                return "insufficient_repair"
        return "repair"
    if now and not was:
        return "new_breach"
    if not was:
        return "gain" if isfinite(new.j) and new.j <= (1 - margin) * old.j else "keep"
    u = new.severity()
    return (
        "severity_gain"
        if isfinite(u) and u <= 0.8 * old.severity()
        else "still_breached"
    )


def bounded(old, new, delta=0.01, margin=0.1):
    if not all(n for score in (old, new) for _, n in score.counts.values()):
        return "inconclusive"
    results = {
        decide(a, b, delta, margin)
        for a in old.extremes(delta)
        for b in new.extremes(delta)
    }
    if results <= ACCEPT or results.isdisjoint(ACCEPT):
        return decide(old, new, delta, margin)
    return "inconclusive"
