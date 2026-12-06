"""Replay window decisions with one-sided Wilson bounds and fixed cohorts."""

import argparse
import json
import math
from itertools import pairwise
from pathlib import Path
from statistics import NormalDist, fmean

from prepare import WIDTHS
from traces import write
from windows import percentiles, save_csv

REGIMES = "ABD"
DELTAS = (0.03, 0.05, 0.08, 0.10, 0.12, 0.15)
UNITS = ("token", "step", "request")
ALPHA = dict(token=0.01, step=0.01, request=0.01, engine_step=0.01, ttft=0.05, ret=0.02)
# Use one common multiplier so near-constant coordinates stay identifiable.
BASE_THETA = (0.1, 0.1, 0.05, 0.05, 0.05, 0.05)
SCALES = (0.25, 0.4, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 6, 8)
RISK = 0.05


def lower(k, n, delta):
    p = k / n
    if k == 0 or delta == 0:
        return p
    z = NormalDist().inv_cdf(1 - delta)
    return (
        p + z * z / (2 * n) - z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    ) / (1 + z * z / n)


def flags(w, unit, delta):
    return {m for m in (unit, "ttft", "ret") if lower(*w[m], delta) > ALPHA[m]}


def rate(w, m):
    k, n = w[m]
    return k / n


def repair(before, after, unit, delta, material=0.2):
    old = flags(before, unit, delta)
    return bool(
        old
        and not flags(after, unit, delta)
        and all(
            rate(after, m) <= ALPHA[m]
            or rate(after, m) <= (1 - material) * rate(before, m)
            for m in old
        )
    )


def performance(old, new, threshold, grace):
    lag = {"close": 0, "15": 15, "30": 30, "full": math.inf}[grace]
    asof = new["close"] + lag
    unfinished_old = [row for row in old["frozen"] if row[2] > asof]
    old_sq = old["arrivals"] * old["j_full"] ** 2
    for _, arrived, first, budget in unfinished_old:
        old_sq -= ((first - arrived) / budget) ** 2 - ((asof - arrived) / budget) ** 2
    old_lb = math.sqrt(max(0, old_sq) / old["arrivals"])
    bound = old_lb * (1 - threshold)
    if new["j_" + grace] > bound and not unfinished_old:
        return "keep"
    if new["j_" + grace] <= bound and not new["pending_" + grace]:
        return "gain"
    return "inconclusive"


def verdict(old, new, unit, delta, threshold, grace):
    was, now = flags(old, unit, delta), flags(new, unit, delta)
    if not now and not was:
        return performance(old, new, threshold, grace)
    if not now:
        return "repair" if repair(old, new, unit, delta) else "insufficient_repair"
    if not was:
        return "new_breach"
    if len(now) < len(was):
        return "fewer_breaches"
    # At equal count, require the *same* violated guards, a material reduction of
    # the worst old normalized rate, and separated one-sided score bounds.
    if len(now) == len(was) and now == was:
        m = max(sorted(was), key=lambda k: rate(old, k) / ALPHA[k])
        ko, no = old[m]
        kn, nn = new[m]
        if rate(new, m) <= 0.8 * rate(old, m) and 1 - lower(nn - kn, nn, delta) < lower(
            ko, no, delta
        ):
            return "smaller_breach"
    return "still_breached"


def load(root, name, r):
    return json.loads((root / r / (name + ".json")).read_text())


def evaluate(root):
    groups = {}
    refs = {}
    for r in REGIMES:
        values = load(root, "windows", r)
        refs[r] = load(root, "reference", r)
        for w in WIDTHS:
            groups[r, w] = [x for x in values if x["width"] == w]

    pairs = []
    for (r, w), windows in groups.items():
        for old, new in pairwise(windows):
            d = [b - a for a, b in zip(old["phi"], new["phi"])]
            pairs.append(
                dict(
                    regime=r,
                    width=w,
                    old=old["target"],
                    new=new["target"],
                    diff=d,
                    raw_l2=math.hypot(*d),
                    scaled=math.hypot(*(x / y for x, y in zip(d, BASE_THETA))),
                    close_gain=1 - new["j_close"] / old["j_close"],
                    full_gain=1 - new["j_full"] / old["j_full"],
                )
            )
    passage = []
    for r, w in groups:
        group = [p for p in pairs if (r, w) == (p["regime"], p["width"])]
        for scale in SCALES:
            n = sum(p["scaled"] < scale for p in group)
            passage.append(
                dict(
                    regime=r,
                    width=w,
                    scale=scale,
                    passed=n,
                    pairs=len(group),
                    rate=n / len(group),
                )
            )
    # Pick the tightest grid point with >=90% in each of the 9 cells and >=95% pooled.
    scale = next(
        s
        for s in SCALES
        if min(x["rate"] for x in passage if x["scale"] == s) >= 0.9
        and fmean(p["scaled"] < s for p in pairs) >= 0.95
    )
    lookup = {}
    for p in pairs:
        p["distance"] = p["scaled"] / scale
        p["comparable"] = p["distance"] < 1
        lookup[p["regime"], p["width"], p["new"]] = p

    matrix, noise, guards, path, lex, tail, accepted = [], [], [], [], [], [], []
    bounds = []
    for (r, w), wins in groups.items():
        neighbors = list(pairwise(wins))
        g = [lookup[r, w, n["target"]] for _, n in neighbors]
        comparable = [
            (o, n) for o, n in neighbors if lookup[r, w, n["target"]]["comparable"]
        ]
        gains = [p["close_gain"] for p in g if p["comparable"]]
        noise.append(
            dict(
                regime=r,
                width=w,
                total=len(g),
                comparable=len(gains),
                abs_gain=percentiles(abs(x) for x in gains),
                phi_abs=[
                    percentiles((abs(p["diff"][i]) for p in g), (0.5, 0.9, 0.95))
                    for i in range(6)
                ],
                raw_l2=percentiles(p["raw_l2"] for p in g),
                distance=percentiles(p["distance"] for p in g),
            )
        )
        for d in DELTAS:
            n = sum(x >= d for x in gains)
            matrix.append(
                dict(
                    regime=r,
                    width=w,
                    delta=d,
                    n=len(gains),
                    k=n,
                    rate=n / len(gains),
                    full_k=sum(p["full_gain"] >= d and p["comparable"] for p in g),
                )
            )
        for m in (*UNITS, "ttft", "ret", "engine_step"):
            for delta in (0.05, 0.01):
                alarm = [lower(*win[m], delta) > ALPHA[m] for win in wins]
                for win, hit in zip(wins, alarm):
                    k, n = win[m]
                    bounds.append(
                        dict(
                            regime=r,
                            width=w,
                            target=win["target"],
                            metric=m,
                            delta=delta,
                            k=k,
                            n=n,
                            point=k / n,
                            lcb=lower(k, n, delta),
                            alpha=ALPHA[m],
                            alarm=hit,
                        )
                    )
                guards.append(
                    dict(
                        regime=r,
                        width=w,
                        metric=m,
                        delta=delta,
                        k=sum(win[m][0] for win in wins),
                        n=sum(win[m][1] for win in wins),
                        reference=rate(refs[r], m),
                        single=sum(alarm),
                        windows=len(wins),
                        double=sum(a and b for a, b in pairwise(alarm)),
                        pairs=len(neighbors),
                    )
                )
        for unit in UNITS:
            for delta in (0.05, 0.01):
                fs = [flags(win, unit, delta) for win in wins]
                true_null = {
                    m for m in (unit, "ttft", "ret") if rate(refs[r], m) <= ALPHA[m]
                }
                path.append(
                    dict(
                        regime=r,
                        width=w,
                        unit=unit,
                        delta=delta,
                        single=sum(bool(x) for x in fs),
                        double=sum(bool(a & b) for a, b in pairwise(fs)),
                        compliant_metrics=sorted(true_null),
                        single_ref_null=sum(bool(x & true_null) for x in fs),
                        double_ref_null=sum(
                            bool(a & b & true_null) for a, b in pairwise(fs)
                        ),
                        windows=len(wins),
                        pairs=len(neighbors),
                    )
                )
            for delta in (0, 0.05, 0.01):
                lex.append(
                    dict(
                        regime=r,
                        width=w,
                        unit=unit,
                        delta=delta,
                        pairs=len(comparable),
                        repair=sum(repair(o, n, unit, delta) for o, n in comparable),
                        strict_repair=sum(
                            repair(o, n, unit, delta, 1.0) for o, n in comparable
                        ),
                        itl_only=sum(
                            lower(*o[unit], delta) > ALPHA[unit]
                            and lower(*n[unit], delta) <= ALPHA[unit]
                            and (
                                rate(n, unit) <= ALPHA[unit]
                                or rate(n, unit) <= 0.8 * rate(o, unit)
                            )
                            for o, n in comparable
                        ),
                    )
                )
        for tag in ("close", "15", "30", "full"):
            bias = [(q["j_full"] - q["j_" + tag]) / q["j_full"] for q in wins]
            for d in DELTAS:
                calls = [performance(o, n, d, tag) for o, n in comparable]
                tail.append(
                    dict(
                        regime=r,
                        width=w,
                        grace=tag,
                        delta=d,
                        windows=len(wins),
                        arrivals=sum(q["arrivals"] for q in wins),
                        pending=sum(q["pending_" + tag] for q in wins),
                        affected=sum(b > 0 for b in bias),
                        avg_j=fmean(q["j_" + tag] for q in wins),
                        mean_bias=fmean(bias),
                        max_bias=max(bias),
                        pairs=len(calls),
                        inconclusive=calls.count("inconclusive"),
                        flipped=sum(
                            call != "inconclusive"
                            and call != performance(o, n, d, "full")
                            for (o, n), call in zip(comparable, calls)
                        ),
                    )
                )
    # First try a <=5% empirical per-regime error budget; if unattainable use
    # the most conservative tested margin and minimize the worst observed rate.
    choices = []
    for w in WIDTHS:
        for d in DELTAS:
            cells = [x for x in matrix if x["width"] == w and x["delta"] == d]
            worst = max(x["rate"] for x in cells)
            pooled = sum(x["k"] for x in cells) / sum(x["n"] for x in cells)
            choices.append((w, d, worst, pooled))
    feasible = [c for c in choices if c[2] <= RISK]
    if feasible:
        width, margin, worst, pooled = min(feasible, key=lambda c: (c[1], c[0]))
    else:
        width, margin, worst, pooled = min(
            (c for c in choices if c[1] == max(DELTAS)),
            key=lambda c: (c[2], c[3], c[0]),
        )
    for (r, w), wins in groups.items():
        for o, n in pairwise(wins):
            p = lookup[r, w, n["target"]]
            for unit in UNITS:
                for delta in (0.05, 0.01):
                    decision = (
                        verdict(o, n, unit, delta, margin, "30")
                        if p["comparable"]
                        else "incomparable"
                    )
                    accepted.append(
                        dict(
                            regime=r,
                            width=w,
                            old=o["target"],
                            new=n["target"],
                            unit=unit,
                            delta=delta,
                            margin=margin,
                            decision=decision,
                        )
                    )
    recommendation = dict(
        width=width,
        burn=15,
        margin=margin,
        unit="token",
        delta=0.01,
        theta=[scale * x for x in BASE_THETA],
        scale=scale,
        meets_budget=bool(feasible),
        worst=worst,
        pooled=pooled,
    )
    write(root / "recommendation.json", recommendation)
    for name, data in dict(
        pairs=pairs,
        passage=passage,
        matrix=matrix,
        noise=noise,
        guards=guards,
        window_bounds=bounds,
        path=path,
        repairs=lex,
        tails=tail,
        decisions=accepted,
    ).items():
        write(root / (name + ".json"), data)
        save_csv(root / (name + ".csv"), data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    evaluate(p.parse_args().root)
