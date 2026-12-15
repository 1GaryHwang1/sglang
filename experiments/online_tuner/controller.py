"""External sequential controller. Request ingestion continues during all decisions."""

import time
from math import hypot
from .agent import ACTIONS, DIRECTIONS, METRICS, History, append, effects, validate
from .baselines import OUTCOMES, POLICY_ACTIONS, scalar_reward, visible_history
from .deb import ACCEPT, ALPHA, decide, lower
from .observation import TRIGGER, VERIFY, cosine, shift
from .traffic import EngineError, Horizon


def comparable(a, b, theta=VERIFY):
    return a and b and hypot(*shift(a["phi"], b["phi"], theta)) < 1


def persistent_shift(previous, current):
    return (
        previous is not None
        and current is not None
        and min(hypot(*previous), hypot(*current)) >= 1
        and cosine(previous, current) >= 0.5
    )


def diverging(v):
    e = v["e"]
    return e["waiting_last"] - e["waiting_first"] > max(4, 0.25 * e["waiting_first"])


def settled(base, v):
    return (
        not diverging(v)
        and v["e"]["waiting"] <= max(3, 1.5 * base["e"]["waiting"] + 1)
        and v["e"]["j2"] <= max(0.3, 1.5 * base["e"]["j2"])
    )


def after_snapshot(view):
    telemetry = view["e"] if view else {}
    counts = view["score"].counts if view else {}
    metrics = {
        k: telemetry.get(k)
        for k in (
            "itl_p99",
            "j2",
            "ttft_p50",
            "ttft_p95",
            "ttft_p99",
            "ttft_max",
            "cache_hit_rate",
            "retract",
            "waiting",
            "kv_usage",
        )
    }
    breaches = []
    for name, limit in ALPHA.items():
        hits, total = counts.get(name, (0, 0))
        metrics[f"{name}_breach_pct"] = 100 * hits / total if total else None
        if total and lower(hits, total) > limit:
            breaches.append(name)
    return dict(
        after_metrics=metrics,
        after_breaches=sorted(breaches),
        after_assessed=all(counts.get(m, (0, 0))[1] for m in ALPHA),
    )


def window_duration(view, default):
    parts = view.get("parts")
    return sum(b - a for a, b in parts) if parts else default


def queue_slope(view, default_seconds):
    e = view["e"]
    duration = window_duration(view, default_seconds)
    # The centers of the first and last thirds are two thirds of a window apart.
    return (e["waiting_last"] - e["waiting_first"]) / (2 / 3 * duration)


def disaster(base, v, slo, window_seconds=15):
    e = v["e"]
    b = base["e"]
    base_seconds = window_duration(base, 105)
    v_seconds = window_duration(v, window_seconds)
    base_slope = max(0.0, queue_slope(base, 105))
    v_slope = queue_slope(v, window_seconds)
    return {
        k
        for k, test in {
            "itl": (e["itl_p99"] or 0) > max(2 * slo, 1.5 * (b["itl_p99"] or 0)),
            "waiting": e["waiting"] > 10 and v_slope > max(0.5, 1.5 * base_slope),
            "retract": (e["retract"] or 0) / v_seconds
            > max(3 / 15, 3 * (b["retract"] or 0) / base_seconds),
        }.items()
        if test
    }


class Watchdog(Exception):
    def __init__(self, v, signals):
        self.view = v
        self.signals = frozenset(signals)
        super().__init__(", ".join(sorted(self.signals)))


class Controller:
    def __init__(
        self,
        io,
        agent,
        initial,
        root,
        entry=120,
        theta=TRIGGER,
        k=5,
        min_requests=2,
        state_dir=None,
        *,
        policy_only=False,
        whitebox=True,
        watchdog=True,
        drift_gate=True,
    ):
        self.whitebox = whitebox
        self.watchdog = watchdog
        self.drift_gate = drift_gate
        self.actions = POLICY_ACTIONS if policy_only else ACTIONS
        self.metrics = METRICS if whitebox else METRICS & OUTCOMES
        self.io = io
        self.agent = agent
        self.root = root
        self.current = initial
        self.history = History(root, state_dir, mode=agent.mode)
        self.entry = entry
        self.theta = theta
        self.k = k
        self.anchor = None
        self.prev_shift = None
        self.prev_flags = set()
        self.cool_until = 0
        self.hold_until = 0
        self.hold_baseline = None
        self.slo = io.obs.slo_ms
        self.last_switch = 0
        self.min_requests = min_requests
        self.last_safe = initial
        self.safe_configs = [initial]

    def log(self, event, **fields):
        append(self.root / "events.jsonl", dict(t=self.io.now(), event=event, **fields))

    def switch(self, c, why):
        sent = self.io.now()
        try:
            response = self.io.server.switch(c)
        except Exception as exc:
            raise EngineError(f"hot switch: {exc}", config=c) from exc
        self.current = c
        self.last_switch = self.io.now()
        self.log(
            "switch",
            reason=why,
            config=c,
            sent=sent,
            ack=self.last_switch,
            response=response,
        )

    def view(self, parts, label, asof=None):
        v = self.io.view(parts, asof)
        if v:
            v["parts"] = parts
            append(
                self.root / "windows.jsonl",
                dict(
                    t=self.io.now(),
                    label=label,
                    asof=asof,
                    parts=parts,
                    phi=v["phi"],
                    **v["e"],
                    pending=v["pending"],
                    frozen=v["frozen"],
                    controller_config=self.current,
                ),
            )
        return v if v and v["e"]["arrivals"] >= self.min_requests else None

    def block(self, c, base, label):
        self.switch(c, label)
        start = self.last_switch
        prev = set()
        for i in range(1, 9):
            self.io.wait(start + 15 * i)
            if self.watchdog and base and label.startswith("New"):
                v = self.view(((start + 15 * (i - 1), start + 15 * i),), "watch")
                if v:
                    danger = disaster(base, v, self.slo)
                    if danger & prev:
                        raise Watchdog(v, danger & prev)
                    prev = danger
                else:
                    prev = set()
        return ((start + 15, start + 120),)

    def anchor_shift(self, phi, window_start, ref=None):
        ref = self.anchor if ref is None else ref
        if ref is None:
            return None
        vector = shift(ref, phi, self.theta)
        return (*vector[:4], 0, 0) if window_start < 300 else vector

    def propose(self, base, reflection):
        errors = []
        for _ in range(3):
            context = dict(
                W_6d=base["phi"],
                E=base["e"],
                slo_ms=self.slo,
                guard_limits=dict(token=0.01, ttft=0.05, ret=0.02),
                trigger=self.reason,
                current=self.current,
                actions=self.actions,
                startup=self.io.server.limits,
                metric_names=sorted(self.metrics),
                directions=sorted(DIRECTIONS),
                reflection=reflection,
                history=self.history.nearest(base["phi"], self.slo, self.k)
                if self.k
                else [],
                rejection_feedback=list(errors),
            )
            v = self.anchor_shift(base["phi"], base["parts"][0][0])
            if v is not None:
                context["anchor_shift"] = dict(
                    vector=v,
                    norm=hypot(*v),
                    dominant=max(range(6), key=lambda i: abs(v[i])),
                )
            excluded = self.history.blocked + [r["tried_cfg"] for r in reflection]
            if not self.whitebox:
                context["E"] = {k: v for k, v in base["e"].items() if k in OUTCOMES}
                for field in ("reflection", "history"):
                    context[field] = [visible_history(r) for r in context[field]]
            if self.agent.mode == "bandit":
                context = {k: context[k] for k in ("W_6d", "current", "startup")}
            if self.agent.mode in ("heuristic", "bandit"):
                context["excluded"] = excluded
            proposal = None
            try:
                proposal = self.agent.propose_online(
                    context, lambda: self.io.wait(self.io.now())
                )
                self.io.wait(self.io.now())
                c = validate(
                    proposal,
                    self.io.server.limits,
                    self.history.blocked,
                    self.current,
                    self.actions,
                    self.metrics,
                )
                append(
                    self.root / "agent.jsonl",
                    dict(t=self.io.now(), input=context, output=proposal),
                )
                return proposal, c
            except (ValueError, KeyError, TypeError, OSError) as exc:
                errors.append(str(exc))
                append(
                    self.root / "agent.jsonl",
                    dict(
                        t=self.io.now(), input=context, output=proposal, error=str(exc)
                    ),
                )
                # Transport retries belong to the client. Only a malformed
                # proposal benefits from another round with rejection feedback.
                if isinstance(exc, OSError):
                    return None, None
        return None, None

    def evaluate(self, old_parts, new_parts, old, c):
        n = self.view(new_parts, "trial")
        o = self.view(old_parts, "baseline")
        if (
            not o
            or not n
            or not all(total for v in (o, n) for _, total in v["score"].counts.values())
        ):
            self.log("insufficient_evidence", reason="empty or undersized trial window")
            return "inconclusive", o, n
        if self.drift_gate and not comparable(o, n):
            return "inconclusive_drift", o, n
        changed = {k for k in c if c[k] != old[k]}
        if changed == {"radix_eviction_policy"} and not n["e"]["eviction_count"]:
            self.log("insufficient_evidence", reason="no observed eviction")
            return "inconclusive", o, n
        old_close, new_close = old_parts[-1][1], new_parts[-1][1]
        self.io.wait(old_close + 30)
        o = self.view(old_parts, "old_tail", asof=old_close + 30)
        for grace in (0, 15, 30):
            self.io.wait(new_close + grace)
            n = self.view(new_parts, "new_tail", asof=new_close + grace)
            if not n or not n["score"].pending:
                break
        if not o or not n:
            return "inconclusive", o, n
        return decide(o["score"], n["score"]), o, n

    def fault(self, tried, old, reason):
        self.history.block(tried, reason)
        self.log("tier0", error=reason, blacklisted=tried)
        if old in self.history.blocked:
            old = next(
                (
                    c
                    for c in reversed(self.safe_configs)
                    if c not in self.history.blocked
                ),
                None,
            )
            if old is None:
                raise RuntimeError(
                    "No previously verified safe configuration survives the blacklist"
                )
        self.io.fault.clear()
        if self.io.server.alive():
            try:
                self.switch(old, "tier0_rollback")
                return
            except EngineError:
                pass
        self.io.server.restart(old)
        self.current = old
        self.last_switch = self.io.now()
        self.log("restart", config=old)

    def trial(self, c, old, base, parts):
        try:
            new_parts = self.block(c, base, "New1")
            return self.evaluate(parts, new_parts, old, c)
        except Watchdog as exc:
            self.switch(old, "tier1_rollback")
            t = self.last_switch
            self.io.wait(t + 30)
            recovery = self.view(((t, t + 30),), "recovery")
            stable = (
                recovery
                and comparable(base, recovery, TRIGGER)
                and comparable(exc.view, recovery, TRIGGER)
                and not disaster(base, recovery, self.slo, window_seconds=30)
                and (base["score"].flags() or settled(base, recovery))
            )
            decision = "watchdog_reject" if stable else "inconclusive"
            self.log(
                "tier1",
                reason=str(exc),
                attribution=decision,
                base_breaches=sorted(base["score"].flags()),
                rollback_ack=t,
            )
            return decision, base, exc.view

    def exit(self, status, v):
        if status in ("commit", "budget_exhausted"):
            if self.current not in self.safe_configs:
                self.safe_configs.append(self.current)
            self.anchor = v["phi"]
            self.hold_until = 0
            self.hold_baseline = None
            if all(n for _, n in v["score"].counts.values()) and v["score"].flags():
                self.hold_until = self.io.now() + 900
                self.hold_baseline = v
        self.cool_until = self.io.now() + (
            self.entry if status != "inconclusive" else 60
        )
        self.prev_shift = None
        self.prev_flags = set()
        self.log(
            status, anchor=self.anchor, config=self.current, hold_until=self.hold_until
        )

    def episode(self, parts, why):
        self.reason = why
        self.last_safe = self.current
        old = self.current.copy()
        base = self.view(parts, "before")
        if not base or not all(n for _, n in base["score"].counts.values()):
            return
        self.log("episode", reason=why, baseline=old)
        if self.agent.mode == "bandit":
            self.agent.observe(old, base["phi"], scalar_reward(base["score"]))
        feedback = []
        banked = None
        status = "inconclusive"
        for attempt in range(1, 4):
            if self.io.now() + 120 > self.io.seconds:
                break
            proposal, c = self.propose(base, feedback)
            if c is None or self.io.now() + 120 > self.io.seconds:
                break
            o = base
            n = None
            try:
                try:
                    decision, o, n = self.trial(c, old, base, parts)
                except Horizon:
                    decision = "inconclusive"
                if (
                    decision not in ACCEPT
                    and decision != "inconclusive_drift"
                    and self.current != old
                ):
                    self.switch(old, "rollback")
            except EngineError as exc:
                self.fault(exc.config or self.current, old, str(exc))
                decision = "tier0"
            delta, matches, verified = effects(
                (o or base)["e"], n["e"] if n else {}, proposal["predicted_effects"]
            )
            row = dict(
                timestamp=time.time(),
                slo_profile=self.slo,
                W_6d=(n or base)["phi"],
                L_out_diag={
                    k: (n or base)["e"][k]
                    for k in ("mean_output", "cv_output", "completed_cohort")
                },
                old_cfg=old,
                tried_cfg=c,
                predicted_effects=proposal["predicted_effects"],
                observed_effects=delta,
                verdict=decision,
                trigger_reason=why,
                accepted=(
                    None if decision == "inconclusive_drift" else decision in ACCEPT
                ),
                **after_snapshot(n),
                bottleneck_diagnosis=proposal["bottleneck_diagnosis"],
                effect_matches=matches,
                prediction_all_matched=verified,
            )
            if self.agent.mode == "bandit":
                reward = -1.0 if decision in ("tier0", "watchdog_reject") else None
                if (
                    reward is None
                    and n
                    and decision not in ("inconclusive", "inconclusive_drift")
                ):
                    reward = scalar_reward(n["score"])
                self.agent.observe(c, (n or base)["phi"], reward)
                row["reward"] = reward
            self.history.record(row)
            feedback.append(row)
            self.log(
                "trial_result",
                attempt=attempt,
                decision=decision,
                verify_norm=hypot(*shift(o["phi"], n["phi"])) if o and n else None,
            )
            if decision == "inconclusive_drift":
                self.last_safe = c
                self.cool_until = 0
                self.hold_until = 0
                self.hold_baseline = None
                self.prev_flags = set(row["after_breaches"])
                if self.anchor is None:
                    self.anchor = n["phi"]
                vector = self.anchor_shift(n["phi"], n["parts"][0][0])
                self.prev_shift = vector
                self.log(
                    "inconclusive_drift",
                    config=c,
                    anchor=self.anchor,
                    W_after=n["phi"],
                    prev_shift=vector,
                    prev_flags=sorted(self.prev_flags),
                )
                return n["parts"][-1][1]
            if decision in ("repair", "gain"):
                return self.exit("commit", n)
            if decision == "severity_gain":
                old, base, parts = c, n, n["parts"]
                banked = n
                self.last_safe = c
                if c not in self.safe_configs:
                    self.safe_configs.append(c)
                self.log(
                    "banked_improvement",
                    attempt=attempt,
                    config=c,
                    parts=parts,
                    after_breaches=row["after_breaches"],
                )
                continue
            if decision in ("inconclusive", "tier0"):
                break
            if attempt == 3:
                base = o or base
                status = "budget_exhausted"
                break
            if decision == "watchdog_reject":
                continue
            t = self.io.now()
            try:
                self.io.wait(t + 30)
                v = self.view(((t, t + 30),), "retry_recovery")
                if not comparable(base, v, TRIGGER):
                    return self.exit("inconclusive", base)
                if not base["score"].flags() and not settled(base, v):
                    self.log(
                        "refresh_needed",
                        base_breaches=sorted(base["score"].flags()),
                        base_parts=parts,
                        recovery_parts=v["parts"],
                    )
                    parts = self.block(old, None, "Old-refresh")
                    fresh = self.view(parts, "retry_baseline")
                    if not fresh or not all(
                        n for _, n in fresh["score"].counts.values()
                    ):
                        break
                    base = fresh
            except Horizon:
                break
        if banked is not None and self.current == old:
            return self.exit("commit", banked)
        self.exit(status, base)

    def run(self):
        start = 0.0
        while start < self.io.seconds:
            try:
                return self.steady(start)
            except EngineError as exc:
                self.fault(exc.config or self.current, self.last_safe, str(exc))
                self.prev_flags = set()
                self.prev_shift = None
                start = self.io.now()

    def steady(self, start):
        next_guard = start + 120
        previous_hold_drift = None
        entry_start = start
        next_entry = start + self.entry
        while min(next_guard, next_entry) <= self.io.seconds:
            end = min(next_guard, next_entry)
            self.io.wait(end)
            reason = None
            if end == next_guard:
                v = self.view(((end - 120, end),), "guard", end)
                next_guard += 120
                new = (
                    {
                        m
                        for m, (k, n) in v["score"].counts.items()
                        if n and lower(k, n) > ALPHA[m]
                    }
                    if v
                    else set()
                )
                in_hold = end < self.hold_until and self.hold_baseline is not None
                hold_drift = (
                    self.anchor_shift(v["phi"], end - 120, self.hold_baseline["phi"])
                    if in_hold and v
                    else None
                )
                if new & self.prev_flags:
                    if (
                        not in_hold
                        or persistent_shift(previous_hold_drift, hold_drift)
                        or v["e"]["j2"] > 1.5 * self.hold_baseline["e"]["j2"]
                    ):
                        reason = "guard:" + ",".join(sorted(new & self.prev_flags))
                previous_hold_drift = hold_drift
                self.prev_flags = new
            if end == next_entry:
                v = self.view(((entry_start, end),), "entry", end)
                window_start = entry_start
                if not v and end - entry_start < 300:
                    next_entry = entry_start + 300
                else:
                    entry_start = end
                    next_entry = end + self.entry
                if v:
                    if self.anchor is None:
                        self.anchor = v["phi"]
                    vector = self.anchor_shift(v["phi"], window_start)
                    headroom = (
                        v["e"]["itl_p99"] is not None
                        and v["e"]["itl_p99"] < 0.5 * self.slo
                        and v["e"]["j2"] < 0.3
                        and v["e"]["waiting"] < 1
                    )
                    if (
                        persistent_shift(self.prev_shift, vector)
                        and not headroom
                        and not self.prev_flags
                        and end >= self.cool_until
                        and not reason
                    ):
                        reason = "arrival_drift"
                    self.prev_shift = vector
                elif entry_start == end:
                    self.prev_shift = None
            if reason and self.io.now() + 120 < self.io.seconds:
                trial_end = self.episode(((end - 105, end),), reason)
                previous_hold_drift = None
                entry_start = self.io.now() if trial_end is None else trial_end
                next_guard = entry_start + 120
                next_entry = entry_start + self.entry
        self.io.wait(self.io.seconds)
