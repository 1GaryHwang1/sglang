"""External sequential controller. Request ingestion continues during all decisions."""

import time
from math import hypot
from .agent import ACTIONS, DIRECTIONS, METRICS, History, append, effects, validate
from .baselines import OUTCOMES, POLICY_ACTIONS, scalar_reward, visible_history
from .deb import ACCEPT, ALPHA, bounded, lower
from .observation import TRIGGER, cosine, pooled, shift
from .traffic import EngineError, Horizon


def comparable(a, b):
    return a and b and hypot(*shift(a["phi"], b["phi"])) < 1


def diverging(v):
    e = v["e"]
    return e["waiting_last"] > max(4, 2 * e["waiting_first"] + 1)


def recovered(base, v):
    return (
        comparable(base, v)
        and not diverging(v)
        and v["e"]["waiting"] <= max(3, 1.5 * base["e"]["waiting"] + 1)
        and v["e"]["j2"] <= max(0.3, 1.5 * base["e"]["j2"])
    )


def after_snapshot(view):
    telemetry = view["e"] if view else {}
    counts = view["score"].counts if view else {}
    metrics = {
        k: telemetry.get(k)
        for k in ("itl_p99", "j2", "cache_hit_rate", "retract", "waiting", "kv_usage")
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


def disaster(base, v, slo, window_seconds=15):
    e = v["e"]
    b = base["e"]
    return {
        k
        for k, test in {
            "itl": (e["itl_p99"] or 0) > max(2 * slo, 1.5 * (b["itl_p99"] or 0)),
            "waiting": diverging(v) and e["waiting"] > max(4, 2 * b["waiting"] + 1),
            "retract": (e["retract"] or 0) / window_seconds
            > max(3 / 15, 3 * (b["retract"] or 0) / 105),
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
        entry=180,
        theta=TRIGGER,
        k=5,
        min_requests=2,
        state_dir=None,
        *,
        policy_only=False,
        whitebox=True,
        watchdog=True,
        switchback=True,
    ):
        self.whitebox = whitebox
        self.watchdog = watchdog
        self.switchback = switchback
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
            if self.anchor is not None:
                v = shift(self.anchor, base["phi"], self.theta)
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
        if not o or not n:
            self.log("insufficient_evidence", reason="empty or undersized trial window")
            return "inconclusive", o, n
        if self.switchback and not comparable(o, n):
            self.log("switchback")
            old_parts = self.block(old, None, "Old-switchback")
            o = self.view(old_parts, "fresh_old")
            if not o:
                self.log(
                    "insufficient_evidence", reason="empty or undersized Old switchback"
                )
                return "inconclusive", o, n
            if not comparable(o, n):
                second = self.block(c, o, "New2")
                new_parts = pooled(new_parts, second)
                n = self.view(new_parts, "ABA")
                if not comparable(o, n):
                    self.log(
                        "inconclusive_drift" if n else "insufficient_evidence",
                        reason="ABA comparison",
                    )
                    return "inconclusive", o, n
        changed = {k for k in c if c[k] != old[k]}
        if changed == {"radix_eviction_policy"} and not n["e"]["eviction_count"]:
            self.log("insufficient_evidence", reason="no observed eviction")
            return "inconclusive", o, n
        close = max(old_parts[-1][1], new_parts[-1][1])
        for grace in (0, 15, 30):
            self.io.wait(close + grace)
            o = self.view(old_parts, "old_tail")
            n = self.view(new_parts, "new_tail")
            decision = bounded(o["score"], n["score"])
            if decision != "inconclusive":
                return decision, o, n
        self.log("insufficient_evidence", reason="tail or exposure unresolved at +30s")
        return "inconclusive", o, n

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
                and recovered(base, recovery)
                and comparable(exc.view, recovery)
                and not disaster(base, recovery, self.slo, window_seconds=30)
            )
            decision = "watchdog_reject" if stable else "inconclusive"
            self.log("tier1", reason=str(exc), attribution=decision)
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
        if not base:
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
                if decision in ACCEPT:
                    if self.current != c:
                        self.switch(c, "commit_after_switchback")
                elif self.current != old:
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
                accepted=decision in ACCEPT,
                **after_snapshot(n),
                bottleneck_diagnosis=proposal["bottleneck_diagnosis"],
                effect_matches=matches,
                prediction_all_matched=verified,
            )
            if self.agent.mode == "bandit":
                reward = -1.0 if decision in ("tier0", "watchdog_reject") else None
                if reward is None and n and decision != "inconclusive":
                    reward = scalar_reward(n["score"])
                self.agent.observe(c, (n or base)["phi"], reward)
                row["reward"] = reward
            self.history.record(row)
            feedback.append(row)
            self.log("trial_result", attempt=attempt, decision=decision)
            if decision in ("repair", "gain"):
                return self.exit("commit", n)
            if decision == "severity_gain":
                # Use the actual scored candidate cohort, including both wings after ABA.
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
            t = self.io.now()
            try:
                self.io.wait(t + 30)
                v = self.view(((t, t + 30),), "retry_recovery")
                if not v or diverging(base) or not recovered(base, v):
                    parts = self.block(old, None, "Old-refresh")
                    fresh = self.view(parts, "retry_baseline")
                    if not fresh:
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
        previous_hold_drift = False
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
                hold_drift = bool(
                    in_hold
                    and v
                    and hypot(*shift(self.hold_baseline["phi"], v["phi"], self.theta))
                    >= 1
                )
                if new & self.prev_flags:
                    if (
                        not in_hold
                        or (previous_hold_drift and hold_drift)
                        or v["e"]["j2"] > 1.5 * self.hold_baseline["e"]["j2"]
                    ):
                        reason = "guard:" + ",".join(sorted(new & self.prev_flags))
                previous_hold_drift = hold_drift
                self.prev_flags = new
            if end == next_entry:
                v = self.view(((entry_start, end),), "entry", end)
                warmup = entry_start < 300
                if not v and end - entry_start < 300:
                    next_entry = entry_start + 300
                else:
                    entry_start = end
                    next_entry = end + self.entry
                if v:
                    if self.anchor is None:
                        self.anchor = v["phi"]
                    vector = shift(self.anchor, v["phi"], self.theta)
                    if warmup:
                        vector = (*vector[:4], 0, 0)
                    headroom = (
                        v["e"]["itl_p99"] is not None
                        and v["e"]["itl_p99"] < 0.5 * self.slo
                        and v["e"]["j2"] < 0.3
                        and v["e"]["waiting"] < 1
                    )
                    if (
                        self.prev_shift
                        and min(hypot(*vector), hypot(*self.prev_shift)) >= 1
                        and cosine(vector, self.prev_shift) >= 0.5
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
                self.episode(((end - 105, end),), reason)
                previous_hold_drift = False
                start = self.io.now()
                entry_start = start
                next_guard = start + 120
                next_entry = start + self.entry
        self.io.wait(self.io.seconds)
