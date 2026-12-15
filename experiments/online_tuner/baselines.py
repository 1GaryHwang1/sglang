"""Candidate generators for the shared online controller."""

import math
import random

from .agent import ACTIONS, DEFAULT, SYSTEM
from .benchmark_static import CONFIGS
from .deb import ALPHA, lower
from .observation import TRIGGER, shift


OUTCOMES = {
    "itl_p99",
    "j2",
    "ttft_p50",
    "ttft_p95",
    "ttft_p99",
    "ttft_max",
    "tpot_ms",
    "retract",
    "counts",
    "output_tps",
}
POLICY_ACTIONS = {
    k: v if k == "schedule_policy" else [DEFAULT[k]] for k, v in ACTIONS.items()
}
OUTCOME_SYSTEM = """Tune SGLang from the six arrival coordinates and observed outcomes.
Coordinates are log arrival rate, log mean input, squashed interarrival CV, squashed input CV,
prefix reuse and squashed hot-set/capacity ratio. ITL is in milliseconds and TTFT in seconds.
First clear significant token, TTFT and retraction breaches (limits 1%, 5%, 2%). For compliant
settings seek at least 10% lower J2. For two breaching settings seek 20% lower severity.
Use the legal actions, retrieved outcomes and trial feedback. Return a JSON object with
bottleneck_diagnosis, candidate_config (all six keys), predicted_effects (metric to direction)
and rationale. accepted and after_breaches describe the outcome, trigger_reason the trigger."""
POLICY_SYSTEM = (
    SYSTEM
    + """
Only schedule_policy may change. Keep the other five fields at the singleton values in actions.
Choose among fcfs, spf, hrrn, lpm and lof and return the full configuration."""
)


def visible_history(row):
    # Free-text diagnoses and prior free-text explanations may quote hidden telemetry.
    fields = (
        "timestamp",
        "W_6d",
        "slo_profile",
        "old_cfg",
        "tried_cfg",
        "accepted",
        "verdict",
        "after_breaches",
        "after_assessed",
        "trigger_reason",
    )
    clean = {k: row[k] for k in fields if k in row}
    for name in (
        "after_metrics",
        "predicted_effects",
        "observed_effects",
        "effect_matches",
    ):
        clean[name] = {
            k: v
            for k, v in row.get(name, {}).items()
            if k in OUTCOMES
            or k in {"token_breach_pct", "ttft_breach_pct", "ret_breach_pct"}
        }
    return clean


def proposal(config, why, metric="j2"):
    return dict(
        candidate_config=config,
        bottleneck_diagnosis=why,
        rationale=why,
        predicted_effects={metric: "down"},
    )


def legal(config, context):
    return (
        config != context["current"]
        and config not in context["excluded"]
        and all(config[k] <= v for k, v in context["startup"].items())
        and config["chunked_prefill_size"] <= config["max_prefill_tokens"]
    )


class Heuristic:
    mode = "heuristic"

    def propose_online(self, ctx, check_engine):
        current, e = ctx["current"], ctx["E"]
        breach = {
            k for k, (hits, n) in e["counts"].items() if n and lower(hits, n) > ALPHA[k]
        }
        chunk = current["chunked_prefill_size"]
        cap = current["max_running_requests"]
        policy = current["schedule_policy"]
        choices = []

        def add(why, metric, **changes):
            choices.append(proposal(current | changes, why, metric))

        if "token" in breach:
            if chunk <= 1024 and e["running"] >= 16:
                add(
                    "Limit concurrent decode interference",
                    "itl_p99",
                    enable_mixed_chunk=False,
                    max_running_requests=min(cap, 64),
                )
            if chunk > 512:
                add(
                    "Reduce per-step prefill work",
                    "itl_p99",
                    chunked_prefill_size=chunk // 2,
                    max_prefill_tokens=max(4096, current["max_prefill_tokens"] // 2),
                )
        if "ttft" in breach or e["j2"] >= 1:
            if ctx["W_6d"][3] > 0.5 and policy == "fcfs":
                for name in ("hrrn", "spf"):
                    add(
                        "Prioritize shorter heterogeneous prompts",
                        "j2",
                        schedule_policy=name,
                        max_prefill_tokens=16384,
                    )
            if (
                chunk <= 1024
                and policy in ("spf", "hrrn")
                and (
                    e["waiting_last"] > max(4, 2 * e["waiting_first"] + 1)
                    or "ret" in breach
                )
            ):
                add(
                    "Reduce admission pressure and protect older requests",
                    "j2",
                    schedule_policy="fcfs",
                    enable_mixed_chunk=False,
                    max_running_requests=min(cap, 64),
                )
        if (e["cache_capture_gap"] or 0) > 0.15 and (e["eviction_count"] or 0) > 0:
            for limit in (32, 16):
                add(
                    "Protect reused prefixes from eviction",
                    "j2",
                    radix_eviction_policy="lfu",
                    max_running_requests=min(cap, limit),
                )
            add("Schedule on matching prefixes", "j2", schedule_policy="lpm")
        if "ret" in breach:
            for limit in (64, 32, 16):
                if limit < cap:
                    add(
                        "Reduce decode retractions",
                        "retract",
                        max_running_requests=limit,
                    )
        # Ordered one-knob neighbours also cover arrival-only triggers and exhausted rules.
        for knob, values in ACTIONS.items():
            i = values.index(current[knob])
            for value in sorted(values, key=lambda v: abs(values.index(v) - i)):
                add("Explore a legal neighbouring configuration", "j2", **{knob: value})
        return next(p for p in choices if legal(p["candidate_config"], ctx))


ARMS = dict(CONFIGS)
ARMS.update(
    {
        "lpm1024": DEFAULT
        | dict(
            schedule_policy="lpm", chunked_prefill_size=1024, max_prefill_tokens=4096
        ),
        "fcfs2048": DEFAULT | dict(chunked_prefill_size=2048, max_prefill_tokens=4096),
        "lpm_lfu32": CONFIGS["spf32"] | dict(schedule_policy="lpm"),
        "hrrn64": CONFIGS["hrrn"] | dict(max_running_requests=64),
        "lof2048": DEFAULT | dict(schedule_policy="lof", chunked_prefill_size=2048),
        "spf512": CONFIGS["d64"] | dict(schedule_policy="spf"),
        "fcfs1024": DEFAULT | dict(chunked_prefill_size=1024, max_prefill_tokens=8192),
        "lru32": CONFIGS["spf32"] | dict(radix_eviction_policy="lru"),
    }
)


def scalar_reward(score):
    if not all(n for _, n in score.counts.values()):
        return None
    if score.flags():
        return -1 + 1 / (1 + score.severity())
    return 1 / (1 + score.j)


class Bandit:
    mode = "bandit"

    def __init__(self):
        self.order = list(ARMS)
        random.Random(42).shuffle(self.order)
        self.samples = []

    def observe(self, config, phi, reward):
        if reward is not None:
            self.samples.append((config, phi, reward))

    def propose_online(self, ctx, check_engine):
        # Similar recent contexts count more. A symmetric unit pseudocount at zero
        # allows exploitation within a short episode, even before all arms are sampled.
        phi = ctx["W_6d"]
        counts = {name: 1.0 for name in self.order}
        rewards = dict.fromkeys(self.order, 0.0)
        for age, (config, past, reward) in enumerate(reversed(self.samples)):
            name = next(k for k in self.order if ARMS[k] == config)
            weight = 0.95**age * math.exp(
                -0.5 * math.hypot(*shift(past, phi, TRIGGER)) ** 2
            )
            counts[name] += weight
            rewards[name] += weight * reward
        total = sum(counts.values())
        eligible = [k for k in self.order if legal(ARMS[k], ctx)]
        if not eligible:
            raise ValueError("all eligible arms exhausted")
        name = max(
            eligible,
            key=lambda k: (
                rewards[k] / counts[k] + 0.5 * math.sqrt(math.log(total) / counts[k])
            ),
        )
        return proposal(ARMS[name], f"Discounted contextual UCB arm {name}")


def oracle_schedule(stages, b_name):
    if b_name not in ("hrrn", "spf16"):
        raise ValueError("invalid B calibration")
    names = dict(A="hrrn", B=b_name, C_pressure="default", D_stable="d64", A2="hrrn")
    return [(stage["seconds"][0], CONFIGS[names[stage["name"]]]) for stage in stages]
