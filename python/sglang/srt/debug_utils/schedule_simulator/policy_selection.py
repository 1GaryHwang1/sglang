"""Offline selection from a single window of comparable TTFT observations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.debug_utils.schedule_simulator.ttft import (
        WindowComparison,
        WindowPolicyMetrics,
    )


@dataclass(frozen=True)
class LimitViolation:
    scope: str
    metric: str
    fcfs_ms: float
    candidate_ms: float


@dataclass(frozen=True)
class CandidateAssessment:
    reason: str
    mean_gain_pct: float | None = None
    violations: tuple[LimitViolation, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class PolicyDecision:
    selected_policy: str
    reason: str
    min_gain_pct: float
    candidates: dict[str, CandidateAssessment]


def _fcfs_violations(
    baseline: WindowPolicyMetrics,
    candidate: WindowPolicyMetrics,
    bounds: tuple[int, ...],
) -> tuple[LimitViolation, ...]:
    scopes = ["overall"]
    lower = 0
    for upper in bounds:
        scopes.append(f"({lower},{upper}]")
        lower = upper
    scopes.append(f"({lower},inf)")
    violations = []
    for scope, limit, actual in zip(
        scopes,
        (baseline.ttft, *baseline.ttft_by_input_length),
        (candidate.ttft, *candidate.ttft_by_input_length),
        strict=True,
    ):
        if actual.samples != limit.samples:
            raise ValueError(f"{scope}: different TTFT sample counts")
        if not limit.samples:
            continue
        for metric in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms"):
            fcfs_ms, candidate_ms = getattr(limit, metric), getattr(actual, metric)
            if candidate_ms > fcfs_ms:
                violations.append(LimitViolation(scope, metric, fcfs_ms, candidate_ms))
    return tuple(violations)


def select_window_policy(
    comparison: WindowComparison, *, min_gain_pct: float = 5.0
) -> PolicyDecision:
    """Keep the incumbent or select the eligible candidate with the lowest mean TTFT."""
    if not 0 <= min_gain_pct <= 100:
        raise ValueError("min_gain_pct must be between 0 and 100")
    baseline = comparison.by_policy[comparison.baseline_policy]
    incumbent = comparison.current_policy
    current_mean = comparison.by_policy[incumbent].ttft.mean_ms
    selected = incumbent
    best_mean = math.inf
    assessments = {}
    for name in dict.fromkeys(comparison.candidate_policies):
        if name == incumbent:
            assessments[name] = CandidateAssessment("already_current")
            continue
        if name in comparison.candidate_errors:
            assessments[name] = CandidateAssessment(
                "simulation_failed", error=comparison.candidate_errors[name]
            )
            continue
        candidate = comparison.by_policy[name]
        violations = _fcfs_violations(
            baseline, candidate, comparison.input_token_bounds
        )
        mean = candidate.ttft.mean_ms
        if current_mean is None or mean is None:
            assessments[name] = CandidateAssessment("no_ttft_samples")
            continue
        gain = 100 * (current_mean - mean) / current_mean if current_mean > 0 else None
        if violations:
            assessments[name] = CandidateAssessment("exceeds_fcfs", gain, violations)
        elif mean >= current_mean or mean > current_mean * ((100 - min_gain_pct) / 100):
            assessments[name] = CandidateAssessment("insufficient_gain", gain)
        else:
            assessments[name] = CandidateAssessment("eligible", gain)
            if mean < best_mean:
                selected, best_mean = name, mean
    reason = (
        "lowest_eligible_mean" if selected != incumbent else "no_eligible_candidate"
    )
    return PolicyDecision(selected, reason, min_gain_pct, assessments)
