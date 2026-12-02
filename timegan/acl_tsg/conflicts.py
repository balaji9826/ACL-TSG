"""Conservative interval-based hard/soft rule conflict analysis.

Only scalar bounds on OHLCV fields and their built-in ordering relations are
solved here. Unsupported operators/features return UNKNOWN. This checker is
not a general-purpose SMT solver and makes no claims beyond that subset.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import math
from typing import Iterable

from .rules import Rule, RuleKind


class FeasibilityStatus(str, Enum):
    SAT = "sat"
    UNSAT = "unsat"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class RuleConflict:
    rule_ids: tuple[str, ...]
    feature: str
    lower_bound: float
    upper_bound: float
    category: str
    reason: str


@dataclass(frozen=True)
class ResolutionRecommendation:
    rule_id: str
    action: str
    priority: int
    proposed_operator: str | None
    proposed_threshold: float | tuple[float, float] | None
    rationale: str


@dataclass(frozen=True)
class ConflictReport:
    status: FeasibilityStatus
    hard_conflicts: tuple[RuleConflict, ...]
    soft_tradeoffs: tuple[RuleConflict, ...]
    unknown_rule_ids: tuple[str, ...]

    @property
    def can_train(self) -> bool:
        """Training is gated on all enabled hard rules being decidable and SAT."""

        return self.status is FeasibilityStatus.SAT

    @property
    def has_unresolved_soft_tradeoffs(self) -> bool:
        return bool(self.soft_tradeoffs)


@dataclass(frozen=True)
class _Bound:
    value: float
    provenance: frozenset[str]


@dataclass
class _Interval:
    lower: _Bound
    upper: _Bound


_FEATURES = ("open", "high", "low", "close", "volume")
_RELATIONS = (
    ("low", "open", "builtin:low_le_open"),
    ("low", "close", "builtin:low_le_close"),
    ("open", "high", "builtin:open_le_high"),
    ("close", "high", "builtin:close_le_high"),
)


def _as_float(value: object) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Rule bounds must be finite.")
    return number


def _replace_stronger(current: _Bound, value: float, provenance: Iterable[str], *, lower: bool) -> tuple[_Bound, bool]:
    origin = frozenset(provenance)
    stronger = value > current.value if lower else value < current.value
    if stronger:
        return _Bound(value, origin), True
    if value == current.value:
        combined = current.provenance | origin
        if combined != current.provenance:
            return _Bound(current.value, combined), True
    return current, False


def _build_intervals(rules: list[Rule], price_floor: float) -> tuple[dict[str, _Interval], tuple[RuleConflict, ...], tuple[str, ...]]:
    intervals = {
        feature: _Interval(
            lower=_Bound(price_floor if feature != "volume" else 0.0, frozenset({f"builtin:{feature}_domain"})),
            upper=_Bound(math.inf, frozenset()),
        )
        for feature in _FEATURES
    }
    unknown: set[str] = set()
    rule_by_id = {rule.id: rule for rule in rules}

    for rule in rules:
        if not rule.enabled:
            continue
        if rule.feature not in intervals or rule.operator not in {"ge", "le", "between"}:
            unknown.add(rule.id)
            continue
        bounds = intervals[rule.feature]
        if rule.operator == "ge":
            value = _as_float(rule.threshold)
            bounds.lower, _ = _replace_stronger(bounds.lower, value, {rule.id}, lower=True)
        elif rule.operator == "le":
            value = _as_float(rule.threshold)
            bounds.upper, _ = _replace_stronger(bounds.upper, value, {rule.id}, lower=False)
        else:
            lower, upper = (_as_float(value) for value in rule.threshold)
            bounds.lower, _ = _replace_stronger(bounds.lower, lower, {rule.id}, lower=True)
            bounds.upper, _ = _replace_stronger(bounds.upper, upper, {rule.id}, lower=False)

    found: dict[tuple[str, ...], RuleConflict] = {}

    def collect_conflicts() -> bool:
        any_conflict = False
        for feature, bounds in intervals.items():
            if bounds.lower.value <= bounds.upper.value:
                continue
            any_conflict = True
            provenance = bounds.lower.provenance | bounds.upper.provenance
            rule_ids = tuple(sorted(item for item in provenance if item in rule_by_id))
            if not rule_ids:
                continue
            is_soft_tradeoff = any(rule_by_id[item].kind is RuleKind.SOFT for item in rule_ids)
            category = "soft_tradeoff" if is_soft_tradeoff else "hard_conflict"
            found[(feature, *rule_ids)] = RuleConflict(
                rule_ids=rule_ids,
                feature=feature,
                lower_bound=bounds.lower.value,
                upper_bound=bounds.upper.value,
                category=category,
                reason=(
                    f"Constraints imply {feature} >= {bounds.lower.value:g} and "
                    f"{feature} <= {bounds.upper.value:g}."
                ),
            )
        return any_conflict

    # Bound propagation for the built-in partial order. A small fixed point is
    # sufficient for this acyclic OHLC relation graph.
    for _ in range(2 * len(_RELATIONS) + 2):
        changed = False
        for left, right, relation_id in _RELATIONS:
            left_bounds, right_bounds = intervals[left], intervals[right]
            right_upper, updated = _replace_stronger(
                left_bounds.upper,
                right_bounds.upper.value,
                right_bounds.upper.provenance | {relation_id},
                lower=False,
            )
            if updated:
                left_bounds.upper = right_upper
                changed = True

            right_lower, updated = _replace_stronger(
                right_bounds.lower,
                left_bounds.lower.value,
                left_bounds.lower.provenance | {relation_id},
                lower=True,
            )
            if updated:
                right_bounds.lower = right_lower
                changed = True
        collect_conflicts()
        if not changed:
            break

    conflicts = tuple(found[key] for key in sorted(found))
    return intervals, conflicts, tuple(sorted(unknown))


def _report_from(rules: list[Rule], price_floor: float) -> tuple[ConflictReport, dict[str, _Interval]]:
    intervals, conflicts, unknown = _build_intervals(rules, price_floor)
    hard = tuple(conflict for conflict in conflicts if conflict.category == "hard_conflict")
    soft = tuple(conflict for conflict in conflicts if conflict.category == "soft_tradeoff")
    if hard:
        status = FeasibilityStatus.UNSAT
    elif unknown:
        status = FeasibilityStatus.UNKNOWN
    else:
        status = FeasibilityStatus.SAT
    return ConflictReport(status, hard, soft, unknown), intervals


def detect_conflicts(rules: Iterable[Rule], *, price_floor: float = 1e-12) -> ConflictReport:
    """Check enabled scalar bounds against OHLCV domain and order constraints."""

    if not math.isfinite(price_floor) or price_floor <= 0:
        raise ValueError("price_floor must be finite and positive.")
    active = list(rules)
    ids = [rule.id for rule in active]
    if len(ids) != len(set(ids)):
        raise ValueError("Rule ids must be unique within a conflict scan.")
    report, _ = _report_from(active, price_floor)
    return report


def recommend_resolutions(
    rules: Iterable[Rule],
    report: ConflictReport | None = None,
    *,
    price_floor: float = 1e-12,
) -> tuple[ResolutionRecommendation, ...]:
    """Return ranked, non-mutating candidate edits for supported hard conflicts.

    For each candidate rule, the remaining rules are rechecked first. If they
    are feasible, a bound is moved to the nearest compatible interval edge;
    changing a rule to soft is offered as a separately labeled alternative.
    A caller must obtain approval and re-run full-set verification before save.
    """

    active = list(rules)
    current = report or detect_conflicts(active, price_floor=price_floor)
    if current.status is FeasibilityStatus.UNKNOWN or not current.hard_conflicts:
        return ()
    by_id = {rule.id: rule for rule in active}
    involved = {rule_id for conflict in current.hard_conflicts for rule_id in conflict.rule_ids}
    recommendations: list[ResolutionRecommendation] = []

    for rule_id in involved:
        rule = by_id.get(rule_id)
        if rule is None or not rule.enabled:
            continue
        remaining = [candidate for candidate in active if candidate.id != rule_id]
        remaining_report, intervals = _report_from(remaining, price_floor)
        if remaining_report.status is FeasibilityStatus.SAT:
            interval = intervals[rule.feature]
            proposed: float | tuple[float, float] | None = None
            if rule.operator == "ge" and math.isfinite(interval.upper.value):
                proposed = min(float(rule.threshold), interval.upper.value)
            elif rule.operator == "le" and math.isfinite(interval.lower.value):
                proposed = max(float(rule.threshold), interval.lower.value)
            elif rule.operator == "between":
                lower, upper = (float(value) for value in rule.threshold)
                new_lower = max(lower, interval.lower.value)
                new_upper = min(upper, interval.upper.value)
                if new_lower <= new_upper:
                    proposed = (new_lower, new_upper)

            if proposed is not None and proposed != rule.threshold:
                candidate = replace(rule, threshold=proposed)
                candidate_rules = [candidate if item.id == rule_id else item for item in active]
                candidate_report, _ = _report_from(candidate_rules, price_floor)
                if candidate_report.status is FeasibilityStatus.SAT:
                    recommendations.append(ResolutionRecommendation(
                        rule_id=rule_id,
                        action="adjust_bound",
                        priority=rule.priority,
                        proposed_operator=rule.operator,
                        proposed_threshold=proposed,
                        rationale="Moves this bound to the nearest interval edge allowed by the other active rules.",
                    ))

            softened = replace(rule, kind=RuleKind.SOFT)
            softened_rules = [softened if item.id == rule_id else item for item in active]
            softened_report, _ = _report_from(softened_rules, price_floor)
            if softened_report.status is FeasibilityStatus.SAT:
                recommendations.append(ResolutionRecommendation(
                    rule_id=rule_id,
                    action="change_to_soft",
                    priority=rule.priority,
                    proposed_operator=None,
                    proposed_threshold=None,
                    rationale="Keeps this rule as an explicit weighted tradeoff instead of a blocking hard requirement.",
                ))

    # Lower-priority rules are surfaced first; ties use rule id/action so the
    # recommendations are stable across runs.
    return tuple(sorted(recommendations, key=lambda item: (item.priority, item.rule_id, item.action)))


def verify_rule_change(
    rules: Iterable[Rule],
    changed_rule: Rule,
    *,
    price_floor: float = 1e-12,
) -> tuple[tuple[Rule, ...], ConflictReport]:
    """Apply one candidate immutably and verify the entire enabled rule set."""

    original = list(rules)
    matches = [index for index, rule in enumerate(original) if rule.id == changed_rule.id]
    if len(matches) != 1:
        raise ValueError("Changed rule id must match exactly one existing rule.")
    updated = list(original)
    updated[matches[0]] = changed_rule
    report = detect_conflicts(updated, price_floor=price_floor)
    if report.status is not FeasibilityStatus.SAT:
        raise ValueError(f"Rule change is not verified feasible (status={report.status.value}).")
    return tuple(updated), report
