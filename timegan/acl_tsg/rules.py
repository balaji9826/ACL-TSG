"""Rule definitions and common, per-sample violation evaluation.

This module intentionally has no dependency on the TimeGAN implementation.
Violation magnitudes are nonnegative and normalized by a caller-supplied scale.
The same functions are intended for training diagnostics and held-out scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Mapping, Sequence

import numpy as np


class RuleKind(str, Enum):
    HARD = "hard"
    SOFT = "soft"


class ConstraintStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Rule:
    """A versionable scalar feature constraint.

    Supported operators are ``ge``, ``le``, and inclusive ``between``.
    Other strings are retained so the conflict checker can report UNKNOWN
    instead of misrepresenting an unsupported rule as feasible.
    """

    id: str
    name: str
    feature: str
    operator: str
    threshold: float | tuple[float, float]
    kind: RuleKind = RuleKind.SOFT
    priority: int = 50
    weight: float = 1.0
    tolerance: float = 0.0
    enabled: bool = True

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("Rule id cannot be empty.")
        if not self.name.strip():
            raise ValueError("Rule name cannot be empty.")
        if not self.feature.strip():
            raise ValueError("Rule feature cannot be empty.")
        try:
            object.__setattr__(self, "kind", RuleKind(self.kind))
        except ValueError as exc:
            raise ValueError("Rule kind must be 'hard' or 'soft'.") from exc
        if not 0 <= self.priority <= 100:
            raise ValueError("Rule priority must be between 0 and 100.")
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("Rule weight must be finite and nonnegative.")
        if not math.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("Rule tolerance must be finite and nonnegative.")

        if self.operator in {"ge", "le"}:
            if isinstance(self.threshold, (tuple, list)) or not _finite_number(self.threshold):
                raise ValueError(f"Operator {self.operator!r} requires one finite number.")
        elif self.operator == "between":
            if not isinstance(self.threshold, (tuple, list)) or len(self.threshold) != 2:
                raise ValueError("Operator 'between' requires a (lower, upper) pair.")
            lower, upper = self.threshold
            if not _finite_number(lower) or not _finite_number(upper) or lower > upper:
                raise ValueError("'between' requires finite bounds with lower <= upper.")


@dataclass(frozen=True)
class ViolationSummary:
    count: int
    mean: float
    maximum: float
    p50: float
    p90: float
    p95: float
    p99: float
    cvar: float
    violation_count: int
    violation_rate: float
    invalid_count: int
    tolerance: float
    alpha: float


@dataclass(frozen=True)
class OHLCVValidationReport:
    status: ConstraintStatus
    row_count: int
    invalid_row_count: int
    column_mapping: Mapping[str, str]
    rules: Mapping[str, ViolationSummary]


# Canonical schema and supported pairwise ordering rules. Keep these shared by
# validation, conflict analysis, and feasibility repair.
OHLCV_FIELDS = ("open", "high", "low", "close", "volume")
OHLCV_ORDER_RULES = (
    ("low", "open"),
    ("low", "close"),
    ("low", "high"),
    ("open", "high"),
    ("close", "high"),
)


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def cvar_upper_tail(values: Sequence[float] | np.ndarray, alpha: float = 0.95) -> float:
    """Return empirical upper-tail CVaR using fractional boundary mass.

    For ``n`` values, the tail mass is ``m = (1 - alpha) * n``. Values are
    sorted descending; the calculation averages the largest ``floor(m)``
    values and the fractional share of the next value, then divides by ``m``.
    Thus alpha=0 is the ordinary mean, and when m < 1 CVaR equals the maximum.
    NaN is rejected; positive infinity is preserved for invalid violations.
    """

    if not math.isfinite(alpha) or not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must be finite and satisfy 0 <= alpha < 1.")
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("CVaR requires a non-empty one-dimensional array.")
    if np.isnan(array).any():
        raise ValueError("CVaR input cannot contain NaN.")

    descending = np.sort(array)[::-1]
    tail_mass = (1.0 - alpha) * array.size
    whole_count = int(math.floor(tail_mass))
    fractional_count = tail_mass - whole_count
    total = float(np.sum(descending[:whole_count])) if whole_count else 0.0
    if fractional_count > 0.0:
        total += fractional_count * float(descending[whole_count])
    return total / tail_mass


def evaluate_rule(
    rule: Rule,
    values: Sequence[float] | np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """Compute one normalized, nonnegative violation per sample.

    The hinge definitions are shared by training diagnostics and evaluation:
    ge: max(threshold - x, 0) / scale; le: max(x - threshold, 0) / scale;
    between: max(lower - x, x - upper, 0) / scale.
    Non-finite input values receive infinite violation and are never hidden.
    """

    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive.")
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("Rule evaluation expects one value per sample.")

    finite = np.isfinite(array)
    result = np.full(array.shape, np.inf, dtype=np.float64)
    if rule.operator == "ge":
        threshold = float(rule.threshold)
        result[finite] = np.maximum(threshold - array[finite], 0.0) / scale
    elif rule.operator == "le":
        threshold = float(rule.threshold)
        result[finite] = np.maximum(array[finite] - threshold, 0.0) / scale
    elif rule.operator == "between":
        lower, upper = (float(value) for value in rule.threshold)
        result[finite] = np.maximum.reduce(
            [lower - array[finite], array[finite] - upper, np.zeros(finite.sum())]
        ) / scale
    else:
        raise NotImplementedError(f"Unsupported rule operator: {rule.operator!r}")
    return result


def violation_summary(
    violations: Sequence[float] | np.ndarray,
    tolerance: float = 0.0,
    alpha: float = 0.95,
) -> ViolationSummary:
    """Summarize per-sample violations, including tail and invalid counts."""

    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative.")
    array = np.asarray(violations, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("Violation summary requires a non-empty 1D array.")
    if np.isnan(array).any():
        raise ValueError("Violation values cannot contain NaN; use infinity for invalid samples.")
    if np.any(array < 0):
        raise ValueError("Violation magnitudes must be nonnegative.")

    invalid_count = int(np.count_nonzero(~np.isfinite(array)))
    violation_count = int(np.count_nonzero(array > tolerance))
    ordered = np.sort(array)

    def linear_quantile(q: float) -> float:
        position = q * (ordered.size - 1)
        lower_index = int(math.floor(position))
        upper_index = int(math.ceil(position))
        lower_value = float(ordered[lower_index])
        upper_value = float(ordered[upper_index])
        if lower_index == upper_index:
            return lower_value
        if math.isinf(lower_value) or math.isinf(upper_value):
            return math.inf
        fraction = position - lower_index
        return lower_value + fraction * (upper_value - lower_value)

    quantiles = [linear_quantile(q) for q in (0.50, 0.90, 0.95, 0.99)]
    return ViolationSummary(
        count=int(array.size),
        mean=float(np.mean(array)),
        maximum=float(np.max(array)),
        p50=quantiles[0],
        p90=quantiles[1],
        p95=quantiles[2],
        p99=quantiles[3],
        cvar=cvar_upper_tail(array, alpha=alpha),
        violation_count=violation_count,
        violation_rate=float(violation_count / array.size),
        invalid_count=invalid_count,
        tolerance=float(tolerance),
        alpha=float(alpha),
    )


def _as_column(data: Any, column: str) -> np.ndarray:
    try:
        values = data[column]
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"Mapped OHLCV column {column!r} is missing.") from exc
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Mapped OHLCV column {column!r} must be numeric.") from exc
    if array.ndim != 1:
        raise ValueError(f"Mapped OHLCV column {column!r} must be one-dimensional.")
    return array


def evaluate_ohlcv(
    data: Any,
    column_mapping: Mapping[str, str] | None = None,
    *,
    price_floor: float = 1e-12,
    cvar_alpha: float = 0.95,
) -> OHLCVValidationReport:
    """Validate mapped OHLCV rows and return per-rule violation summaries.

    ``data`` may be a mapping of column name to values or a DataFrame-like
    object. Canonical fields must be explicitly mapped when source names differ.
    """

    required = OHLCV_FIELDS
    if not math.isfinite(price_floor) or price_floor <= 0:
        raise ValueError("price_floor must be finite and positive.")
    mapping = dict(column_mapping or {name: name for name in required})
    if set(mapping) != set(required) or any(not str(v).strip() for v in mapping.values()):
        raise ValueError("column_mapping must map exactly open, high, low, close, and volume.")

    columns = {name: _as_column(data, mapping[name]) for name in required}
    lengths = {len(values) for values in columns.values()}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
        raise ValueError("Mapped OHLCV columns must have equal, nonzero lengths.")
    row_count = next(iter(lengths))
    matrix = np.column_stack([columns[name] for name in required])
    row_finite = np.isfinite(matrix).all(axis=1)
    invalid_rows = ~row_finite

    def normalized_violation(raw: np.ndarray, reference: np.ndarray) -> np.ndarray:
        finite_reference = np.abs(reference[np.isfinite(reference)])
        scale = float(np.median(finite_reference)) if finite_reference.size else 1.0
        scale = max(scale, price_floor)
        result = np.full(raw.shape, np.inf, dtype=np.float64)
        finite = np.isfinite(raw)
        result[finite] = np.maximum(raw[finite], 0.0) / scale
        return result

    raw_violations: dict[str, np.ndarray] = {}
    for name in required:
        values = columns[name]
        if name in {"open", "high", "low", "close"}:
            raw_violations[f"ohlcv:{name}_positive"] = price_floor - values
        else:
            raw_violations["ohlcv:volume_nonnegative"] = -values

    for left, right in OHLCV_ORDER_RULES:
        raw_violations[f"ohlcv:{left}_le_{right}"] = columns[left] - columns[right]

    summaries: dict[str, ViolationSummary] = {}
    for rule_id, raw in raw_violations.items():
        feature = rule_id.split(":", 1)[1].split("_", 1)[0]
        reference = columns.get(feature, columns["close"])
        normalized = normalized_violation(raw, reference)
        invalid_rows |= (~np.isfinite(raw)) | (raw > 0.0)
        summaries[rule_id] = violation_summary(normalized, tolerance=0.0, alpha=cvar_alpha)

    return OHLCVValidationReport(
        status=(
            ConstraintStatus.PASS
            if not invalid_rows.any() and all(s.violation_count == 0 for s in summaries.values())
            else ConstraintStatus.FAIL
        ),
        row_count=row_count,
        invalid_row_count=int(np.count_nonzero(invalid_rows)),
        column_mapping=mapping,
        rules=summaries,
    )
