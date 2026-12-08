"""Deterministic least-squares OHLC feasibility repair for generated rows.

For each finite row, the four OHLC prices are projected jointly onto the
supported order constraints and configured price floor in squared Euclidean
distance. Volume is clamped separately to its nonnegative domain. Feasibility
does not imply improved statistical quality.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from .rules import (
    OHLCV_FIELDS,
    OHLCVValidationReport,
    evaluate_ohlcv,
)


@dataclass(frozen=True)
class OHLCVRepairResult:
    """Separate raw and repaired arrays with matching validation reports."""

    raw_data: np.ndarray
    repaired_data: np.ndarray
    before: OHLCVValidationReport
    after: OHLCVValidationReport
    corrected_row_count: int
    corrected_value_counts: Mapping[str, int]


def _canonical_positions(feature_names: Sequence[str]) -> tuple[int, ...]:
    names = tuple(str(name).strip().casefold() for name in feature_names)
    if len(names) != len(OHLCV_FIELDS):
        raise NotImplementedError(
            "OHLCV repair supports exactly the five OHLCV features."
        )
    if len(set(names)) != len(names):
        raise ValueError("feature_names must not contain duplicates.")
    if set(names) != set(OHLCV_FIELDS):
        raise NotImplementedError(
            "OHLCV repair supports exactly open, high, low, close, and volume."
        )
    return tuple(names.index(field) for field in OHLCV_FIELDS)


def _set_partitions(items: tuple[int, ...]) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Enumerate equality-block partitions in a stable order."""

    if not items:
        return ((),)
    first, *remaining = items
    output: list[tuple[tuple[int, ...], ...]] = []
    for partition in _set_partitions(tuple(remaining)):
        output.append(((first,), *partition))
        for index, block in enumerate(partition):
            output.append(
                partition[:index]
                + ((first, *block),)
                + partition[index + 1:]
            )
    return tuple(output)


# Price indices use the canonical OHLC order: open, high, low, close.
_OHLC_RELATIONS = (
    (2, 0),  # low <= open
    (2, 3),  # low <= close
    (2, 1),  # low <= high (redundant but part of the supported rule set)
    (0, 1),  # open <= high
    (3, 1),  # close <= high
)
_OHLC_PARTITIONS = _set_partitions((0, 1, 2, 3))


def _project_ohlc_prices(prices: np.ndarray, price_floor: float) -> np.ndarray:
    """Project OHLC rows onto their bounded order cone in squared L2 distance.

    For four variables, the optimum's active order constraints form equality
    blocks. Enumerating the 15 set partitions lets us compute every possible
    block-mean candidate, reject infeasible candidates, and choose the one with
    the smallest squared displacement. The floor is applied to each candidate
    block mean. Already feasible rows are copied exactly.
    """

    price_shape = prices.shape
    original = np.asarray(prices, dtype=np.float64).reshape((-1, 4))
    feasible_original = np.all(original >= price_floor, axis=1)
    for lower_index, upper_index in _OHLC_RELATIONS:
        feasible_original &= original[:, lower_index] <= original[:, upper_index]

    projected = original.copy()
    rows_to_project = np.flatnonzero(~feasible_original)
    if rows_to_project.size == 0:
        return projected.reshape(price_shape)

    raw = original[rows_to_project]
    row_scale = np.maximum(np.max(np.abs(raw), axis=1), price_floor)
    scaled_raw = raw / row_scale[:, None]
    best_values = np.empty_like(raw)
    best_cost = np.full(raw.shape[0], np.inf, dtype=np.float64)

    for partition in _OHLC_PARTITIONS:
        candidate = np.empty_like(raw)
        for block in partition:
            if len(block) == 1:
                values = np.maximum(raw[:, block[0]], price_floor)
            else:
                scaled_mean = np.mean(scaled_raw[:, list(block)], axis=1)
                values = np.maximum(scaled_mean * row_scale, price_floor)
            candidate[:, list(block)] = values[:, None]

        feasible = np.ones(raw.shape[0], dtype=bool)
        for lower_index, upper_index in _OHLC_RELATIONS:
            feasible &= candidate[:, lower_index] <= candidate[:, upper_index]
        if not feasible.any():
            continue

        scaled_delta = candidate / row_scale[:, None] - scaled_raw
        cost = np.sum(scaled_delta * scaled_delta, axis=1)
        improve = feasible & (cost < best_cost)
        best_values[improve] = candidate[improve]
        best_cost[improve] = cost[improve]

    if not np.isfinite(best_cost).all():
        raise RuntimeError("No feasible OHLC projection candidate was found.")
    projected[rows_to_project] = best_values
    return projected.reshape(price_shape)


def _as_validation_columns(canonical_rows: np.ndarray) -> dict[str, np.ndarray]:
    flattened = canonical_rows.reshape((-1, len(OHLCV_FIELDS)))
    return {
        name: flattened[:, index]
        for index, name in enumerate(OHLCV_FIELDS)
    }


def repair_ohlcv(
    rows: np.ndarray,
    *,
    feature_names: Sequence[str] = OHLCV_FIELDS,
    price_floor: float = 1e-12,
    cvar_alpha: float = 0.95,
) -> OHLCVRepairResult:
    """Repair finite OHLCV rows deterministically and report violations.

    Accepted arrays have shape ``(rows, 5)`` or ``(samples, steps, 5)``.
    ``feature_names`` identifies the last-axis feature order and is restored in
    the output. Non-finite values and unsupported schemas fail closed.

    Each four-price tuple is projected jointly onto the supported OHLC order
    constraints and price floor, minimizing total squared movement in source
    units. Volume is repaired separately by clamping it to zero or above.
    """

    if not math.isfinite(price_floor) or price_floor <= 0:
        raise ValueError("price_floor must be finite and positive.")
    positions = _canonical_positions(feature_names)
    try:
        raw_in_input_order = np.asarray(rows, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("OHLCV rows must contain numeric values.") from exc

    if raw_in_input_order.ndim not in (2, 3):
        raise ValueError("OHLCV repair expects 2D rows or 3D sequences.")
    if raw_in_input_order.shape[-1] != len(OHLCV_FIELDS):
        raise NotImplementedError(
            "OHLCV repair supports exactly five features on the final axis."
        )
    if any(size == 0 for size in raw_in_input_order.shape[:-1]):
        raise ValueError("OHLCV input must contain at least one row.")
    if raw_in_input_order.shape[-1] == 0:
        raise ValueError("OHLCV input must contain feature values.")

    raw = np.array(raw_in_input_order, dtype=np.float64, copy=True)
    finite_mask = np.isfinite(raw)
    if not finite_mask.all():
        invalid_positions = np.argwhere(~finite_mask)
        sample_positions = invalid_positions[:5].tolist()
        raise ValueError(
            f"OHLCV repair rejects {len(invalid_positions)} non-finite value(s); "
            f"first indices: {sample_positions}."
        )

    canonical_raw = raw[..., list(positions)].copy()
    before = evaluate_ohlcv(
        _as_validation_columns(canonical_raw),
        price_floor=price_floor,
        cvar_alpha=cvar_alpha,
    )

    repaired_canonical = canonical_raw.copy()
    repaired_canonical[..., :4] = _project_ohlc_prices(
        canonical_raw[..., :4], price_floor
    )
    repaired_canonical[..., 4] = np.maximum(canonical_raw[..., 4], 0.0)

    repaired_in_input_order = np.empty_like(raw)
    for canonical_index, input_index in enumerate(positions):
        repaired_in_input_order[..., input_index] = repaired_canonical[..., canonical_index]

    after = evaluate_ohlcv(
        _as_validation_columns(repaired_canonical),
        price_floor=price_floor,
        cvar_alpha=cvar_alpha,
    )
    if after.status.value != "pass":
        raise RuntimeError(
            "OHLCV feasibility repair failed validation; repaired data was not returned."
        )

    changed = repaired_canonical != canonical_raw
    corrected_value_counts = {
        name: int(np.count_nonzero(changed[..., index]))
        for index, name in enumerate(OHLCV_FIELDS)
    }
    corrected_row_count = int(np.count_nonzero(np.any(changed, axis=-1)))

    return OHLCVRepairResult(
        raw_data=raw,
        repaired_data=repaired_in_input_order,
        before=before,
        after=after,
        corrected_row_count=corrected_row_count,
        corrected_value_counts=corrected_value_counts,
    )
