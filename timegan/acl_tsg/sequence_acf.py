"""Sequence-local lag-one autocorrelation utilities for ACL-TSG.

The estimator pools adjacent-pair vectors across independent sequences. It
never creates a pair across a sequence boundary. Evaluation values are
computed in float64; an undefined pooled variance is reported explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor


DEFAULT_VARIANCE_TOLERANCE = 1e-12


class UndefinedACFError(ValueError):
    """Raised when lag-one autocorrelation has degenerate pooled variance."""


@dataclass(frozen=True)
class ACF1Diagnostics:
    value: float | None
    sequence_count: int
    return_count: int
    pair_count: int
    pooled_x_variance: float
    pooled_y_variance: float
    zero_variance_sequence_count: int
    variance_tolerance: float
    undefined_reason: str | None = None


def close_returns_from_ohlcv_sequences(sequences: np.ndarray) -> np.ndarray:
    """Return within-sequence Close log returns from (N, T, 5) OHLCV arrays.

    The first row in each sequence is its starting level, so this returns
    exactly T-1 Close returns per sequence and never compares adjacent
    sequences.
    """

    array = np.asarray(sequences, dtype=np.float64)
    if array.ndim != 3 or array.shape[0] == 0 or array.shape[1] < 3 or array.shape[2] != 5:
        raise ValueError("sequences must have shape (N > 0, T >= 3, 5).")
    close = array[:, :, 3]
    if not np.isfinite(close).all() or np.any(close <= 0):
        raise ValueError("Close values must be finite and positive.")
    returns = np.log(close[:, 1:] / close[:, :-1])
    if not np.isfinite(returns).all():
        raise ValueError("Close-return calculation produced non-finite values.")
    return returns


def _validate_tolerance(variance_tolerance: float) -> float:
    if not math.isfinite(variance_tolerance) or variance_tolerance < 0:
        raise ValueError("variance_tolerance must be finite and nonnegative.")
    return float(variance_tolerance)


def sequence_lag1_acf_numpy(
    close_returns: np.ndarray,
    *,
    variance_tolerance: float = DEFAULT_VARIANCE_TOLERANCE,
) -> ACF1Diagnostics:
    """Estimate pooled Pearson lag-1 ACF from independent return sequences.

    For each sequence, preceding and following returns form pairs. The pair
    vectors are concatenated, centered separately by their pooled means, and
    correlated. A constant individual sequence is counted diagnostically;
    the estimator is undefined only when either pooled lag vector has
    variance at or below ``variance_tolerance``.
    """

    tolerance = _validate_tolerance(variance_tolerance)
    values = np.asarray(close_returns, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] < 2:
        raise ValueError("close_returns must have shape (N > 0, steps >= 2).")
    if not np.isfinite(values).all():
        raise ValueError("close_returns contains non-finite values.")

    left = values[:, :-1].reshape(-1)
    right = values[:, 1:].reshape(-1)
    left_centered = left - np.mean(left, dtype=np.float64)
    right_centered = right - np.mean(right, dtype=np.float64)
    left_variance = float(np.mean(np.square(left_centered), dtype=np.float64))
    right_variance = float(np.mean(np.square(right_centered), dtype=np.float64))
    zero_variance_sequences = int(
        np.count_nonzero(np.var(values, axis=1, dtype=np.float64) <= tolerance)
    )

    reason = None
    value: float | None
    if left_variance <= tolerance or right_variance <= tolerance:
        value = None
        reason = "pooled lag-vector variance is at or below tolerance"
    else:
        covariance = float(np.mean(left_centered * right_centered, dtype=np.float64))
        estimate = covariance / math.sqrt(left_variance * right_variance)
        if not math.isfinite(estimate):
            value = None
            reason = "pooled Pearson estimate is non-finite"
        else:
            value = float(estimate)

    return ACF1Diagnostics(
        value=value,
        sequence_count=int(values.shape[0]),
        return_count=int(values.size),
        pair_count=int(left.size),
        pooled_x_variance=left_variance,
        pooled_y_variance=right_variance,
        zero_variance_sequence_count=zero_variance_sequences,
        variance_tolerance=tolerance,
        undefined_reason=reason,
    )


def sequence_lag1_acf_torch(
    close_returns: Tensor,
    *,
    variance_tolerance: float = DEFAULT_VARIANCE_TOLERANCE,
) -> Tensor:
    """Differentiable pooled lag-1 ACF; raises instead of inventing zero.

    Casting the generated values to float64 preserves autograd connectivity
    while making the pooled moments more stable. Only scalar checks used to
    report a degenerate input leave the graph; the returned estimate does not.
    """

    tolerance = _validate_tolerance(variance_tolerance)
    if not isinstance(close_returns, Tensor) or close_returns.ndim != 2:
        raise ValueError("close_returns must be a tensor shaped (N, steps).")
    if close_returns.shape[0] == 0 or close_returns.shape[1] < 2:
        raise ValueError("close_returns must contain sequences with at least two returns.")
    if not close_returns.is_floating_point():
        raise ValueError("close_returns must use a floating-point dtype.")
    if not bool(torch.isfinite(close_returns).all().item()):
        raise ValueError("close_returns contains non-finite values.")

    values = close_returns.to(dtype=torch.float64)
    left = values[:, :-1].reshape(-1)
    right = values[:, 1:].reshape(-1)
    left_centered = left - left.mean()
    right_centered = right - right.mean()
    left_variance = left_centered.square().mean()
    right_variance = right_centered.square().mean()
    if bool((left_variance <= tolerance).item()) or bool((right_variance <= tolerance).item()):
        raise UndefinedACFError(
            "Pooled lag-one ACF is undefined because a lag-vector variance "
            "is at or below variance_tolerance."
        )
    covariance = (left_centered * right_centered).mean()
    estimate = covariance / torch.sqrt(left_variance * right_variance)
    if not bool(torch.isfinite(estimate).item()):
        raise UndefinedACFError("Pooled lag-one ACF is non-finite.")
    return estimate
