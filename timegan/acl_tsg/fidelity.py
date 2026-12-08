"""Statistical and temporal fidelity metrics for saved OHLCV sequences.

These functions do not train or alter TimeGAN. Synthetic arrays are expected
in original OHLCV units with shape (sequences, time, 5). The first row of each
synthetic sequence is omitted from transition metrics because saved pipeline
metadata does not include the sampled reconstruction anchor for that row.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from scipy.stats import kurtosis, ks_2samp, skew, wasserstein_distance
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


OHLCV_FEATURES = ("open", "high", "low", "close", "volume")
RETURN_FEATURES = (
    "open_log_return",
    "high_log_return",
    "low_log_return",
    "close_log_return",
    "volume_log_change",
)


def _optional_stat(value: float) -> float | None:
    result = float(value)
    return result if np.isfinite(result) else None


def _finite_ohlcv(values: np.ndarray, label: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 5 or array.shape[0] < 2:
        raise ValueError(f"{label} must have shape (rows >= 2, 5).")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} contains non-finite values.")
    if np.any(array[:, :4] <= 0):
        raise ValueError(f"{label} contains non-positive OHLC prices.")
    if np.any(array[:, 4] < 0):
        raise ValueError(f"{label} contains negative Volume.")
    return array


def transition_features(rows: np.ndarray) -> np.ndarray:
    """Return four log prices relative to prior Close and log-volume change.

    The first row in each supplied series is a starting level, not a
    reconstructable transition, so the returned array has one fewer row.
    """

    array = _finite_ohlcv(rows, "OHLCV series")
    previous_close = array[:-1, 3]
    price_returns = np.log(array[1:, :4] / previous_close[:, None])
    log_volume = np.log1p(array[:, 4])
    volume_change = np.diff(log_volume)
    result = np.column_stack((price_returns, volume_change))
    if not np.isfinite(result).all():
        raise ValueError("Computed transition features are non-finite.")
    return result


def sequence_transition_groups(sequences: np.ndarray, label: str) -> tuple[np.ndarray, ...]:
    """Convert each generated sequence independently; never cross boundaries."""

    array = np.asarray(sequences, dtype=np.float64)
    if array.ndim != 3 or array.shape[0] == 0 or array.shape[1] < 2 or array.shape[2] != 5:
        raise ValueError(f"{label} must have shape (sequences >= 1, steps >= 2, 5).")
    return tuple(transition_features(sequence) for sequence in array)


def _groups(values: Sequence[np.ndarray], label: str, feature_count: int = 5) -> tuple[np.ndarray, ...]:
    groups = tuple(np.asarray(group, dtype=np.float64) for group in values)
    if not groups or any(group.ndim != 2 or group.shape[1] != feature_count or len(group) == 0 for group in groups):
        raise ValueError(f"{label} must contain non-empty 2D groups with {feature_count} columns.")
    if any(not np.isfinite(group).all() for group in groups):
        raise ValueError(f"{label} contains non-finite values.")
    return groups


def concatenate_groups(values: Sequence[np.ndarray], label: str) -> np.ndarray:
    return np.concatenate(_groups(values, label), axis=0)


def feature_summary(values: np.ndarray, feature_names: Sequence[str]) -> dict[str, dict[str, float | None]]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != len(feature_names) or len(array) == 0:
        raise ValueError("Feature summary requires a non-empty matrix matching feature_names.")
    if not np.isfinite(array).all():
        raise ValueError("Feature summary input contains non-finite values.")

    result: dict[str, dict[str, float | None]] = {}
    for index, name in enumerate(feature_names):
        column = array[:, index]
        deviation = float(np.std(column))
        result[str(name)] = {
            "count": int(len(column)),
            "mean": float(np.mean(column)),
            "standard_deviation_population": deviation,
            "minimum": float(np.min(column)),
            "q01": float(np.quantile(column, 0.01)),
            "q05": float(np.quantile(column, 0.05)),
            "median": float(np.quantile(column, 0.50)),
            "q95": float(np.quantile(column, 0.95)),
            "q99": float(np.quantile(column, 0.99)),
            "maximum": float(np.max(column)),
            "skewness": _optional_stat(skew(column, bias=False)) if deviation > 0 and len(column) > 2 else None,
            "excess_kurtosis": _optional_stat(kurtosis(column, fisher=True, bias=False)) if deviation > 0 and len(column) > 3 else None,
        }
    return result


def compare_distributions(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    cand = np.asarray(candidate, dtype=np.float64).reshape(-1)
    if ref.size == 0 or cand.size == 0:
        raise ValueError("Distribution comparison requires non-empty samples.")
    if not np.isfinite(ref).all() or not np.isfinite(cand).all():
        raise ValueError("Distribution comparison requires finite samples.")
    return {
        "wasserstein_1": float(wasserstein_distance(ref, cand)),
        "ks_d": float(ks_2samp(ref, cand, method="auto").statistic),
    }


def distribution_comparisons(
    datasets: Mapping[str, np.ndarray],
    reference_names: Sequence[str],
    feature_names: Sequence[str],
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    for name, values in datasets.items():
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != len(feature_names) or len(array) == 0 or not np.isfinite(array).all():
            raise ValueError(f"Dataset {name!r} has an invalid shape or non-finite values.")
    if any(name not in datasets for name in reference_names):
        raise ValueError("A requested distribution reference is missing.")

    output = {}
    for candidate_name, candidate in datasets.items():
        output[candidate_name] = {}
        for reference_name in reference_names:
            reference = datasets[reference_name]
            output[candidate_name][reference_name] = {
                feature: compare_distributions(reference[:, index], candidate[:, index])
                for index, feature in enumerate(feature_names)
            }
    return output


def rolling_volatility_groups(groups: Sequence[np.ndarray], window: int) -> tuple[np.ndarray, ...]:
    """Population SD over rolling windows, independently within each group."""

    if window < 2:
        raise ValueError("Volatility window must be at least 2 transitions.")
    arrays = _groups(groups, "Return groups")
    outputs = []
    for group in arrays:
        if len(group) < window:
            continue
        outputs.append(np.stack([np.std(group[i:i + window], axis=0) for i in range(len(group) - window + 1)]))
    if not outputs:
        raise ValueError("No return group is long enough for the volatility window.")
    return tuple(outputs)


def _pearson(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or len(right) != len(left):
        return None
    if float(np.std(left)) == 0.0 or float(np.std(right)) == 0.0:
        return None
    value = float(np.corrcoef(left, right)[0, 1])
    return value if np.isfinite(value) else None


def autocorrelation_by_feature(
    groups: Sequence[np.ndarray],
    feature_names: Sequence[str],
    max_lag: int = 5,
) -> dict[str, dict[str, float | None]]:
    if max_lag < 1:
        raise ValueError("max_lag must be positive.")
    arrays = _groups(groups, "Autocorrelation groups", len(feature_names))
    result = {str(feature): {} for feature in feature_names}
    for lag in range(1, max_lag + 1):
        for index, feature in enumerate(feature_names):
            left_parts = [group[:-lag, index] for group in arrays if len(group) > lag]
            right_parts = [group[lag:, index] for group in arrays if len(group) > lag]
            key = f"lag_{lag}"
            if not left_parts:
                result[str(feature)][key] = None
            else:
                result[str(feature)][key] = _pearson(np.concatenate(left_parts), np.concatenate(right_parts))
    return result


def correlation_matrix(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] < 2 or len(array) < 2 or not np.isfinite(array).all():
        raise ValueError("Correlation requires a finite 2D matrix with at least two rows and columns.")
    matrix = np.corrcoef(array, rowvar=False)
    return np.asarray(matrix, dtype=np.float64)


def correlation_difference(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float | None]:
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if ref.shape != cand.shape or ref.ndim != 2 or ref.shape[0] != ref.shape[1]:
        raise ValueError("Correlation matrices must be square and have matching shapes.")
    mask = ~np.eye(ref.shape[0], dtype=bool)
    valid = mask & np.isfinite(ref) & np.isfinite(cand)
    if not valid.any():
        return {"mean_absolute_off_diagonal_difference": None, "maximum_absolute_off_diagonal_difference": None}
    differences = np.abs(ref[valid] - cand[valid])
    return {
        "mean_absolute_off_diagonal_difference": float(np.mean(differences)),
        "maximum_absolute_off_diagonal_difference": float(np.max(differences)),
    }


def sequence_windows(groups: Sequence[np.ndarray], length: int) -> np.ndarray:
    if length < 1:
        raise ValueError("Window length must be positive.")
    arrays = _groups(groups, "Sequence groups")
    windows = [
        group[start:start + length]
        for group in arrays
        for start in range(max(0, len(group) - length + 1))
    ]
    if not windows:
        raise ValueError("No groups are long enough to form a sequence window.")
    return np.stack(windows)


def temporal_diversity(
    sequences: np.ndarray,
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
) -> dict[str, float | int | None]:
    array = np.asarray(sequences, dtype=np.float64)
    mean = np.asarray(feature_mean, dtype=np.float64)
    scale = np.asarray(feature_scale, dtype=np.float64)
    if array.ndim != 3 or array.shape[0] == 0 or array.shape[1] < 2 or array.shape[2] != 5:
        raise ValueError("Diversity input must have shape (sequences >= 1, steps >= 2, 5).")
    if mean.shape != (5,) or scale.shape != (5,) or not np.isfinite(array).all() or not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("Diversity scaling parameters or sequence values are invalid.")
    if np.any(scale <= 0):
        raise ValueError("Diversity feature scales must be positive.")

    standardized = (array - mean[None, None, :]) / scale[None, None, :]
    embeddings = standardized.reshape(len(array), -1)
    if len(array) > 1:
        covariance = np.cov(embeddings, rowvar=False, ddof=0)
        eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0.0)
        total = float(eigenvalues.sum())
        if total > 0:
            probabilities = eigenvalues[eigenvalues > 0] / total
            effective_rank = float(np.exp(-np.sum(probabilities * np.log(probabilities))))
        else:
            effective_rank = 0.0
    else:
        effective_rank = None
    step_distances = np.linalg.norm(np.diff(standardized, axis=1), axis=2)
    return {
        "sequence_count": int(len(array)),
        "sequence_length": int(array.shape[1]),
        "embedding_dimension": int(embeddings.shape[1]),
        "effective_covariance_rank": effective_rank,
        "effective_rank_fraction": (effective_rank / embeddings.shape[1]) if effective_rank is not None else None,
        "mean_standardized_adjacent_transition_distance": float(np.mean(step_distances)),
    }


def supervised_next_step(
    groups: Sequence[np.ndarray],
    context_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    if context_steps < 1:
        raise ValueError("context_steps must be positive.")
    arrays = _groups(groups, "Predictive utility groups")
    xs, ys = [], []
    for group in arrays:
        for end in range(context_steps, len(group)):
            xs.append(group[end - context_steps:end].reshape(-1))
            ys.append(group[end])
    if not xs:
        raise ValueError("Insufficient transitions for the requested predictive context.")
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def _predictive_scores(
    predictions: np.ndarray,
    targets: np.ndarray,
    feature_names: Sequence[str],
) -> dict[str, object]:
    residual = predictions - targets
    by_feature = {}
    for index, name in enumerate(feature_names):
        errors = residual[:, index]
        target = targets[:, index]
        denominator = float(np.sum((target - np.mean(target)) ** 2))
        by_feature[str(name)] = {
            "mae": float(np.mean(np.abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors * errors))),
            "rmse_over_test_standard_deviation": (
                float(np.sqrt(np.mean(errors * errors)) / np.std(target))
                if np.std(target) > 0
                else None
            ),
            "r2": (float(1.0 - np.sum(errors * errors) / denominator) if denominator > 0 else None),
        }
    return {
        "test_examples": int(len(targets)),
        "mean_feature_rmse": float(np.mean([item["rmse"] for item in by_feature.values()])),
        "mean_feature_rmse_over_test_standard_deviation": float(
            np.mean([
                item["rmse_over_test_standard_deviation"]
                for item in by_feature.values()
                if item["rmse_over_test_standard_deviation"] is not None
            ])
        ),
        "features": by_feature,
    }


def ridge_predictive_utility(
    training_groups: Sequence[np.ndarray],
    test_groups: Sequence[np.ndarray],
    feature_names: Sequence[str] = RETURN_FEATURES,
    context_steps: int = 3,
    alpha: float = 1.0,
) -> dict[str, object]:
    """Fit a standardized multi-output Ridge one-step forecaster (train-only)."""

    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Ridge alpha must be finite and positive.")
    train_x, train_y = supervised_next_step(training_groups, context_steps)
    test_x, test_y = supervised_next_step(test_groups, context_steps)
    if len(train_x) < 2 or len(test_x) < 2:
        raise ValueError("Predictive utility needs at least two train and test examples.")

    x_scaler = StandardScaler().fit(train_x)
    y_scaler = StandardScaler().fit(train_y)
    model = Ridge(alpha=alpha)
    model.fit(x_scaler.transform(train_x), y_scaler.transform(train_y))
    prediction = y_scaler.inverse_transform(model.predict(x_scaler.transform(test_x)))
    score = _predictive_scores(prediction, test_y, feature_names)
    score["training_examples"] = int(len(train_x))
    score["context_steps"] = int(context_steps)
    score["model"] = "Ridge(alpha=1.0) with input and target scalers fit on the training source only"
    return score


def zero_return_predictive_utility(
    test_groups: Sequence[np.ndarray],
    feature_names: Sequence[str] = RETURN_FEATURES,
    context_steps: int = 3,
) -> dict[str, object]:
    _, test_y = supervised_next_step(test_groups, context_steps)
    score = _predictive_scores(np.zeros_like(test_y), test_y, feature_names)
    score["training_examples"] = 0
    score["context_steps"] = int(context_steps)
    score["model"] = "Zero-transition baseline; no fitting"
    return score


def _matrix_record(matrix: np.ndarray) -> list[list[float | None]]:
    return [
        [float(value) if np.isfinite(value) else None for value in row]
        for row in np.asarray(matrix, dtype=np.float64)
    ]


def evaluate_phase2_fidelity(
    real_training: np.ndarray,
    real_test: np.ndarray,
    baseline_sequences: np.ndarray,
    repaired_sequences: np.ndarray,
    *,
    max_lag: int = 5,
    volatility_window: int = 5,
    predictive_context: int = 3,
) -> dict[str, object]:
    """Evaluate real train/test and baseline/repaired OHLCV collections."""

    train = _finite_ohlcv(real_training, "Real training data")
    test = _finite_ohlcv(real_test, "Real test data")
    baseline = np.asarray(baseline_sequences, dtype=np.float64)
    repaired = np.asarray(repaired_sequences, dtype=np.float64)
    if baseline.shape != repaired.shape or baseline.ndim != 3 or baseline.shape[2] != 5:
        raise ValueError("Baseline and repaired sequences must have matching (N, T, 5) shapes.")
    if baseline.shape[0] == 0 or baseline.shape[1] < 2:
        raise ValueError("Generated sequences must be non-empty and at least two steps long.")
    baseline_groups = tuple(_finite_ohlcv(sequence, "Baseline sequence") for sequence in baseline)
    repaired_groups = tuple(_finite_ohlcv(sequence, "Repaired sequence") for sequence in repaired)

    level_groups = {
        "real_training": (train,),
        "real_test": (test,),
        "synthetic_baseline": baseline_groups,
        "synthetic_repaired": repaired_groups,
    }
    level_matrices = {name: concatenate_groups(groups, name) for name, groups in level_groups.items()}

    return_groups = {
        "real_training": (transition_features(train),),
        "real_test": (transition_features(test),),
        "synthetic_baseline": sequence_transition_groups(baseline, "Baseline sequences"),
        "synthetic_repaired": sequence_transition_groups(repaired, "Repaired sequences"),
    }
    return_matrices = {name: concatenate_groups(groups, name) for name, groups in return_groups.items()}

    volatility_groups = {
        name: rolling_volatility_groups(groups, volatility_window)
        for name, groups in return_groups.items()
    }
    volatility_matrices = {name: concatenate_groups(groups, name) for name, groups in volatility_groups.items()}

    references = ("real_training", "real_test")
    level_comparisons = distribution_comparisons(level_matrices, references, OHLCV_FEATURES)
    return_comparisons = distribution_comparisons(return_matrices, references, RETURN_FEATURES)
    volatility_comparisons = distribution_comparisons(volatility_matrices, references, RETURN_FEATURES)

    train_return_matrix = return_matrices["real_training"]
    return_mean = np.mean(train_return_matrix, axis=0)
    return_scale = np.std(train_return_matrix, axis=0)
    return_scale = np.where(return_scale > 0, return_scale, 1.0)
    return_window_length = baseline.shape[1] - 1
    diversity_sequences = {
        "real_training": sequence_windows(return_groups["real_training"], return_window_length),
        "real_test": sequence_windows(return_groups["real_test"], return_window_length),
        "synthetic_baseline": np.stack(return_groups["synthetic_baseline"]),
        "synthetic_repaired": np.stack(return_groups["synthetic_repaired"]),
    }

    predictive = {
        "zero_return_reference": zero_return_predictive_utility(
            return_groups["real_test"], context_steps=predictive_context
        ),
        "trtr_real_training": ridge_predictive_utility(
            return_groups["real_training"], return_groups["real_test"],
            context_steps=predictive_context,
        ),
        "tstr_synthetic_baseline": ridge_predictive_utility(
            return_groups["synthetic_baseline"], return_groups["real_test"],
            context_steps=predictive_context,
        ),
        "tstr_synthetic_repaired": ridge_predictive_utility(
            return_groups["synthetic_repaired"], return_groups["real_test"],
            context_steps=predictive_context,
        ),
    }

    def correlation_suite(matrices: Mapping[str, np.ndarray]) -> dict[str, object]:
        correlations = {name: correlation_matrix(values) for name, values in matrices.items()}
        differences = {
            candidate: {
                reference: correlation_difference(correlations[reference], correlations[candidate])
                for reference in references
            }
            for candidate in matrices
        }
        return {
            "matrices": {name: _matrix_record(matrix) for name, matrix in correlations.items()},
            "mean_absolute_off_diagonal_difference": differences,
        }

    level_autocorrelation = {
        name: autocorrelation_by_feature(groups, OHLCV_FEATURES, max_lag)
        for name, groups in level_groups.items()
    }
    return_autocorrelation = {
        name: autocorrelation_by_feature(groups, RETURN_FEATURES, max_lag)
        for name, groups in return_groups.items()
    }

    return {
        "sample_sizes": {
            "level_rows": {name: int(len(values)) for name, values in level_matrices.items()},
            "transition_vectors": {name: int(len(values)) for name, values in return_matrices.items()},
            "volatility_windows": {name: int(len(values)) for name, values in volatility_matrices.items()},
            "temporal_sequences": {name: int(len(values)) for name, values in diversity_sequences.items()},
            "predictive_utility": {
                name: {
                    "training_examples": score["training_examples"],
                    "test_examples": score["test_examples"],
                }
                for name, score in predictive.items()
            },
        },
        "level_statistics": {
            name: feature_summary(values, OHLCV_FEATURES)
            for name, values in level_matrices.items()
        },
        "level_distribution_distances": level_comparisons,
        "return_definitions": {
            "open_high_low_close": "log(current OHLC / previous Close), within each real split or generated sequence",
            "volume": "difference in log1p(Volume), within each real split or generated sequence",
            "synthetic_boundary": "first row of each generated sequence excluded from transition metrics because per-sequence reconstruction anchors are not saved",
        },
        "return_statistics": {
            name: feature_summary(values, RETURN_FEATURES)
            for name, values in return_matrices.items()
        },
        "return_distribution_distances": return_comparisons,
        "rolling_volatility": {
            "window_transitions": int(volatility_window),
            "definition": "population standard deviation within rolling windows; no window crosses a generated sequence boundary",
            "statistics": {
                name: feature_summary(values, RETURN_FEATURES)
                for name, values in volatility_matrices.items()
            },
            "distribution_distances": volatility_comparisons,
        },
        "autocorrelation": {
            "levels": level_autocorrelation,
            "returns": return_autocorrelation,
            "method": "Pearson autocorrelation at each lag; generated pairs are pooled only from within-sequence pairs",
        },
        "cross_feature_correlation": {
            "levels": correlation_suite(level_matrices),
            "returns": correlation_suite(return_matrices),
            "feature_order_levels": list(OHLCV_FEATURES),
            "feature_order_returns": list(RETURN_FEATURES),
        },
        "temporal_diversity": {
            "definition": "effective rank of covariance over flattened return-window embeddings, plus mean standardized adjacent-transition distance; scaling fit on real training returns only",
            "return_window_length": int(return_window_length),
            "statistics": {
                name: temporal_diversity(values, return_mean, return_scale)
                for name, values in diversity_sequences.items()
            },
        },
        "predictive_utility": {
            "task": "predict the next five-feature return vector from the previous context_steps return vectors",
            "metrics": predictive,
            "interpretation": "TRTR trains and tests on real train/test; TSTR trains on synthetic transitions and tests on the same held-out real transitions. This is a fixed Ridge benchmark, not a full utility study.",
        },
    }
