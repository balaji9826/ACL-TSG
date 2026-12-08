"""Read-only, RNG-isolated diagnostics for TimeGAN training stages.

The observer never participates in the loss graph or optimizer updates. It
uses precomputed private noise/anchor banks for checkpoint inference and saves
immutable model/optimizer snapshots alongside stage metrics.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping

import numpy as np
import torch
from scipy.spatial.distance import cdist, pdist

from acl_tsg.fidelity import (
    OHLCV_FEATURES,
    RETURN_FEATURES,
    autocorrelation_by_feature,
    compare_distributions,
    correlation_difference,
    correlation_matrix,
    feature_summary,
    ridge_predictive_utility,
    rolling_volatility_groups,
    sequence_transition_groups,
    transition_features,
)
from acl_tsg.return_preprocessing import inverse_generated_sequences
from acl_tsg.rules import evaluate_ohlcv


METRIC_VARIANCE_TOLERANCE = 1e-12
DEFAULT_NEAR_DUPLICATE_THRESHOLDS = (0.005, 0.01, 0.02, 0.05)


def _effective_rank(values: np.ndarray, *, variance_tolerance: float = METRIC_VARIANCE_TOLERANCE) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] < 1:
        return {"value": None, "status": "UNDEFINED", "total_variance": None}
    centered = array - np.mean(array, axis=0, keepdims=True)
    covariance = centered.T @ centered / array.shape[0]
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0.0)
    total = float(eigenvalues.sum())
    if not math.isfinite(total) or total <= variance_tolerance:
        return {"value": None, "status": "UNDEFINED", "total_variance": total,
                "eigenvalues": eigenvalues.tolist()}
    probabilities = eigenvalues[eigenvalues > variance_tolerance * 1e-3] / total
    probabilities = probabilities / probabilities.sum()
    value = float(np.exp(-np.sum(probabilities * np.log(probabilities))))
    return {"value": value, "status": "DEFINED", "total_variance": total,
            "eigenvalues": eigenvalues.tolist()}


def _distance_summary(values: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"count": 0, "mean": None, "std": None, "minimum": None,
                "p05": None, "median": None, "p95": None, "maximum": None}
    quantiles = np.quantile(array, [0.05, 0.5, 0.95])
    return {
        "count": int(array.size), "mean": float(np.mean(array)),
        "std": float(np.std(array)), "minimum": float(np.min(array)),
        "p05": float(quantiles[0]), "median": float(quantiles[1]),
        "p95": float(quantiles[2]), "maximum": float(np.max(array)),
    }


def cross_sequence_diversity(
    sequences: np.ndarray,
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
    *,
    thresholds: tuple[float, ...] = DEFAULT_NEAR_DUPLICATE_THRESHOLDS,
    variance_tolerance: float = METRIC_VARIANCE_TOLERANCE,
) -> dict[str, Any]:
    """Measure independent sequence diversity without joining boundaries.

    Each sequence is converted to its within-sequence transition rows,
    standardized by training-only statistics and flattened. Distances are
    Euclidean RMS over transition-feature dimensions.
    """
    array = np.asarray(sequences, dtype=np.float64)
    mean = np.asarray(feature_mean, dtype=np.float64)
    scale = np.asarray(feature_scale, dtype=np.float64)
    if array.ndim != 3 or array.shape[0] < 1 or array.shape[1] < 2 or array.shape[2] != 5:
        raise ValueError("sequences must have shape (N >= 1, T >= 2, 5).")
    if mean.shape != (5,) or scale.shape != (5,) or not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("feature_mean and feature_scale must be finite length-5 vectors.")
    if np.any(scale <= 0) or not np.isfinite(array).all():
        raise ValueError("feature scales must be positive and sequence values finite.")
    if any(not math.isfinite(value) or value < 0 for value in thresholds):
        raise ValueError("near-duplicate thresholds must be finite and nonnegative.")

    transitions = np.stack([transition_features(sequence) for sequence in array])
    standardized = (transitions - mean[None, None, :]) / scale[None, None, :]
    vectors = standardized.reshape(len(array), -1)
    dimensions = vectors.shape[1]
    position_variance = np.var(standardized, axis=0, ddof=0)
    if len(vectors) > 1:
        distances = pdist(vectors, metric="euclidean") / math.sqrt(dimensions)
        matrix = cdist(vectors, vectors, metric="euclidean") / math.sqrt(dimensions)
        np.fill_diagonal(matrix, np.inf)
        nearest = np.min(matrix, axis=1)
        pair_summary = _distance_summary(distances)
        nearest_summary = _distance_summary(nearest)
        near = {
            str(threshold): {
                "near_neighbor_sequences": int(np.count_nonzero(nearest <= threshold)),
                "near_neighbor_sequence_rate": float(np.mean(nearest <= threshold)),
                "near_pairs": int(np.count_nonzero(distances <= threshold)),
                "pair_rate": float(np.mean(distances <= threshold)),
            }
            for threshold in thresholds
        }
    else:
        distances = np.empty(0, dtype=np.float64)
        nearest = np.empty(0, dtype=np.float64)
        pair_summary = _distance_summary(distances)
        nearest_summary = _distance_summary(nearest)
        near = {str(threshold): {
            "near_neighbor_sequences": 0, "near_neighbor_sequence_rate": None,
            "near_pairs": 0, "pair_rate": None,
        } for threshold in thresholds}

    exact_unique = int(np.unique(vectors, axis=0).shape[0])
    return {
        "sequence_count": int(len(array)), "sequence_length": int(array.shape[1]),
        "transition_count_per_sequence": int(array.shape[1] - 1),
        "flattened_dimension": int(dimensions), "valid_within_sequence_transitions": int(len(array) * (array.shape[1] - 1)),
        "pair_count": int(len(distances)), "exact_unique_sequences": exact_unique,
        "exact_duplicate_sequences": int(len(array) - exact_unique),
        "pairwise_rms_distance": pair_summary,
        "nearest_neighbor_rms_distance": nearest_summary,
        "near_duplicate_thresholds": near,
        "position_feature_variance": position_variance.tolist(),
        "mean_position_variance_by_feature": np.mean(position_variance, axis=0).tolist(),
        "flattened_sequence_covariance_effective_rank": _effective_rank(
            vectors, variance_tolerance=variance_tolerance
        ),
        "variance_tolerance": float(variance_tolerance),
    }


def _pooled_correlation(left: np.ndarray, right: np.ndarray, tolerance: float) -> dict[str, Any]:
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    left_centered = left - left.mean()
    right_centered = right - right.mean()
    left_var = float(np.mean(left_centered ** 2))
    right_var = float(np.mean(right_centered ** 2))
    if left_var <= tolerance or right_var <= tolerance:
        value = None
        status = "UNDEFINED_ZERO_VARIANCE"
    else:
        value = float(np.mean(left_centered * right_centered) / math.sqrt(left_var * right_var))
        status = "DEFINED"
    return {"value": value, "status": status, "left_variance": left_var,
            "right_variance": right_var, "pair_count": int(left.size)}


def within_sequence_diversity(
    sequences: np.ndarray,
    training_close_return_std: float,
    *,
    training_feature_mean: np.ndarray | None = None,
    training_feature_scale: np.ndarray | None = None,
    variance_tolerance: float = METRIC_VARIANCE_TOLERANCE,
) -> dict[str, Any]:
    """Measure temporal diversity using only transitions within each sequence."""
    array = np.asarray(sequences, dtype=np.float64)
    if array.ndim != 3 or array.shape[0] < 1 or array.shape[1] < 2 or array.shape[2] != 5:
        raise ValueError("sequences must have shape (N >= 1, T >= 2, 5).")
    if not np.isfinite(array).all() or not math.isfinite(training_close_return_std) or training_close_return_std <= 0:
        raise ValueError("Sequences must be finite and training return scale positive.")
    transitions = np.stack([transition_features(sequence) for sequence in array])
    close = transitions[:, :, 3]
    per_sequence_std = np.std(close, axis=1, ddof=0)
    feature_mean = (
        np.zeros(5, dtype=np.float64) if training_feature_mean is None
        else np.asarray(training_feature_mean, dtype=np.float64)
    )
    feature_scale = (
        np.ones(5, dtype=np.float64) if training_feature_scale is None
        else np.asarray(training_feature_scale, dtype=np.float64)
    )
    if feature_mean.shape != (5,) or feature_scale.shape != (5,) or not np.isfinite(feature_mean).all() or not np.isfinite(feature_scale).all() or np.any(feature_scale <= 0):
        raise ValueError("Training feature mean/scale must be finite length-5 vectors with positive scales.")
    standardized_transitions = (transitions - feature_mean[None, None, :]) / feature_scale[None, None, :]

    acf: dict[str, Any] = {}
    for lag in range(1, min(5, close.shape[1] - 1) + 1):
        left = close[:, :-lag].reshape(-1)
        right = close[:, lag:].reshape(-1)
        result = _pooled_correlation(left, right, variance_tolerance)
        result["lag"] = lag
        result["pairs_per_sequence"] = int(close.shape[1] - lag)
        result["uncertainty_note"] = (
            "High: only two within-sequence pairs per sequence at this lag."
            if close.shape[1] - lag <= 2 else None
        )
        acf[f"lag_{lag}"] = result

    temporal_ranks: list[dict[str, Any]] = []
    feature_covariances: list[np.ndarray] = []
    covariance_denominator = max(1, close.shape[1] - 2)
    for transitions_i in standardized_transitions:
        centered = transitions_i - transitions_i.mean(axis=0, keepdims=True)
        temporal_cov = centered @ centered.T / covariance_denominator
        eigenvalues = np.maximum(np.linalg.eigvalsh(temporal_cov), 0.0)
        total = float(eigenvalues.sum())
        if total <= variance_tolerance:
            temporal_ranks.append({"value": None, "status": "UNDEFINED", "total_variance": total,
                                   "eigenvalues": eigenvalues.tolist()})
        else:
            probabilities = eigenvalues[eigenvalues > variance_tolerance * 1e-3] / total
            probabilities = probabilities / probabilities.sum()
            temporal_ranks.append({
                "value": float(np.exp(-np.sum(probabilities * np.log(probabilities)))),
                "status": "DEFINED", "total_variance": total,
                "eigenvalues": eigenvalues.tolist(),
            })
        feature_covariances.append(centered.T @ centered / covariance_denominator)

    rolling = []
    window = min(5, close.shape[1])
    for sequence_returns in close:
        rolling.extend(
            float(np.std(sequence_returns[start:start + window], ddof=0))
            for start in range(close.shape[1] - window + 1)
        )
    position_mean = np.mean(close, axis=0)
    position_var = np.var(close, axis=0, ddof=0)
    defined_ranks = [item["value"] for item in temporal_ranks if item["value"] is not None]
    return {
        "sequence_count": int(len(array)), "close_return_count_per_sequence": int(close.shape[1]),
        "valid_within_sequence_close_returns": int(close.size),
        "close_return_std": _distance_summary(per_sequence_std),
        "close_return_std_ratio_to_training": _distance_summary(per_sequence_std / training_close_return_std),
        "close_return_mean_by_time_position": position_mean.tolist(),
        "close_return_variance_by_time_position": position_var.tolist(),
        "close_return_variation_across_positions": float(np.mean(np.var(close, axis=1, ddof=0))),
        "acf": acf,
        "temporal_covariance_effective_rank": {
            "sequence_values": temporal_ranks,
            "defined_count": len(defined_ranks),
            "undefined_count": len(temporal_ranks) - len(defined_ranks),
            "mean_defined_rank": float(np.mean(defined_ranks)) if defined_ranks else None,
            "variance_tolerance": float(variance_tolerance),
        },
        "mean_within_sequence_feature_covariance": np.mean(feature_covariances, axis=0).tolist(),
        "mean_temporal_covariance_matrix": np.mean([
            (item - item.mean(axis=0, keepdims=True)) @ (item - item.mean(axis=0, keepdims=True)).T
            / covariance_denominator
            for item in standardized_transitions
        ], axis=0).tolist(),
        "rolling_close_volatility_window": int(window),
        "rolling_close_volatility": _distance_summary(np.asarray(rolling)),
    }


def _representation_metrics(first: np.ndarray, second: np.ndarray | None = None) -> dict[str, Any]:
    """Summarize a representation tensor and optional independent second bank."""
    one = np.asarray(first, dtype=np.float64)
    if one.ndim != 3 or one.shape[0] < 1 or not np.isfinite(one).all():
        raise ValueError("Representation must be a finite (N,T,D) array.")
    two = None if second is None else np.asarray(second, dtype=np.float64)
    if two is not None and (two.ndim != 3 or two.shape[1:] != one.shape[1:] or not np.isfinite(two).all()):
        raise ValueError("Second representation bank must match (T,D) and be finite.")
    combined = one if two is None else np.concatenate((one, two), axis=0)
    scale = np.std(combined.reshape(-1, combined.shape[-1]), axis=0, ddof=0)
    scale = np.where(scale > METRIC_VARIANCE_TOLERANCE, scale, 1.0)

    def distances(left: np.ndarray, right: np.ndarray | None = None, *, same: bool = False) -> dict[str, Any]:
        lvec = (left / scale[None, None, :]).reshape(len(left), -1)
        if same:
            raw = pdist(lvec) / math.sqrt(lvec.shape[1])
            matrix = cdist(lvec, lvec) / math.sqrt(lvec.shape[1])
            np.fill_diagonal(matrix, np.inf)
            nearest = np.min(matrix, axis=1) if len(left) > 1 else np.empty(0)
        else:
            assert right is not None
            rvec = (right / scale[None, None, :]).reshape(len(right), -1)
            matrix = cdist(lvec, rvec) / math.sqrt(lvec.shape[1])
            raw = matrix.reshape(-1)
            nearest = np.concatenate((np.min(matrix, axis=1), np.min(matrix, axis=0)))
        return {"pairwise_rms": _distance_summary(raw), "nearest_neighbor_rms": _distance_summary(nearest)}

    flattened = one.reshape(len(one), -1)
    per_position_variance = np.var(combined, axis=0, ddof=0)
    per_dimension_variance = np.var(combined.reshape(-1, combined.shape[-1]), axis=0, ddof=0)
    result: dict[str, Any] = {
        "sequence_count_per_bank": int(len(one)), "time_steps": int(one.shape[1]),
        "dimensions": int(one.shape[2]), "position_dimension_variance": per_position_variance.tolist(),
        "mean_variance_by_time_position": np.mean(per_position_variance, axis=1).tolist(),
        "variance_by_dimension": per_dimension_variance.tolist(),
        "sequence_covariance_effective_rank": _effective_rank(flattened),
        "distance_scale_source": "pooled feature standard deviation across the fixed noise banks",
        "bank_A": distances(one, same=True),
    }
    if two is not None:
        result["bank_B"] = distances(two, same=True)
        result["cross_bank_A_to_B"] = distances(one, two)
    return result


def _to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return deepcopy(value)


def _rng_snapshot() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else None,
    }
    return state


def _rng_equal(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    if left["python"] != right["python"] or not torch.equal(left["torch_cpu"], right["torch_cpu"]):
        return False
    a, b = left["numpy"], right["numpy"]
    if a[0] != b[0] or not np.array_equal(a[1], b[1]) or a[2:] != b[2:]:
        return False
    cuda_a, cuda_b = left["cuda"], right["cuda"]
    if (cuda_a is None) != (cuda_b is None):
        return False
    if cuda_a is not None and (len(cuda_a) != len(cuda_b) or any(not torch.equal(x, y) for x, y in zip(cuda_a, cuda_b))):
        return False
    return True


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot JSON-serialize {type(value).__name__}.")


class StageDiversityObserver:
    """Capture fixed-bank stage snapshots without changing global RNG state."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        scaler,
        training_close: np.ndarray,
        training_raw: np.ndarray,
        validation_raw: np.ndarray,
        training_windows: np.ndarray,
        seed: int,
        epochs: int,
        sample_count: int = 546,
        sequence_length: int = 8,
        diagnostic_seed: int = 904301,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=False)
        for name in ("checkpoints", "samples", "metrics", "noise"):
            (self.output_dir / name).mkdir()
        self.scaler = scaler
        self.training_close = np.asarray(training_close, dtype=np.float64)
        self.training_raw = np.asarray(training_raw, dtype=np.float64)
        self.validation_raw = np.asarray(validation_raw, dtype=np.float64)
        self.training_windows = np.asarray(training_windows, dtype=np.float32)
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.sample_count = int(sample_count)
        self.sequence_length = int(sequence_length)
        self.diagnostic_seed = int(diagnostic_seed + seed)
        if self.sample_count < 2 or self.sequence_length < 2:
            raise ValueError("sample_count must be >=2 and sequence_length >=2.")
        if self.training_windows.ndim != 3 or self.training_windows.shape[1:] != (sequence_length, 5):
            raise ValueError("training_windows must have shape (N, sequence_length, 5).")
        if len(self.training_windows) < sample_count:
            raise ValueError("Training windows do not contain enough diagnostic examples.")
        if not np.isfinite(self.training_close).all() or np.any(self.training_close <= 0):
            raise ValueError("training_close must be finite positive training-only prices.")

        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.diagnostic_seed)
        self.noise_banks = {
            "bank_A": torch.rand((sample_count, sequence_length, 5), generator=generator).numpy(),
            "bank_B": torch.rand((sample_count, sequence_length, 5), generator=generator).numpy(),
            "recovery_latent_probe": torch.rand((sample_count, sequence_length, 4), generator=generator).numpy(),
        }
        anchor_rng = np.random.default_rng(self.diagnostic_seed + 1)
        self.anchors = {
            "bank_A": anchor_rng.choice(self.training_close, size=sample_count, replace=True),
            "bank_B": anchor_rng.choice(self.training_close, size=sample_count, replace=True),
        }
        self.embedder_windows = self.training_windows[:sample_count].copy()
        self.batch_records: list[dict[str, Any]] = []
        self.batch_order_records: list[dict[str, Any]] = []
        self.snapshot_names: list[str] = []
        self._reference = self._make_reference()
        for name, value in self.noise_banks.items():
            np.save(self.output_dir / "noise" / f"{name}.npy", value)
        for name, value in self.anchors.items():
            np.save(self.output_dir / "noise" / f"anchors_{name}.npy", value)
        np.save(self.output_dir / "noise" / "embedder_training_windows.npy", self.embedder_windows)
        np.save(self.output_dir / "noise" / "training_close_values.npy", self.training_close)

    def _make_reference(self) -> dict[str, Any]:
        training_sequences = self.training_raw[:len(self.training_raw) // self.sequence_length * self.sequence_length]
        validation_sequences = self.validation_raw[:len(self.validation_raw) // self.sequence_length * self.sequence_length]
        training_sequences = training_sequences.reshape(-1, self.sequence_length, 5)
        validation_sequences = validation_sequences.reshape(-1, self.sequence_length, 5)
        training_transitions = np.concatenate([transition_features(sequence) for sequence in training_sequences])
        feature_mean = training_transitions.mean(axis=0)
        feature_scale = training_transitions.std(axis=0, ddof=0)
        feature_scale = np.where(feature_scale > METRIC_VARIANCE_TOLERANCE, feature_scale, 1.0)
        close_returns = transition_features(self.training_raw)[:, 3]
        training_close_std = float(np.std(close_returns, ddof=0))
        return {
            "feature_mean": feature_mean, "feature_scale": feature_scale,
            "training_close_return_std": training_close_std,
            "training_sequences": training_sequences,
            "validation_sequences": validation_sequences,
            "training": {
                "rows": int(len(self.training_raw)), "sequences": int(len(training_sequences)),
                "omitted_tail_rows": int(len(self.training_raw) % self.sequence_length),
            },
            "validation": {
                "rows": int(len(self.validation_raw)), "sequences": int(len(validation_sequences)),
                "omitted_tail_rows": int(len(self.validation_raw) % self.sequence_length),
            },
        }

    @staticmethod
    def gradient_norm(module: torch.nn.Module) -> float | None:
        squared_norms = [
            torch.sum(parameter.grad.detach() ** 2)
            for parameter in module.parameters()
            if parameter.grad is not None
        ]
        if not squared_norms:
            return None
        return float(torch.sqrt(torch.stack(squared_norms).sum()).item())

    def on_batch(
        self,
        stage: str,
        epoch: int,
        losses: Mapping[str, Any],
        gradient_norms: Mapping[str, Any],
        *,
        optimizer_updated: bool,
        component_gradient_diagnostics: Mapping[str, Any] | None = None,
    ) -> None:
        self.batch_records.append({
            "stage": str(stage), "epoch": int(epoch),
            "losses": {key: (None if value is None else float(value)) for key, value in losses.items()},
            "gradient_norms": {key: (None if value is None else float(value)) for key, value in gradient_norms.items()},
            "component_gradient_diagnostics": (
                deepcopy(component_gradient_diagnostics)
                if component_gradient_diagnostics is not None else None
            ),
            "optimizer_updated": bool(optimizer_updated),
        })

    def should_probe_joint_epoch(self, epoch: int) -> bool:
        """Return whether this is one of the registered checkpoint epochs."""
        return int(epoch) in {1, 2, 5, 10, self.epochs}

    def record_batch_signature(
        self,
        stage: str,
        epoch: int,
        batch_index: int,
        inputs: torch.Tensor,
        noise: torch.Tensor | None = None,
        *,
        pass_index: int = 0,
    ) -> None:
        """Hash the ordered training batch and noise without consuming RNG."""
        digest = hashlib.sha256()
        for label, value in (("inputs", inputs), ("noise", noise)):
            digest.update(label.encode("utf-8"))
            if value is None:
                digest.update(b"<none>")
                continue
            array = value.detach().to("cpu").contiguous().numpy()
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(repr(array.shape).encode("ascii"))
            digest.update(array.tobytes(order="C"))
        self.batch_order_records.append({
            "stage": str(stage), "epoch": int(epoch),
            "pass_index": int(pass_index), "batch_index": int(batch_index),
            "sha256": digest.hexdigest(),
        })

    def component_gradient_diagnostics(
        self,
        components: Mapping[str, torch.Tensor],
        total: torch.Tensor,
        parameters: list[torch.nn.Parameter],
        *,
        active_names: set[str],
    ) -> dict[str, Any]:
        """Measure term gradient norms/cosines without accumulating grads."""
        before_rng = _rng_snapshot()
        before_grads = [
            None if parameter.grad is None else parameter.grad.detach().clone()
            for parameter in parameters
        ]

        def gradients(value: torch.Tensor):
            if not isinstance(value, torch.Tensor) or value.ndim != 0 or not value.requires_grad:
                raise ValueError("Gradient probe components must be scalar tensors connected to autograd.")
            return torch.autograd.grad(
                value, parameters, retain_graph=True, allow_unused=True,
                create_graph=False,
            )

        def gradient_norm(values) -> float:
            squares = [gradient.detach().pow(2).sum() for gradient in values if gradient is not None]
            return float(torch.sqrt(torch.stack(squares).sum()).item()) if squares else 0.0

        total_gradients = gradients(total)
        total_norm = gradient_norm(total_gradients)
        records: dict[str, Any] = {}
        for name, value in components.items():
            component_gradients = gradients(value)
            component_norm = gradient_norm(component_gradients)
            dot_terms = [
                (left.detach() * right.detach()).sum()
                for left, right in zip(component_gradients, total_gradients)
                if left is not None and right is not None
            ]
            dot = float(torch.stack(dot_terms).sum().item()) if dot_terms else 0.0
            cosine = (
                float(dot / (component_norm * total_norm))
                if component_norm > 0.0 and total_norm > 0.0 else None
            )
            records[name] = {
                "active_in_objective": name in active_names,
                "gradient_norm": component_norm,
                "cosine_with_total": cosine,
            }

        after_grads = [
            None if parameter.grad is None else parameter.grad.detach()
            for parameter in parameters
        ]
        for before, after in zip(before_grads, after_grads):
            if (before is None) != (after is None) or (
                before is not None and not torch.equal(before, after)
            ):
                raise RuntimeError("Gradient diagnostic modified Parameter.grad buffers.")
        if not _rng_equal(before_rng, _rng_snapshot()):
            raise RuntimeError("Gradient diagnostic changed a global RNG state.")
        return {"total_gradient_norm": total_norm, "components": records}

    def on_checkpoint(self, model, name: str, epoch: int) -> None:
        wanted = {"initial_untrained", "after_embedding_recovery", "after_supervisor"}
        wanted.update(f"joint_epoch_{item:04d}" for item in {1, 2, 5, 10, self.epochs})
        if name not in wanted:
            return
        if name in self.snapshot_names:
            raise RuntimeError(f"Duplicate diagnostic checkpoint name: {name}")
        before_rng = _rng_snapshot()
        was_training = model.training
        try:
            checkpoint = {
                "name": name, "epoch": int(epoch), "seed": self.seed,
                "model_state_dict": _to_cpu(model.state_dict()),
                "optimizer_e_state_dict": _to_cpu(model.optimizer_e.state_dict()),
                "optimizer_g_state_dict": _to_cpu(model.optimizer_g.state_dict()),
                "optimizer_d_state_dict": _to_cpu(model.optimizer_d.state_dict()),
                "history": deepcopy(model.history), "losses": deepcopy(model.losses),
                "rng_state": before_rng,
                "configuration": {
                    "module_name": model.module_name, "input_features": model.input_features,
                    "hidden_dim": model.hidden_dim, "num_layers": model.num_layers,
                    "epochs_per_stage": model.epochs, "batch_size": model.batch_size,
                    "learning_rate": model.learning_rate, "device": model.device,
                    "recovery_output_activation": model.recovery_output_activation,
                    "logical_loss_weight": model.logical_loss_weight,
                    "joint_objective_arm": model.joint_objective_arm,
                },
            }
            torch.save(checkpoint, self.output_dir / "checkpoints" / f"{name}.pt")
            metric_report = self._snapshot_metrics(model, name)
            with (self.output_dir / "metrics" / f"{name}.json").open("w", encoding="utf-8") as handle:
                json.dump(metric_report, handle, indent=2, default=_json_default, allow_nan=False)
            self.snapshot_names.append(name)
        finally:
            model.train(was_training)
        after_rng = _rng_snapshot()
        if not _rng_equal(before_rng, after_rng):
            raise RuntimeError(f"Diagnostic checkpoint {name} changed a global RNG state.")

    def _forward(self, model, input_tensor: torch.Tensor, module) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, _state = module.rnn(input_tensor)
        projected = module.model(hidden)
        return hidden, projected

    def _snapshot_metrics(self, model, checkpoint_name: str) -> dict[str, Any]:
        was_training = model.training
        model.eval()
        reps: dict[str, dict[str, np.ndarray]] = {}
        scaled_outputs: dict[str, np.ndarray] = {}
        raw_outputs: dict[str, np.ndarray] = {}
        latent_probe_rep: dict[str, np.ndarray] = {}
        reconstruction_rep: dict[str, np.ndarray] = {}
        try:
            with torch.inference_mode():
                for bank in ("bank_A", "bank_B"):
                    z = torch.from_numpy(self.noise_banks[bank]).to(model.device)
                    g_hidden, e_hat = self._forward(model, z, model.generator)
                    s_hidden, h_hat = self._forward(model, e_hat, model.supervisor)
                    r_hidden, x_hat = self._forward(model, h_hat, model.recovery)
                    reps.setdefault("generator_recurrent", {})[bank] = g_hidden.cpu().numpy()
                    reps.setdefault("generator_projected", {})[bank] = e_hat.cpu().numpy()
                    reps.setdefault("supervisor_recurrent", {})[bank] = s_hidden.cpu().numpy()
                    reps.setdefault("supervisor_projected", {})[bank] = h_hat.cpu().numpy()
                    reps.setdefault("recovery_recurrent", {})[bank] = r_hidden.cpu().numpy()
                    reps.setdefault("recovery_projected", {})[bank] = x_hat.cpu().numpy()
                    scaled = x_hat.cpu().numpy().astype(np.float32, copy=True)
                    raw = inverse_generated_sequences(
                        scaled, self.scaler, self.anchors[bank]
                    )
                    scaled_outputs[bank] = scaled
                    raw_outputs[bank] = raw

                training_tensor = torch.from_numpy(self.embedder_windows).to(model.device)
                _embedder_hidden, embedded = self._forward(model, training_tensor, model.embedder)
                reps["embedder_training_windows"] = {"training": embedded.cpu().numpy()}

                latent = torch.from_numpy(self.noise_banks["recovery_latent_probe"]).to(model.device)
                latent_hidden, latent_recovered = self._forward(model, latent, model.recovery)
                latent_probe_rep["recovery_recurrent"] = latent_hidden.cpu().numpy()
                latent_probe_rep["recovery_projected"] = latent_recovered.cpu().numpy()
                _reconstruction_hidden, reconstruction = self._forward(model, embedded, model.recovery)
                reconstruction_rep["recovery_projected"] = reconstruction.cpu().numpy()
        finally:
            model.train(was_training)

        feature_mean = self._reference["feature_mean"]
        feature_scale = self._reference["feature_scale"]
        training_sequences = self._reference["training_sequences"]
        validation_sequences = self._reference["validation_sequences"]
        metric: dict[str, Any] = {
            "checkpoint": checkpoint_name,
            "reference_sequences": {
                "training": cross_sequence_diversity(training_sequences, feature_mean, feature_scale),
                "validation": cross_sequence_diversity(validation_sequences, feature_mean, feature_scale),
                "training_within": within_sequence_diversity(
                    training_sequences, self._reference["training_close_return_std"],
                    training_feature_mean=feature_mean, training_feature_scale=feature_scale,
                ),
                "validation_within": within_sequence_diversity(
                    validation_sequences, self._reference["training_close_return_std"],
                    training_feature_mean=feature_mean, training_feature_scale=feature_scale,
                ),
                "counts": {key: value for key, value in self._reference.items() if key in {"training", "validation"}},
            },
            "generated": {}, "internal_representations": {},
            "recovery_latent_probe": {}, "reconstruction_probe": {},
            "metric_definitions": {
                "cross_sequence": "Within-sequence OHLCV transitions standardized by training-only transition mean/std, flattened, Euclidean RMS distance over 35 coordinates.",
                "acf": "Pooled within-sequence close-return lag pairs; no sequence-boundary transitions.",
                "temporal_covariance": "Each 7x5 transition sequence is standardized with training-only feature mean/std, centered over time, then Z Z^T / 5.",
                "effective_rank": "Entropy rank of covariance eigenvalues; UNDEFINED when total variance <= 1e-12.",
            },
        }
        for bank in ("bank_A", "bank_B"):
            raw = raw_outputs[bank]
            flat = raw.reshape(-1, 5)
            validation = evaluate_ohlcv({
                "open": flat[:, 0], "high": flat[:, 1], "low": flat[:, 2],
                "close": flat[:, 3], "volume": flat[:, 4],
            })
            metric["generated"][bank] = {
                "sample_shape": list(raw.shape),
                "cross_sequence": cross_sequence_diversity(raw, feature_mean, feature_scale),
                "within_sequence": within_sequence_diversity(
                    raw, self._reference["training_close_return_std"],
                    training_feature_mean=feature_mean,
                    training_feature_scale=feature_scale,
                ),
                "raw_feasibility": {
                    "row_count": validation.row_count,
                    "invalid_row_count": validation.invalid_row_count,
                    "total_rule_violations": int(sum(rule.violation_count for rule in validation.rules.values())),
                    "per_rule_violation_counts": {name: int(rule.violation_count) for name, rule in validation.rules.items()},
                },
                "validation_fidelity": self._validation_fidelity_metrics(raw),
            }
            np.save(self.output_dir / "samples" / f"{checkpoint_name}_{bank}_scaled.npy", scaled_outputs[bank])
            np.save(self.output_dir / "samples" / f"{checkpoint_name}_{bank}_raw_ohlcv.npy", raw)

        for label, banks in reps.items():
            if "bank_A" in banks:
                metric["internal_representations"][label] = _representation_metrics(
                    banks["bank_A"], banks.get("bank_B")
                )
            else:
                metric["internal_representations"][label] = _representation_metrics(banks["training"])
        for label, values in latent_probe_rep.items():
            metric["recovery_latent_probe"][label] = _representation_metrics(values)
        for label, values in reconstruction_rep.items():
            metric["reconstruction_probe"][label] = _representation_metrics(values)
        return metric

    def _validation_fidelity_metrics(self, generated: np.ndarray) -> dict[str, Any]:
        """Compare generated output with training/validation only (never test)."""
        synthetic = np.asarray(generated, dtype=np.float64)
        if synthetic.ndim != 3 or synthetic.shape[2] != 5:
            raise ValueError("Generated fidelity samples must have shape (N, T, 5).")

        level_groups = {
            "training": self.training_raw,
            "validation": self.validation_raw,
            "synthetic": synthetic.reshape(-1, 5),
        }
        level_stats = {
            name: feature_summary(values, OHLCV_FEATURES)
            for name, values in level_groups.items()
        }
        level_distances = {
            candidate: {
                reference: {
                    feature: compare_distributions(
                        level_groups[reference][:, index], level_groups[candidate][:, index]
                    )
                    for index, feature in enumerate(OHLCV_FEATURES)
                }
                for reference in ("training", "validation")
            }
            for candidate in ("training", "validation", "synthetic")
        }
        level_correlations = {
            name: correlation_matrix(values) for name, values in level_groups.items()
        }

        return_groups = {
            "training": (transition_features(self.training_raw),),
            "validation": (transition_features(self.validation_raw),),
            "synthetic": sequence_transition_groups(synthetic, "Diagnostic generated sequences"),
        }
        return_matrices = {
            name: np.concatenate(groups, axis=0) for name, groups in return_groups.items()
        }
        return_stats = {
            name: feature_summary(values, RETURN_FEATURES)
            for name, values in return_matrices.items()
        }

        def distribution_suite(matrices, names):
            return {
                candidate: {
                    reference: {
                        feature: compare_distributions(
                            matrices[reference][:, index], matrices[candidate][:, index]
                        )
                        for index, feature in enumerate(names)
                    }
                    for reference in ("training", "validation")
                }
                for candidate in ("training", "validation", "synthetic")
            }

        return_correlations = {
            name: correlation_matrix(values) for name, values in return_matrices.items()
        }
        def matrix_json(matrix):
            return [
                [float(value) if np.isfinite(value) else None for value in row]
                for row in matrix
            ]

        volatility_groups = {
            name: rolling_volatility_groups(groups, window=5)
            for name, groups in return_groups.items()
        }
        volatility_matrices = {
            name: np.concatenate(groups, axis=0)
            for name, groups in volatility_groups.items()
        }
        tstr = ridge_predictive_utility(
            return_groups["synthetic"], return_groups["validation"], context_steps=3
        )
        trtr = ridge_predictive_utility(
            return_groups["training"], return_groups["validation"], context_steps=3
        )
        return {
            "sample_sizes": {
                "level_rows": {name: int(len(values)) for name, values in level_groups.items()},
                "transition_vectors": {name: int(len(values)) for name, values in return_matrices.items()},
                "rolling_volatility_rows": {name: int(len(values)) for name, values in volatility_matrices.items()},
            },
            "feature_order": {"levels": list(OHLCV_FEATURES), "returns": list(RETURN_FEATURES)},
            "level_statistics": level_stats,
            "level_distribution_distances": level_distances,
            "return_statistics": return_stats,
            "return_distribution_distances": distribution_suite(return_matrices, RETURN_FEATURES),
            "rolling_volatility": {
                "window_transitions": 5,
                "statistics": {
                    name: feature_summary(values, RETURN_FEATURES)
                    for name, values in volatility_matrices.items()
                },
                "distribution_distances": distribution_suite(volatility_matrices, RETURN_FEATURES),
            },
            "autocorrelation": {
                "returns_lags_1_to_5": {
                    name: autocorrelation_by_feature(groups, RETURN_FEATURES, max_lag=5)
                    for name, groups in return_groups.items()
                },
            },
            "cross_feature_correlation": {
                "level_matrices": {name: matrix_json(matrix) for name, matrix in level_correlations.items()},
                "level_difference_from_validation": {
                    name: correlation_difference(level_correlations["validation"], matrix)
                    for name, matrix in level_correlations.items()
                },
                "return_matrices": {name: matrix_json(matrix) for name, matrix in return_correlations.items()},
                "return_difference_from_validation": {
                    name: correlation_difference(return_correlations["validation"], matrix)
                    for name, matrix in return_correlations.items()
                },
            },
            "predictive_utility_validation_only": {
                "task": "Ridge predicts the next five return features from three preceding return vectors.",
                "trtr_real_training_to_validation": trtr,
                "tstr_synthetic_to_validation": tstr,
                "limitation": "Validation utility diagnostic only; it is not final held-out utility and is not used to tune the ablation arms.",
            },
        }

    def write_training_diagnostics(self, model) -> None:
        """Write batch/epoch loss and gradient records after fit completes."""
        by_stage_epoch: dict[str, dict[int, list[dict[str, Any]]]] = {}
        for item in self.batch_records:
            by_stage_epoch.setdefault(item["stage"], {}).setdefault(item["epoch"], []).append(item)
        epoch_summary = {}
        for stage, epochs in by_stage_epoch.items():
            epoch_summary[stage] = {}
            for epoch, records in epochs.items():
                keys = sorted({key for record in records for key in record["losses"]})
                grad_keys = sorted({key for record in records for key in record["gradient_norms"]})
                component_records = [
                    record["component_gradient_diagnostics"]
                    for record in records
                    if record.get("component_gradient_diagnostics") is not None
                ]
                component_names = sorted({
                    name
                    for record in component_records
                    for name in record.get("components", {})
                })
                component_summary = {}
                for name in component_names:
                    values = [record["components"].get(name, {}) for record in component_records]
                    norms = [value.get("gradient_norm") for value in values]
                    cosines = [value.get("cosine_with_total") for value in values]
                    component_summary[name] = {
                        "probe_count": len(values),
                        "active_in_objective": all(value.get("active_in_objective", False) for value in values),
                        "gradient_norm_mean": _finite_mean(norms),
                        "cosine_with_total_mean": _finite_mean(cosines),
                    }
                epoch_summary[stage][str(epoch)] = {
                    "batch_count": len(records),
                    "optimizer_update_count": int(sum(record["optimizer_updated"] for record in records)),
                    "loss_mean": {
                        key: _finite_mean([record["losses"].get(key) for record in records])
                        for key in keys
                    },
                    "gradient_norm_mean": {
                        key: _finite_mean([record["gradient_norms"].get(key) for record in records])
                        for key in grad_keys
                    },
                    "component_gradient_summary": component_summary,
                }
        output = {
            "stage_history": deepcopy(model.history),
            "joint_legacy_losses": deepcopy(model.losses),
            "joint_objective_arm": model.joint_objective_arm,
            "batch_diagnostics": self.batch_records,
            "epoch_diagnostics": epoch_summary,
            "gradient_norm_definition": "sqrt(sum of squared parameter gradients for the named module, measured before its optimizer update; null means no parameter gradient.",
            "component_gradient_definition": "autograd.grad per weighted scalar objective component on the optimizer's parameter group; cosine is against the active total loss gradient; probes do not accumulate Parameter.grad.",
            "discriminator_update_rule": "Existing update condition d_loss > 0.15; records include skipped steps.",
            "batch_order_record_count": len(self.batch_order_records),
        }
        with (self.output_dir / "training_diagnostics.json").open("w", encoding="utf-8") as handle:
            json.dump(output, handle, indent=2, allow_nan=False)
        with (self.output_dir / "batch_order_hashes.json").open("w", encoding="utf-8") as handle:
            json.dump(self.batch_order_records, handle, indent=2, allow_nan=False)


def _finite_mean(values: list[Any]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else None
