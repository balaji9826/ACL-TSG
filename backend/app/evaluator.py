"""Stage C automated research evaluation and comparison engine for ACL-TSG.

Reuses the verified metrics in ``acl_tsg.fidelity``,
``acl_tsg.training_diagnostics``, ``acl_tsg.sequence_acf``, and
``acl_tsg.rules`` without fabricating metrics or altering TimeGAN defaults.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import platform
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import torch

# Ensure ``timegan/`` is importable when ``backend/app/evaluator.py`` is imported standalone.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_TIMEGAN_ROOT = _REPO_ROOT / "timegan"
if str(_TIMEGAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_TIMEGAN_ROOT))

from acl_tsg.fidelity import (
    OHLCV_FEATURES,
    RETURN_FEATURES,
    autocorrelation_by_feature,
    compare_distributions,
    concatenate_groups,
    correlation_difference,
    correlation_matrix,
    feature_summary,
    ridge_predictive_utility,
    rolling_volatility_groups,
    sequence_transition_groups,
    transition_features,
    zero_return_predictive_utility,
)
from acl_tsg.rules import (
    OHLCV_FIELDS,
    Rule,
    RuleKind,
    evaluate_ohlcv,
    evaluate_rule,
    violation_summary,
)
from acl_tsg.sequence_acf import (
    close_returns_from_ohlcv_sequences,
    sequence_lag1_acf_numpy,
)
from acl_tsg.training_diagnostics import (
    DEFAULT_NEAR_DUPLICATE_THRESHOLDS,
    cross_sequence_diversity,
)


SUPPORTED_SCALAR_OPERATORS = frozenset({"gt", "ge", "lt", "le", "between"})

CANDIDATE_FILES: tuple[tuple[str, str, str], ...] = (
    ("baseline_raw", "Baseline TimeGAN (Raw)", "baseline_generated.csv"),
    ("baseline_repaired", "Baseline TimeGAN (Repaired)", "repaired_generated.csv"),
    ("acl_raw", "ACL-TSG Candidate (Raw)", "acl_generated.csv"),
    ("acl_repaired", "ACL-TSG Candidate (Repaired)", "acl_repaired.csv"),
)


@dataclass(frozen=True)
class EvaluationConfig:
    """Bounded, deterministic Stage C evaluation configuration."""

    sequence_length: int = 8
    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    max_acf_lag: int = 5
    volatility_window: int = 5
    predictive_context_steps: int = 3
    ridge_alpha: float = 1.0
    histogram_bins: int = 16
    max_projection_sequences: int = 150
    max_example_sequences: int = 6
    seed: int = 42
    price_floor: float = 1e-12
    cvar_alpha: float = 0.95


def software_versions_snapshot() -> dict[str, str]:
    """Return pinned runtime package versions for reproducibility metadata."""
    return {
        "python": platform.python_version(),
        "numpy": str(np.__version__),
        "pandas": str(pd.__version__),
        "scipy": str(scipy.__version__),
        "scikit_learn": str(sklearn.__version__),
        "torch": str(torch.__version__),
    }


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sanitize_json(value: Any) -> Any:
    """Convert NumPy / non-finite values cleanly so JSON ``allow_nan=False`` succeeds."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, np.ndarray):
        return sanitize_json(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(item) for item in value]
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return sanitize_json(vars(value))
    return str(value)


def _mean_finite(values: Iterable[Any]) -> float | None:
    clean: list[float] = []
    for item in values:
        if item is None or isinstance(item, bool):
            continue
        try:
            num = float(item)
        except (TypeError, ValueError):
            continue
        if math.isfinite(num):
            clean.append(num)
    if not clean:
        return None
    return float(sum(clean) / len(clean))


def load_ohlcv_rows(csv_path: Path) -> np.ndarray:
    """Load canonical finite OHLCV float64 rows ``(rows, 5)`` from a source CSV."""
    frame = pd.read_csv(csv_path)
    col_map = {str(col).strip().casefold(): str(col) for col in frame.columns}
    ordered: list[str] = []
    for field in OHLCV_FIELDS:
        if field not in col_map:
            raise ValueError(f"Source CSV '{csv_path.name}' is missing required column '{field}'.")
        ordered.append(col_map[field])
    matrix = frame[ordered].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != 5 or len(matrix) == 0:
        raise ValueError(f"Source CSV '{csv_path.name}' has invalid OHLCV shape {matrix.shape}.")
    if not np.isfinite(matrix).all():
        raise ValueError(f"Source CSV '{csv_path.name}' contains non-finite OHLCV values.")
    return matrix


def _window_rows(rows: np.ndarray, sequence_length: int) -> np.ndarray:
    if len(rows) < sequence_length or sequence_length < 1:
        return np.empty((0, max(1, sequence_length), 5), dtype=np.float64)
    return np.stack([rows[idx : idx + sequence_length] for idx in range(len(rows) - sequence_length + 1)], axis=0)


def load_generated_sequences_csv(csv_path: Path, *, expected_seq_len: int | None = None) -> np.ndarray:
    """Reconstruct ``(N, T, 5)`` sequences from a pipeline-written CSV file."""
    frame = pd.read_csv(csv_path)
    col_map = {str(col).strip().casefold(): str(col) for col in frame.columns}
    missing = [field for field in OHLCV_FIELDS if field not in col_map]
    if missing:
        raise ValueError(f"Generated CSV '{csv_path.name}' missing columns: {', '.join(missing)}.")

    ohlcv_cols = [col_map[field] for field in OHLCV_FIELDS]
    if "sequence_id" in col_map:
        seq_col = col_map["sequence_id"]
        if "time_step" in col_map:
            frame = frame.sort_values([seq_col, col_map["time_step"]], kind="mergesort")
        groups: list[np.ndarray] = []
        lengths: set[int] = set()
        for _, grp in frame.groupby(seq_col, sort=False):
            arr = grp[ohlcv_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            lengths.add(len(arr))
            groups.append(arr)
        if not groups:
            raise ValueError(f"Generated CSV '{csv_path.name}' has 0 sequences.")
        if len(lengths) != 1:
            raise ValueError(f"Generated CSV '{csv_path.name}' has inconsistent sequence lengths: {sorted(lengths)}.")
        return np.stack(groups, axis=0)

    values = frame[ohlcv_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if expected_seq_len and expected_seq_len > 0 and len(values) % expected_seq_len == 0:
        return values.reshape(-1, expected_seq_len, 5)
    raise ValueError(f"Generated CSV '{csv_path.name}' lacks 'sequence_id' column and cannot be reshaped.")


def _filter_valid_return_sequences(sequences: np.ndarray) -> tuple[np.ndarray, int]:
    """Filter sequences that yield finite return transitions (positive OHLC prices, volume >= 0)."""
    valid_mask = (
        np.isfinite(sequences).all(axis=(1, 2))
        & np.all(sequences[:, :, :4] > 0.0, axis=(1, 2))
        & np.all(sequences[:, :, 4] >= 0.0, axis=1)
    )
    valid = sequences[valid_mask]
    excluded = int(len(sequences) - len(valid))
    return valid, excluded


def _fit_return_scaler_from_rows(train_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean & scale strictly on chronological training partition transitions."""
    transitions = transition_features(train_rows)
    mean = np.mean(transitions, axis=0)
    scale = np.std(transitions, axis=0, ddof=0)
    safe_scale = np.where(scale <= 1e-12, 1.0, scale)
    return mean.astype(np.float64), safe_scale.astype(np.float64)


def _compute_histograms(
    datasets: Mapping[str, np.ndarray],
    feature_names: Sequence[str],
    selected_indices: Sequence[int],
    bins: int,
) -> dict[str, Any]:
    """Build aligned shared-bin probability-density histograms across collections."""
    result: dict[str, Any] = {}
    if not datasets:
        return result

    for feat_idx in selected_indices:
        feat_name = feature_names[feat_idx]
        pooled_chunks: list[np.ndarray] = []
        for arr in datasets.values():
            col = arr[:, feat_idx]
            finite_col = col[np.isfinite(col)]
            if len(finite_col) > 0:
                pooled_chunks.append(finite_col)
        if not pooled_chunks:
            result[feat_name] = {"status": "unavailable", "reason": "No finite values across evaluated datasets."}
            continue

        pooled = np.concatenate(pooled_chunks)
        q_low, q_high = np.quantile(pooled, [0.005, 0.995])
        if not math.isfinite(q_low) or not math.isfinite(q_high):
            q_low, q_high = float(np.min(pooled)), float(np.max(pooled))
        if q_high <= q_low:
            lo = float(np.min(pooled)) - 1e-6
            hi = float(np.max(pooled)) + 1e-6
        else:
            pad = 0.02 * (q_high - q_low)
            lo = float(q_low - pad)
            hi = float(q_high + pad)

        edges = np.linspace(lo, hi, bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        series: dict[str, list[float]] = {}
        for name, arr in datasets.items():
            col = arr[:, feat_idx]
            finite_col = col[np.isfinite(col)]
            if len(finite_col) == 0:
                series[name] = [0.0] * bins
                continue
            clipped = np.clip(finite_col, lo, hi)
            counts, _ = np.histogram(clipped, bins=edges)
            probs = counts.astype(np.float64) / max(1, len(clipped))
            series[name] = [float(x) for x in probs]

        result[feat_name] = {
            "status": "ok",
            "bin_edges": [float(x) for x in edges],
            "bin_centers": [float(x) for x in centers],
            "range_min": lo,
            "range_max": hi,
            "series": series,
        }
    return result


def _compare_feature_matrix(
    reference: np.ndarray,
    candidate: np.ndarray,
    feature_names: Sequence[str],
) -> dict[str, Any]:
    """Compare each column of two 2D arrays via ``acl_tsg.fidelity.compare_distributions``."""
    features: dict[str, Any] = {}
    w1_vals: list[float] = []
    ks_vals: list[float] = []
    for idx, feat in enumerate(feature_names):
        res = compare_distributions(reference[:, idx], candidate[:, idx])
        w1 = float(res["wasserstein_1"])
        ks_d = float(res["ks_d"])
        w1_vals.append(w1)
        ks_vals.append(ks_d)
        features[str(feat)] = {
            "wasserstein_1": w1,
            "ks_statistic": ks_d,
            "ks_d": ks_d,
        }
    return {
        "features": features,
        "summary": {
            "mean_wasserstein_1": float(np.mean(w1_vals)) if w1_vals else None,
            "mean_ks_statistic": float(np.mean(ks_vals)) if ks_vals else None,
        },
    }


def _correlation_block(
    datasets: Mapping[str, np.ndarray],
    feature_names: Sequence[str],
    reference_name: str = "real_test",
) -> dict[str, Any]:
    """Compute NaN-safe correlation matrices and off-diagonal differences vs reference."""
    matrices: dict[str, Any] = {}
    for name, values in datasets.items():
        if len(values) < 2:
            matrices[name] = {"status": "unavailable", "reason": "Fewer than 2 observations for correlation."}
            continue
        mat = correlation_matrix(values)
        if not np.isfinite(mat).all():
            matrices[name] = {
                "status": "partial_or_constant",
                "matrix": sanitize_json(mat),
                "reason": "One or more features have near-zero variance (undefined correlation entries set to null).",
            }
        else:
            matrices[name] = {"status": "ok", "matrix": sanitize_json(mat)}

    differences: dict[str, Any] = {}
    ref_values = datasets.get(reference_name)
    if ref_values is None or len(ref_values) < 2:
        return {
            "feature_names": list(feature_names),
            "matrices": matrices,
            "differences_vs_real_test": differences,
        }

    ref_mat = correlation_matrix(ref_values)
    for name, values in datasets.items():
        if name == reference_name:
            continue
        if len(values) < 2:
            differences[name] = {"status": "unavailable", "reason": "Fewer than 2 observations."}
            continue
        cand_mat = correlation_matrix(values)
        mask = ~np.eye(cand_mat.shape[0], dtype=bool)
        pair_valid = mask & np.isfinite(ref_mat) & np.isfinite(cand_mat)
        if not np.any(pair_valid):
            differences[name] = {
                "status": "unavailable",
                "reason": "Constant feature variance prevents computing off-diagonal correlation differences.",
            }
            continue
        diff_arr = cand_mat - ref_mat
        abs_valid = np.abs(diff_arr[pair_valid])
        if np.isfinite(ref_mat).all() and np.isfinite(cand_mat).all():
            exact = correlation_difference(ref_mat, cand_mat)
            mae = exact["mean_absolute_off_diagonal_difference"]
            mx = exact["maximum_absolute_off_diagonal_difference"]
        else:
            mae = float(np.mean(abs_valid))
            mx = float(np.max(abs_valid))
        differences[name] = {
            "status": "ok",
            "mean_abs_off_diagonal_difference": mae,
            "max_abs_off_diagonal_difference": mx,
            "diff_matrix": sanitize_json(diff_arr),
        }

    return {
        "feature_names": list(feature_names),
        "matrices": matrices,
        "differences_vs_real_test": differences,
    }


def _evaluate_candidate_constraints(
    csv_path: Path,
    sequences: np.ndarray,
    *,
    rules: Sequence[Rule],
    price_floor: float,
    cvar_alpha: float,
) -> dict[str, Any]:
    """Evaluate built-in OHLCV invariants and user rules on a generated CSV."""
    flat = sequences.reshape(-1, 5)
    finite_mask = np.isfinite(flat).all(axis=1)
    if not finite_mask.all():
        return {
            "status": "has_non_finite_rows",
            "row_count": int(len(flat)),
            "non_finite_rows": int(np.sum(~finite_mask)),
            "builtin_ohlcv": {
                "status": "FAIL",
                "total_violations": int(np.sum(~finite_mask)),
                "invalid_row_count": int(np.sum(~finite_mask)),
                "per_rule": {},
            },
            "user_hard_rules": _evaluate_user_rule_subset(csv_path, [r for r in rules if r.kind is RuleKind.HARD]),
            "user_soft_rules": _evaluate_user_rule_subset(csv_path, [r for r in rules if r.kind is RuleKind.SOFT]),
        }

    columns = {field: flat[:, idx] for idx, field in enumerate(OHLCV_FIELDS)}
    builtin_report = evaluate_ohlcv(columns, price_floor=price_floor, cvar_alpha=cvar_alpha)
    builtin_per_rule = {
        rule_id: {
            "violation_count": int(summary.violation_count),
            "invalid_count": int(summary.invalid_count),
            "violation_rate": float(summary.violation_rate),
            "mean": float(summary.mean),
            "maximum": sanitize_json(summary.maximum),
            "cvar": sanitize_json(summary.cvar),
        }
        for rule_id, summary in builtin_report.rules.items()
    }
    return {
        "status": "ok",
        "row_count": int(builtin_report.row_count),
        "non_finite_rows": 0,
        "builtin_ohlcv": {
            "status": builtin_report.status.value,
            "total_violations": int(sum(s.violation_count for s in builtin_report.rules.values())),
            "invalid_row_count": int(builtin_report.invalid_row_count),
            "per_rule": builtin_per_rule,
        },
        "user_hard_rules": _evaluate_user_rule_subset(csv_path, [r for r in rules if r.kind is RuleKind.HARD]),
        "user_soft_rules": _evaluate_user_rule_subset(csv_path, [r for r in rules if r.kind is RuleKind.SOFT]),
    }


def _evaluate_user_rule_subset(csv_path: Path, rules: Sequence[Rule]) -> dict[str, Any]:
    if not rules:
        return {"rule_count": 0, "total_violations": 0, "failing_rule_count": 0, "per_rule": {}}

    frame = pd.read_csv(csv_path)
    col_lookup = {str(col).strip().casefold(): str(col) for col in frame.columns}
    per_rule: dict[str, Any] = {}
    total_violations = 0
    failing = 0

    for rule in rules:
        feat_key = rule.feature.strip().casefold()
        col_name = col_lookup.get(feat_key)
        if col_name is None or rule.operator not in SUPPORTED_SCALAR_OPERATORS:
            failing += 1
            per_rule[rule.id] = {
                "id": rule.id,
                "name": rule.name,
                "feature": rule.feature,
                "operator": rule.operator,
                "kind": rule.kind.value,
                "status": "unsupported",
                "passed": False,
                "violation_count": 0,
                "violation_rate": 0.0,
            }
            continue
        vals = pd.to_numeric(frame[col_name], errors="coerce").to_numpy(dtype=np.float64)
        violations = evaluate_rule(rule, vals, scale=1.0)
        summary = violation_summary(violations, tolerance=rule.tolerance, alpha=0.95)
        v_count = int(summary.violation_count)
        inv_count = int(summary.invalid_count)
        passed = v_count == 0 and inv_count == 0
        total_violations += v_count
        if not passed:
            failing += 1
        per_rule[rule.id] = {
            "id": rule.id,
            "name": rule.name,
            "feature": rule.feature,
            "operator": rule.operator,
            "threshold": list(rule.threshold) if isinstance(rule.threshold, tuple) else rule.threshold,
            "tolerance": float(rule.tolerance),
            "kind": rule.kind.value,
            "status": "pass" if passed else "fail",
            "passed": passed,
            "violation_count": v_count,
            "invalid_count": inv_count,
            "violation_rate": float(summary.violation_rate),
            "maximum": sanitize_json(summary.maximum),
        }

    return {
        "rule_count": len(rules),
        "total_violations": total_violations,
        "failing_rule_count": failing,
        "per_rule": per_rule,
    }


def _extract_finite_float(value: Any) -> float | None:
    """Parse finite numeric scalars while preserving missing/invalid states as None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _extract_acf1_value(acf_block: Any) -> float | None:
    """Read pooled lag-1 ACF scalar from ``ACF1Diagnostics`` dict (field ``value``)."""
    if not isinstance(acf_block, Mapping):
        return None
    return _extract_finite_float(acf_block.get("value"))


def _extract_near_duplicate_rate(div_block: Any, threshold_key: str = "0.01") -> float | None:
    """Read ``near_neighbor_sequence_rate`` from ``cross_sequence_diversity`` output."""
    if not isinstance(div_block, Mapping):
        return None
    thresholds = div_block.get("near_duplicate_thresholds")
    if not isinstance(thresholds, Mapping):
        return None
    entry = thresholds.get(threshold_key)
    if not isinstance(entry, Mapping):
        return None
    return _extract_finite_float(entry.get("near_neighbor_sequence_rate"))


def _assess_mode_collapse(
    candidate_name: str,
    candidate_div: dict[str, Any],
    real_div: dict[str, Any] | None,
) -> dict[str, Any]:
    """Diagnose mode collapse / low diversity candidly from diversity metrics."""
    n_seq = int(candidate_div.get("sequence_count") or 0)
    unique_seq_num = _extract_finite_float(candidate_div.get("exact_unique_sequences"))
    unique_ratio = float(unique_seq_num / n_seq) if (n_seq > 0 and unique_seq_num is not None) else None
    if n_seq < 2:
        return {
            "candidate": candidate_name,
            "risk": "unavailable",
            "unique_sequence_ratio": unique_ratio,
            "reasons": ["Fewer than 2 valid sequences available for pairwise diversity analysis."],
        }

    near_dup_001 = _extract_near_duplicate_rate(candidate_div, "0.01")
    eff_rank_obj = candidate_div.get("flattened_sequence_covariance_effective_rank")
    eff_rank_status = eff_rank_obj.get("status") if isinstance(eff_rank_obj, Mapping) else None
    eff_rank_val = _extract_finite_float(eff_rank_obj.get("value")) if isinstance(eff_rank_obj, Mapping) else None
    pw_dist_obj = candidate_div.get("pairwise_rms_distance")
    pw_mean = _extract_finite_float(pw_dist_obj.get("mean")) if isinstance(pw_dist_obj, Mapping) else None

    if (
        eff_rank_status is None
        and eff_rank_val is None
        and near_dup_001 is None
        and pw_mean is None
        and unique_ratio is None
    ):
        return {
            "candidate": candidate_name,
            "risk": "unavailable",
            "collapse_type": "unavailable",
            "unique_sequence_ratio": None,
            "reasons": ["Diversity diagnostic fields are missing or unavailable."],
        }

    total_var = _extract_finite_float(eff_rank_obj.get("total_variance")) if isinstance(eff_rank_obj, Mapping) else None
    eigs_raw = eff_rank_obj.get("eigenvalues") if isinstance(eff_rank_obj, Mapping) else None
    top1_share = None
    if isinstance(eigs_raw, (list, tuple)) and eigs_raw and total_var is not None and total_var > 0.0:
        max_eig = max((_extract_finite_float(x) or 0.0) for x in eigs_raw)
        top1_share = float(max_eig / total_var)

    real_pw = None
    real_eff = None
    real_total_var = None
    if isinstance(real_div, Mapping):
        r_pw_obj = real_div.get("pairwise_rms_distance")
        real_pw = _extract_finite_float(r_pw_obj.get("mean")) if isinstance(r_pw_obj, Mapping) else None
        r_eff_obj = real_div.get("flattened_sequence_covariance_effective_rank")
        real_eff = _extract_finite_float(r_eff_obj.get("value")) if isinstance(r_eff_obj, Mapping) else None
        real_total_var = _extract_finite_float(r_eff_obj.get("total_variance")) if isinstance(r_eff_obj, Mapping) else None

    reasons: list[str] = []
    risk = "low"
    collapse_type = "low_risk"

    if (
        eff_rank_status == "UNDEFINED"
        or (eff_rank_val is not None and eff_rank_val <= 1.25)
        or (unique_ratio is not None and unique_ratio < 0.25)
        or (near_dup_001 is not None and near_dup_001 > 0.50)
    ):
        risk = "high"
    elif (
        (real_pw is not None and real_pw > 1e-9 and pw_mean is not None and pw_mean < 0.35 * real_pw)
        or (real_eff is not None and eff_rank_val is not None and eff_rank_val < 0.30 * real_eff)
        or (near_dup_001 is not None and near_dup_001 > 0.10)
        or (unique_ratio is not None and unique_ratio < 0.80)
    ):
        risk = "elevated"

    if eff_rank_status == "UNDEFINED" or (unique_ratio is not None and unique_ratio < 0.25):
        collapse_type = "severe_constant_collapse"
    elif (near_dup_001 is not None and near_dup_001 > 0.50) or (
        real_pw is not None and real_pw > 1e-9 and pw_mean is not None and pw_mean < 0.35 * real_pw
    ):
        collapse_type = "amplitude_collapse"
    elif risk in {"high", "elevated"} and (
        (real_eff is not None and eff_rank_val is not None and eff_rank_val < 0.30 * real_eff)
        or (eff_rank_val is not None and eff_rank_val <= 1.25)
    ):
        collapse_type = "low_rank_structural"
    elif risk == "elevated":
        collapse_type = "moderate_diversity_deficit"

    if eff_rank_status == "UNDEFINED":
        reasons.append("Flattened sequence covariance has zero total variance (effective rank UNDEFINED).")
    elif eff_rank_val is not None and real_eff is not None:
        reasons.append(f"Effective covariance rank is {eff_rank_val:.2f} vs real test {real_eff:.2f}.")
    elif eff_rank_val is not None:
        reasons.append(f"Effective covariance rank is {eff_rank_val:.2f}.")
    elif eff_rank_status is None:
        reasons.append("Effective covariance rank is unavailable.")

    if total_var is not None and real_total_var is not None and real_total_var > 1e-9:
        reasons.append(f"Total covariance variance is {total_var:.5f} vs real test {real_total_var:.2f} (top-1 share: {(top1_share or 0.0) * 100:.1f}%).")
    if unique_ratio is not None and unique_ratio < 1.0:
        reasons.append(f"Exact unique sequences: {int(unique_seq_num)}/{n_seq} ({unique_ratio * 100:.1f}%).")
    if near_dup_001 is None:
        reasons.append("Near-duplicate sequence rate at RMS<=0.01 is unavailable.")
    elif near_dup_001 > 0.0:
        reasons.append(f"Near-duplicate sequence rate at RMS<=0.01 is {near_dup_001 * 100:.1f}%.")
    if pw_mean is not None and real_pw is not None and real_pw > 1e-9:
        reasons.append(f"Mean pairwise RMS distance is {pw_mean:.3f} vs real test {real_pw:.3f}.")
    elif pw_mean is None:
        reasons.append("Mean pairwise RMS distance is unavailable.")

    return {
        "candidate": candidate_name,
        "risk": risk,
        "collapse_type": collapse_type,
        "total_variance": total_var,
        "top1_eigenvalue_share": top1_share,
        "unique_sequence_ratio": unique_ratio,
        "reasons": reasons,
    }


def _compute_projections(
    sequence_groups_by_name: Mapping[str, np.ndarray],
    *,
    train_mean: np.ndarray,
    train_scale: np.ndarray,
    max_sequences: int,
    seed: int,
    unavailable_log: list[dict[str, str]],
) -> dict[str, Any]:
    """Compute leak-free 2D PCA & joint 2D t-SNE in standardized return-transition space."""
    rng = np.random.default_rng(seed)
    vectors_list: list[np.ndarray] = []
    labels: list[str] = []
    sampled_counts: dict[str, int] = {}

    for name, seqs in sequence_groups_by_name.items():
        if seqs.ndim != 3 or seqs.shape[0] < 1 or seqs.shape[1] < 2:
            continue
        transitions = sequence_transition_groups(seqs, name)
        valid_vecs: list[np.ndarray] = []
        for mat in transitions:
            if np.isfinite(mat).all():
                standardized = (mat - train_mean) / train_scale
                valid_vecs.append(standardized.reshape(-1))
        if not valid_vecs:
            continue
        stacked = np.stack(valid_vecs, axis=0)
        if len(stacked) > max_sequences:
            chosen = np.sort(rng.choice(len(stacked), size=max_sequences, replace=False))
            stacked = stacked[chosen]
        sampled_counts[name] = int(len(stacked))
        vectors_list.append(stacked)
        labels.extend([name] * len(stacked))

    if not vectors_list:
        msg = "No valid multi-step return sequences available for dimensionality projection."
        unavailable_log.append({"section": "projections", "metric": "pca_tsne", "target": "all", "reason": msg})
        return {
            "feature_space": "standardized_within_sequence_return_transitions",
            "pca": {"status": "unavailable", "reason": msg},
            "tsne": {"status": "unavailable", "reason": msg},
        }

    matrix = np.vstack(vectors_list)
    total_points, dim = matrix.shape
    if total_points < 3 or dim < 2:
        msg = f"Need at least 3 sequences and 2 transition dimensions (got N={total_points}, D={dim})."
        unavailable_log.append({"section": "projections", "metric": "pca_tsne", "target": "all", "reason": msg})
        return {
            "feature_space": "standardized_within_sequence_return_transitions",
            "pca": {"status": "unavailable", "reason": msg},
            "tsne": {"status": "unavailable", "reason": msg},
        }

    if float(np.var(matrix)) <= 1e-12:
        msg = "Standardized sequence transitions have near-zero variance across all samples."
        unavailable_log.append({"section": "projections", "metric": "pca_tsne", "target": "all", "reason": msg})
        return {
            "feature_space": "standardized_within_sequence_return_transitions",
            "pca": {"status": "unavailable", "reason": msg},
            "tsne": {"status": "unavailable", "reason": msg},
        }

    def _pack_points(coords: np.ndarray) -> dict[str, list[dict[str, float]]]:
        grouped: dict[str, list[dict[str, float]]] = {}
        for idx, name in enumerate(labels):
            grouped.setdefault(name, []).append(
                {"x": float(coords[idx, 0]), "y": float(coords[idx, 1])}
            )
        return grouped

    # PCA fitted cleanly; fit on combined bounded matrix or real_test if preferred—combined keeps all collections in shared 2D basis.
    pca_model = PCA(n_components=2, random_state=seed)
    pca_coords = pca_model.fit_transform(matrix)
    pca_block: dict[str, Any] = {
        "status": "ok",
        "feature_space": "standardized_within_sequence_return_transitions",
        "sampled_counts": sampled_counts,
        "explained_variance_ratio": [float(x) for x in pca_model.explained_variance_ratio_],
        "points": _pack_points(pca_coords),
    }

    if total_points < 5:
        tsne_msg = f"Joint t-SNE requires at least 5 sequences (got {total_points})."
        unavailable_log.append({"section": "projections", "metric": "tsne", "target": "all", "reason": tsne_msg})
        tsne_block: dict[str, Any] = {"status": "unavailable", "reason": tsne_msg}
    else:
        perplexity = float(min(30, max(2, (total_points - 1) // 3)))
        tsne_model = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca" if total_points >= 4 else "random",
            learning_rate="auto",
            max_iter=500,
            random_state=seed,
        )
        tsne_coords = tsne_model.fit_transform(matrix)
        tsne_block = {
            "status": "ok",
            "feature_space": "standardized_within_sequence_return_transitions",
            "perplexity": perplexity,
            "sampled_counts": sampled_counts,
            "points": _pack_points(tsne_coords),
        }

    return {
        "feature_space": "standardized_within_sequence_return_transitions",
        "pca": pca_block,
        "tsne": tsne_block,
    }


def _extract_sequence_examples(
    collections: Mapping[str, np.ndarray],
    *,
    max_examples: int,
) -> dict[str, list[dict[str, Any]]]:
    """Extract evenly spaced sample OHLCV sequences for visual trajectory inspection."""
    examples: dict[str, list[dict[str, Any]]] = {}
    for name, seqs in collections.items():
        if seqs.ndim != 3 or len(seqs) == 0:
            continue
        count = min(max_examples, len(seqs))
        indices = np.linspace(0, len(seqs) - 1, num=count, dtype=int)
        packed: list[dict[str, Any]] = []
        for seq_idx in indices:
            seq = seqs[int(seq_idx)]
            if not np.isfinite(seq).all():
                continue
            packed.append(
                {
                    "sequence_index": int(seq_idx),
                    "steps": list(range(len(seq))),
                    "open": [float(x) for x in seq[:, 0]],
                    "high": [float(x) for x in seq[:, 1]],
                    "low": [float(x) for x in seq[:, 2]],
                    "close": [float(x) for x in seq[:, 3]],
                    "volume": [float(x) for x in seq[:, 4]],
                }
            )
        if packed:
            examples[name] = packed
    return examples


def extract_candidate_summary(evaluation: Mapping[str, Any], candidate_key: str) -> dict[str, Any]:
    """Project compact comparable scalar metrics for one candidate in an evaluation report."""
    marginal_ret = evaluation.get("marginal_fidelity", {}).get("return_distribution_vs_real_test", {}).get(candidate_key, {})
    marginal_lvl = evaluation.get("marginal_fidelity", {}).get("level_distribution_vs_real_test", {}).get(candidate_key, {})
    ret_summary = marginal_ret.get("summary", {}) if isinstance(marginal_ret, Mapping) else {}
    lvl_summary = marginal_lvl.get("summary", {}) if isinstance(marginal_lvl, Mapping) else {}
    close_ret = (marginal_ret.get("features") or {}).get("close_log_return", {}) if isinstance(marginal_ret, Mapping) else {}
    close_lvl = (marginal_lvl.get("features") or {}).get("close", {}) if isinstance(marginal_lvl, Mapping) else {}

    temporal = evaluation.get("temporal_behavior", {})
    acf_seq = temporal.get("sequence_lag1_acf", {}).get(candidate_key, {})
    vol = temporal.get("rolling_volatility", {}).get("distance_vs_real_test", {}).get(candidate_key, {})

    corr = evaluation.get("cross_feature_correlation", {})
    ret_corr_diff = corr.get("returns", {}).get("differences_vs_real_test", {}).get(candidate_key, {})
    lvl_corr_diff = corr.get("levels", {}).get("differences_vs_real_test", {}).get(candidate_key, {})

    div_block = evaluation.get("diversity_and_mode_collapse", {}).get("metrics", {}).get(candidate_key, {})
    collapse = evaluation.get("diversity_and_mode_collapse", {}).get("collapse_diagnosis", {}).get(candidate_key, {})

    pred_block = evaluation.get("predictive_utility", {})
    pred_cand = pred_block.get("candidates", {}).get(candidate_key, {})
    pred_close = pred_cand.get("features", {}).get("close_log_return", {}) if isinstance(pred_cand, Mapping) else {}

    constraints = evaluation.get("constraint_compliance", {}).get(candidate_key, {})

    return {
        "candidate_key": candidate_key,
        "return_mean_w1": sanitize_json(ret_summary.get("mean_wasserstein_1")),
        "return_mean_ks": sanitize_json(ret_summary.get("mean_ks_statistic")),
        "close_return_w1": sanitize_json(close_ret.get("wasserstein_1")),
        "close_return_ks": sanitize_json(close_ret.get("ks_statistic")),
        "level_mean_w1": sanitize_json(lvl_summary.get("mean_wasserstein_1")),
        "level_mean_ks": sanitize_json(lvl_summary.get("mean_ks_statistic")),
        "close_level_w1": sanitize_json(close_lvl.get("wasserstein_1")),
        "sequence_acf1_mean": _extract_acf1_value(acf_seq),
        "volatility_w1": sanitize_json(vol.get("wasserstein_1")),
        "return_corr_mae": sanitize_json(ret_corr_diff.get("mean_abs_off_diagonal_difference")),
        "level_corr_mae": sanitize_json(lvl_corr_diff.get("mean_abs_off_diagonal_difference")),
        "effective_covariance_rank": sanitize_json(
            div_block.get("flattened_sequence_covariance_effective_rank", {}).get("value")
        ),
        "total_variance": sanitize_json(
            div_block.get("flattened_sequence_covariance_effective_rank", {}).get("total_variance")
        ),
        "pairwise_rms_distance": sanitize_json(div_block.get("pairwise_rms_distance", {}).get("mean")),
        "near_duplicate_rate_001": _extract_near_duplicate_rate(div_block, "0.01"),
        "exact_unique_sequences": sanitize_json(div_block.get("exact_unique_sequences")),
        "sequence_count": sanitize_json(div_block.get("sequence_count")),
        "mode_collapse_risk": collapse.get("risk"),
        "collapse_type": collapse.get("collapse_type"),
        "tstr_close_rmse": sanitize_json(pred_close.get("rmse")),
        "tstr_mean_rmse": sanitize_json(pred_cand.get("mean_feature_rmse")),
        "builtin_violations": sanitize_json(constraints.get("builtin_ohlcv", {}).get("total_violations")),
        "user_hard_violations": sanitize_json(constraints.get("user_hard_rules", {}).get("total_violations")),
        "user_soft_violations": sanitize_json(constraints.get("user_soft_rules", {}).get("total_violations")),
    }


def _delta_direction_table(
    base_summary: Mapping[str, Any],
    cand_summary: Mapping[str, Any],
    *,
    trtr_close_rmse: float | None = None,
    real_acf1_mean: float | None = None,
) -> dict[str, Any]:
    """Compare two candidate summaries candidly (lower error is better; higher diversity is better)."""
    # (field, label, orientation: "lower" | "higher" | "closer_to_real_acf1")
    metric_specs: list[tuple[str, str, str]] = [
        ("return_mean_w1", "Mean Return Wasserstein-1 Distance", "lower"),
        ("return_mean_ks", "Mean Return KS Statistic", "lower"),
        ("close_return_w1", "Close Return Wasserstein-1 Distance", "lower"),
        ("volatility_w1", "Rolling Volatility Wasserstein-1 Distance", "lower"),
        ("return_corr_mae", "Return Correlation Matrix MAE", "lower"),
        ("tstr_close_rmse", "TSTR Next-Step Close-Return RMSE", "lower"),
        ("effective_covariance_rank", "Effective Covariance Rank", "higher"),
        ("pairwise_rms_distance", "Mean Pairwise RMS Diversity", "higher"),
        ("near_duplicate_rate_001", "Near-Duplicate Rate (@0.01)", "lower"),
        ("builtin_violations", "Built-in OHLCV Violations", "lower"),
        ("user_hard_violations", "Custom Hard-Rule Violations", "lower"),
        ("user_soft_violations", "Soft-Rule Violations", "lower"),
        ("sequence_acf1_mean", "Within-Sequence Close Return ACF(1)", "closer_to_real_acf1"),
    ]

    rows: list[dict[str, Any]] = []
    improved = 0
    worsened = 0
    unchanged = 0
    unavailable = 0

    for field, label, orientation in metric_specs:
        b_val = base_summary.get(field)
        c_val = cand_summary.get(field)
        if b_val is None or c_val is None:
            unavailable += 1
            rows.append(
                {
                    "metric": field,
                    "label": label,
                    "baseline": None if b_val is None else float(b_val),
                    "candidate": None if c_val is None else float(c_val),
                    "delta": None,
                    "outcome": "unavailable",
                }
            )
            continue

        bf = float(b_val)
        cf = float(c_val)
        delta = cf - bf
        if orientation == "closer_to_real_acf1":
            if real_acf1_mean is None:
                unavailable += 1
                rows.append(
                    {
                        "metric": field,
                        "label": label,
                        "baseline": bf,
                        "candidate": cf,
                        "delta": float(delta),
                        "outcome": "unavailable",
                    }
                )
                continue
            b_gap = abs(bf - real_acf1_mean)
            c_gap = abs(cf - real_acf1_mean)
            if abs(c_gap - b_gap) <= 1e-12:
                outcome = "unchanged"
                unchanged += 1
            elif c_gap < b_gap:
                outcome = "improved"
                improved += 1
            else:
                outcome = "worsened"
                worsened += 1
        elif abs(delta) <= 1e-12:
            outcome = "unchanged"
            unchanged += 1
        elif (orientation == "lower" and delta < 0) or (orientation == "higher" and delta > 0):
            outcome = "improved"
            improved += 1
        else:
            outcome = "worsened"
            worsened += 1

        rows.append(
            {
                "metric": field,
                "label": label,
                "baseline": bf,
                "candidate": cf,
                "delta": float(delta),
                "outcome": outcome,
            }
        )

    return {
        "rows": rows,
        "trtr_close_rmse_reference": trtr_close_rmse,
        "real_test_acf1_reference": real_acf1_mean,
        "summary_counts": {
            "improved": improved,
            "worsened": worsened,
            "unchanged": unchanged,
            "unavailable": unavailable,
        },
    }


def evaluate_generation_outputs(
    *,
    dataset_csv: Path,
    output_dir: Path,
    dataset_id: str,
    dataset_filename: str,
    dataset_sha256: str | None = None,
    generation_config: Mapping[str, Any] | None = None,
    rules: Sequence[Rule] = (),
    eval_config: EvaluationConfig | None = None,
) -> dict[str, Any]:
    """Run complete Stage C evaluation on generated CSV artifacts and return JSON-safe dict."""
    cfg = eval_config or EvaluationConfig(
        sequence_length=int((generation_config or {}).get("sequence_length", 8)),
        train_ratio=float((generation_config or {}).get("train_ratio", 0.70)),
        validation_ratio=float((generation_config or {}).get("validation_ratio", 0.15)),
        seed=int((generation_config or {}).get("seed", 42)),
    )
    unavailable_log: list[dict[str, str]] = []
    sha256_val = dataset_sha256 or compute_file_sha256(dataset_csv)

    raw_rows = load_ohlcv_rows(dataset_csv)
    if np.any(raw_rows[:, :4] <= 0.0) or np.any(raw_rows[:, 4] < 0.0):
        raise ValueError("Source dataset contains non-positive OHLC prices or negative volume.")

    train_end = int(len(raw_rows) * cfg.train_ratio)
    val_end = int(len(raw_rows) * (cfg.train_ratio + cfg.validation_ratio))
    if train_end < 2 or val_end <= train_end or val_end >= len(raw_rows):
        raise ValueError(
            f"Dataset ({len(raw_rows)} rows) is too small for train_ratio={cfg.train_ratio}, "
            f"validation_ratio={cfg.validation_ratio}."
        )

    train_rows = raw_rows[:train_end]
    val_rows = raw_rows[train_end:val_end]
    test_rows = raw_rows[val_end:]

    train_mean, train_scale = _fit_return_scaler_from_rows(train_rows)
    real_train_seqs = _window_rows(train_rows, cfg.sequence_length)
    real_val_seqs = _window_rows(val_rows, cfg.sequence_length)
    real_test_seqs = _window_rows(test_rows, cfg.sequence_length)

    if len(real_test_seqs) == 0 or len(real_train_seqs) == 0:
        raise ValueError(
            f"Not enough rows in train ({len(train_rows)}) or test ({len(test_rows)}) "
            f"to build sequences of length {cfg.sequence_length}."
        )

    # Load generated candidate CSVs present in output_dir.
    candidate_raw_seqs: dict[str, np.ndarray] = {}
    candidate_valid_seqs: dict[str, np.ndarray] = {}
    candidate_meta: dict[str, Any] = {}
    candidate_paths: dict[str, Path] = {}

    for key, label, filename in CANDIDATE_FILES:
        csv_path = output_dir / filename
        if not csv_path.is_file():
            continue
        seqs = load_generated_sequences_csv(csv_path, expected_seq_len=cfg.sequence_length)
        valid_seqs, excluded_count = _filter_valid_return_sequences(seqs)
        candidate_raw_seqs[key] = seqs
        candidate_paths[key] = csv_path
        if len(valid_seqs) > 0:
            candidate_valid_seqs[key] = valid_seqs
        else:
            unavailable_log.append(
                {
                    "section": "candidates",
                    "metric": "return_space_metrics",
                    "target": key,
                    "reason": "All generated sequences contained non-finite or non-positive OHLC values.",
                }
            )
        zero_or_neg_vol = int(np.sum(seqs[:, :, 4] <= 0.0)) if seqs.ndim == 3 and seqs.shape[2] == 5 else 0
        candidate_meta[key] = {
            "key": key,
            "label": label,
            "csv_filename": filename,
            "total_sequences": int(len(seqs)),
            "sequence_length": int(seqs.shape[1]),
            "valid_return_sequences": int(len(valid_seqs)),
            "excluded_invalid_sequences": excluded_count,
            "inverse_volume_zero_or_negative_count": zero_or_neg_vol,
            "warning": (
                f"Excluded {excluded_count} of {len(seqs)} sequence(s) with non-positive OHLC or non-finite values."
                if excluded_count > 0
                else None
            ),
        }

    # Build OHLCV level groups and transition-return groups strictly for valid sequences.
    level_collections: dict[str, np.ndarray] = {
        "real_training": real_train_seqs,
        "real_test": real_test_seqs,
        **candidate_valid_seqs,
    }
    level_flat: dict[str, np.ndarray] = {
        name: arr.reshape(-1, 5) for name, arr in level_collections.items()
    }

    return_groups: dict[str, list[np.ndarray]] = {}
    return_flat: dict[str, np.ndarray] = {}
    has_transitions = cfg.sequence_length >= 2
    if has_transitions:
        for name, arr in level_collections.items():
            grp = sequence_transition_groups(arr, name)
            return_groups[name] = grp
            return_flat[name] = concatenate_groups(grp, f"{name}_returns")
    else:
        unavailable_log.append(
            {
                "section": "return_metrics",
                "metric": "within_sequence_transitions",
                "target": "all",
                "reason": "sequence_length < 2 prevents computing within-sequence return transitions.",
            }
        )

    # 1. Marginal Fidelity (Levels & Returns + Histograms)
    level_stats = {
        name: sanitize_json(feature_summary(vals, OHLCV_FEATURES))
        for name, vals in level_flat.items()
    }
    level_vs_test = {
        name: sanitize_json(_compare_feature_matrix(level_flat["real_test"], vals, OHLCV_FEATURES))
        for name, vals in level_flat.items()
        if name != "real_test"
    }

    return_stats: dict[str, Any] = {}
    return_vs_test: dict[str, Any] = {}
    return_vs_train: dict[str, Any] = {}
    return_histograms: dict[str, Any] = {}
    if has_transitions:
        return_stats = {
            name: sanitize_json(feature_summary(vals, RETURN_FEATURES))
            for name, vals in return_flat.items()
        }
        return_vs_test = {
            name: sanitize_json(_compare_feature_matrix(return_flat["real_test"], vals, RETURN_FEATURES))
            for name, vals in return_flat.items()
            if name != "real_test"
        }
        return_vs_train = {
            name: sanitize_json(_compare_feature_matrix(return_flat["real_training"], vals, RETURN_FEATURES))
            for name, vals in return_flat.items()
            if name != "real_training"
        }
        return_histograms = _compute_histograms(
            return_flat, RETURN_FEATURES, selected_indices=(0, 1, 2, 3, 4), bins=cfg.histogram_bins
        )
    level_histograms = _compute_histograms(
        level_flat, OHLCV_FEATURES, selected_indices=(3, 4), bins=cfg.histogram_bins
    )

    # 2. Temporal Behavior (ACF curves, sequence lag-1 ACF, rolling volatility)
    transition_steps = max(0, cfg.sequence_length - 1)
    eff_max_lag = min(cfg.max_acf_lag, max(0, transition_steps - 2))
    level_max_lag = min(cfg.max_acf_lag, max(0, cfg.sequence_length - 2))

    return_acf: dict[str, Any] = {}
    if eff_max_lag >= 1 and has_transitions:
        for name, grp in return_groups.items():
            try:
                return_acf[name] = sanitize_json(
                    autocorrelation_by_feature(grp, RETURN_FEATURES, max_lag=eff_max_lag)
                )
            except Exception as exc:
                return_acf[name] = {"status": "unavailable", "reason": str(exc)}
    else:
        unavailable_log.append(
            {
                "section": "temporal_behavior",
                "metric": "return_autocorrelation",
                "target": "all",
                "reason": f"sequence_length={cfg.sequence_length} gives {transition_steps} transition steps (need >= 3 for lag>=1 ACF).",
            }
        )

    level_acf: dict[str, Any] = {}
    if level_max_lag >= 1:
        for name, arr in level_collections.items():
            grp = [arr[i] for i in range(len(arr))]
            try:
                level_acf[name] = sanitize_json(
                    autocorrelation_by_feature(grp, OHLCV_FEATURES, max_lag=level_max_lag)
                )
            except Exception as exc:
                level_acf[name] = {"status": "unavailable", "reason": str(exc)}

    seq_acf1: dict[str, Any] = {}
    if cfg.sequence_length >= 3:
        for name, arr in level_collections.items():
            try:
                cr = close_returns_from_ohlcv_sequences(arr)
                diag = sequence_lag1_acf_numpy(cr)
                seq_acf1[name] = sanitize_json(asdict(diag))
            except Exception as exc:
                seq_acf1[name] = {"status": "unavailable", "reason": str(exc)}
    else:
        unavailable_log.append(
            {
                "section": "temporal_behavior",
                "metric": "sequence_lag1_acf",
                "target": "all",
                "reason": "sequence_length < 3 is insufficient for within-sequence lag-1 return autocorrelation.",
            }
        )

    eff_vol_window = min(cfg.volatility_window, transition_steps) if has_transitions else 0
    rolling_vol_stats: dict[str, Any] = {}
    rolling_vol_dist: dict[str, Any] = {}
    if eff_vol_window >= 2 and has_transitions:
        vol_arrays: dict[str, np.ndarray] = {}
        for name, grp in return_groups.items():
            try:
                stacked_vol = np.vstack(rolling_volatility_groups(grp, window=eff_vol_window))
                close_vol = stacked_vol[:, 3]  # close_log_return rolling SD
                vol_arrays[name] = close_vol
                rolling_vol_stats[name] = sanitize_json(
                    feature_summary(close_vol[:, None], ("close_return_rolling_vol",))["close_return_rolling_vol"]
                )
            except Exception as exc:
                rolling_vol_stats[name] = {"status": "unavailable", "reason": str(exc)}
        if "real_test" in vol_arrays:
            ref_vol = vol_arrays["real_test"]
            for name, arr in vol_arrays.items():
                if name == "real_test":
                    continue
                comp = compare_distributions(ref_vol, arr)
                rolling_vol_dist[name] = {
                    "wasserstein_1": float(comp["wasserstein_1"]),
                    "ks_statistic": float(comp["ks_d"]),
                    "ks_d": float(comp["ks_d"]),
                }
    else:
        unavailable_log.append(
            {
                "section": "temporal_behavior",
                "metric": "rolling_volatility",
                "target": "all",
                "reason": "Not enough transition steps for rolling volatility window >= 2.",
            }
        )

    # 3. Cross-Feature Correlation
    corr_levels = _correlation_block(level_flat, OHLCV_FEATURES, reference_name="real_test")
    corr_returns = (
        _correlation_block(return_flat, RETURN_FEATURES, reference_name="real_test")
        if has_transitions
        else {"feature_names": list(RETURN_FEATURES), "matrices": {}, "differences_vs_real_test": {}}
    )

    # 4. Diversity & Mode Collapse
    div_metrics: dict[str, Any] = {}
    collapse_diag: dict[str, Any] = {}
    if has_transitions:
        for name, arr in level_collections.items():
            try:
                div = cross_sequence_diversity(
                    arr,
                    feature_mean=train_mean,
                    feature_scale=train_scale,
                    thresholds=DEFAULT_NEAR_DUPLICATE_THRESHOLDS,
                )
                div_metrics[name] = sanitize_json(div)
            except Exception as exc:
                div_metrics[name] = {"status": "unavailable", "reason": str(exc), "sequence_count": int(len(arr))}
        real_div = div_metrics.get("real_test") if div_metrics.get("real_test", {}).get("sequence_count", 0) >= 2 else None
        for name in candidate_valid_seqs:
            if name in div_metrics:
                collapse_diag[name] = _assess_mode_collapse(name, div_metrics[name], real_div)
    else:
        unavailable_log.append(
            {
                "section": "diversity_and_mode_collapse",
                "metric": "cross_sequence_diversity",
                "target": "all",
                "reason": "sequence_length < 2 prevents computing within-sequence return diversity.",
            }
        )

    # 5. Predictive Utility (Leak-free Ridge TSTR vs TRTR & Zero-Return Reference)
    eff_context = min(cfg.predictive_context_steps, max(0, transition_steps - 1)) if has_transitions else 0
    predictive_block: dict[str, Any]
    if eff_context >= 1 and has_transitions:
        test_grp = return_groups["real_test"]
        trtr = sanitize_json(
            ridge_predictive_utility(
                return_groups["real_training"],
                test_grp,
                feature_names=RETURN_FEATURES,
                context_steps=eff_context,
                alpha=cfg.ridge_alpha,
            )
        )
        zero_ref = sanitize_json(
            zero_return_predictive_utility(
                test_grp,
                feature_names=RETURN_FEATURES,
                context_steps=eff_context,
            )
        )
        tstr_candidates: dict[str, Any] = {}
        trtr_mean_rmse = trtr.get("mean_feature_rmse")
        for key in candidate_valid_seqs:
            try:
                res = sanitize_json(
                    ridge_predictive_utility(
                        return_groups[key],
                        test_grp,
                        feature_names=RETURN_FEATURES,
                        context_steps=eff_context,
                        alpha=cfg.ridge_alpha,
                    )
                )
                if trtr_mean_rmse is not None and res.get("mean_feature_rmse") is not None:
                    res["mean_rmse_gap_vs_trtr"] = float(res["mean_feature_rmse"] - trtr_mean_rmse)
                tstr_candidates[key] = res
            except Exception as exc:
                tstr_candidates[key] = {"status": "unavailable", "reason": str(exc)}
                unavailable_log.append(
                    {
                        "section": "predictive_utility",
                        "metric": "ridge_tstr",
                        "target": key,
                        "reason": str(exc),
                    }
                )

        predictive_block = {
            "status": "ok",
            "method": "leak_free_ridge_next_step_return_forecasting",
            "context_steps": eff_context,
            "ridge_alpha": float(cfg.ridge_alpha),
            "note": (
                "Leak-free Ridge regression trained on each source's transition sequences and evaluated "
                "on chronological real_test sequences; slow unseeded post-hoc GRU training is disabled on CPU."
            ),
            "trtr_real_training": trtr,
            "zero_return_reference": zero_ref,
            "candidates": tstr_candidates,
        }
    else:
        reason = f"sequence_length={cfg.sequence_length} leaves < 2 return transition steps for context_steps>=1 prediction."
        unavailable_log.append(
            {"section": "predictive_utility", "metric": "ridge_tstr_trtr", "target": "all", "reason": reason}
        )
        predictive_block = {"status": "unavailable", "reason": reason, "candidates": {}}

    # 6. Constraint Compliance
    constraint_compliance: dict[str, Any] = {}
    for key, seqs in candidate_raw_seqs.items():
        constraint_compliance[key] = _evaluate_candidate_constraints(
            candidate_paths[key],
            seqs,
            rules=rules,
            price_floor=cfg.price_floor,
            cvar_alpha=cfg.cvar_alpha,
        )

    # 7. Projections (PCA + t-SNE in standardized return-transition space)
    proj_inputs = {"real_test": real_test_seqs, **candidate_valid_seqs}
    projections = _compute_projections(
        proj_inputs,
        train_mean=train_mean,
        train_scale=train_scale,
        max_sequences=cfg.max_projection_sequences,
        seed=cfg.seed,
        unavailable_log=unavailable_log,
    )

    # 8. Sample OHLCV Sequences for chart overlays
    seq_example_inputs = {"real_test": real_test_seqs, **candidate_valid_seqs}
    sequence_examples = _extract_sequence_examples(seq_example_inputs, max_examples=cfg.max_example_sequences)

    report: dict[str, Any] = {
        "reproducibility": {
            "schema_version": "stage_c.v1",
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "dataset_id": dataset_id,
            "dataset_filename": dataset_filename,
            "dataset_sha256": sha256_val,
            "seed": int(cfg.seed),
            "generation_config": sanitize_json(dict(generation_config or {})),
            "evaluation_config": sanitize_json(asdict(cfg)),
            "software_versions": software_versions_snapshot(),
            "split_summary": {
                "total_rows": int(len(raw_rows)),
                "train_rows": int(len(train_rows)),
                "validation_rows": int(len(val_rows)),
                "test_rows": int(len(test_rows)),
                "real_training_sequences": int(len(real_train_seqs)),
                "real_validation_sequences": int(len(real_val_seqs)),
                "real_test_sequences": int(len(real_test_seqs)),
                "scaler_fit_split": "training_only",
            },
            "artifact_files": {
                key: meta["csv_filename"] for key, meta in candidate_meta.items()
            },
        },
        "candidates": candidate_meta,
        "candidate_summaries": {},
        "marginal_fidelity": {
            "level_statistics": level_stats,
            "return_statistics": return_stats,
            "level_distribution_vs_real_test": level_vs_test,
            "return_distribution_vs_real_test": return_vs_test,
            "return_distribution_vs_real_training": return_vs_train,
            "distribution_histograms": {
                "returns": return_histograms,
                "levels": level_histograms,
            },
        },
        "temporal_behavior": {
            "effective_max_acf_lag": eff_max_lag,
            "effective_level_max_acf_lag": level_max_lag,
            "effective_volatility_window": eff_vol_window,
            "return_autocorrelation": return_acf,
            "level_autocorrelation": level_acf,
            "sequence_lag1_acf": seq_acf1,
            "rolling_volatility": {
                "window": eff_vol_window,
                "statistics": rolling_vol_stats,
                "distance_vs_real_test": rolling_vol_dist,
            },
        },
        "cross_feature_correlation": {
            "levels": corr_levels,
            "returns": corr_returns,
        },
        "diversity_and_mode_collapse": {
            "thresholds": [float(t) for t in DEFAULT_NEAR_DUPLICATE_THRESHOLDS],
            "metrics": div_metrics,
            "collapse_diagnosis": collapse_diag,
        },
        "predictive_utility": predictive_block,
        "constraint_compliance": constraint_compliance,
        "projections": projections,
        "sequence_examples": sequence_examples,
        "unavailable_metrics": unavailable_log,
        "diagnostic_notes": [
            *(
                [
                    f"Low training budget (epochs={generation_config.get('epochs')} < 5): "
                    "1-2 epoch TimeGAN runs leave Embedder/Recovery undertrained and commonly trigger amplitude collapse."
                ]
                if generation_config and isinstance(generation_config.get("epochs"), int) and generation_config.get("epochs") < 5
                else []
            ),
            "level_mean_w1 averages raw dollar prices with raw share Volume (~1e6+); inspect close_level_w1 and return_mean_w1 for scale-invariant fidelity.",
        ],
    }

    report["candidate_summaries"] = {
        key: extract_candidate_summary(report, key) for key in candidate_meta
    }

    # 9. Within-run Baseline vs ACL-TSG comparison if ACL artifacts exist
    trtr_close_rmse = (
        predictive_block.get("trtr_real_training", {})
        .get("features", {})
        .get("close_log_return", {})
        .get("rmse")
    )
    real_acf1_mean = _extract_acf1_value(seq_acf1.get("real_test"))
    baseline_vs_acl: dict[str, Any] = {
        "available": "acl_repaired" in candidate_meta or "acl_raw" in candidate_meta,
    }
    if "baseline_repaired" in report["candidate_summaries"] and "acl_repaired" in report["candidate_summaries"]:
        comp_repaired = _delta_direction_table(
            report["candidate_summaries"]["baseline_repaired"],
            report["candidate_summaries"]["acl_repaired"],
            trtr_close_rmse=sanitize_json(trtr_close_rmse),
            real_acf1_mean=sanitize_json(real_acf1_mean),
        )
        baseline_vs_acl["repaired_comparison"] = comp_repaired
    if "baseline_raw" in report["candidate_summaries"] and "acl_raw" in report["candidate_summaries"]:
        comp_raw = _delta_direction_table(
            report["candidate_summaries"]["baseline_raw"],
            report["candidate_summaries"]["acl_raw"],
            trtr_close_rmse=sanitize_json(trtr_close_rmse),
            real_acf1_mean=sanitize_json(real_acf1_mean),
        )
        baseline_vs_acl["raw_comparison"] = comp_raw
    report["baseline_vs_acl_comparison"] = baseline_vs_acl

    return sanitize_json(report)


def select_primary_candidate_key(evaluation: Mapping[str, Any]) -> str:
    """Pick the representative post-repair (or primary) candidate key for cross-job comparisons."""
    candidates = evaluation.get("candidates", {})
    for preferred in ("acl_repaired", "baseline_repaired", "acl_raw", "baseline_raw"):
        if preferred in candidates:
            return preferred
    keys = list(candidates.keys())
    if not keys:
        raise ValueError("Evaluation report contains no generated candidate artifacts.")
    return str(keys[0])


def compare_generation_runs(
    baseline_eval: Mapping[str, Any],
    candidate_eval: Mapping[str, Any],
    *,
    baseline_job_meta: Mapping[str, Any],
    candidate_job_meta: Mapping[str, Any],
    baseline_candidate_key: str | None = None,
    candidate_candidate_key: str | None = None,
) -> dict[str, Any]:
    """Compare two evaluated generation runs side-by-side and flag config incompatibilities."""
    b_repro = baseline_eval.get("reproducibility", {})
    c_repro = candidate_eval.get("reproducibility", {})
    b_gen = b_repro.get("generation_config", {})
    c_gen = c_repro.get("generation_config", {})

    b_key = baseline_candidate_key or select_primary_candidate_key(baseline_eval)
    c_key = candidate_candidate_key or select_primary_candidate_key(candidate_eval)

    b_summary = baseline_eval.get("candidate_summaries", {}).get(b_key)
    c_summary = candidate_eval.get("candidate_summaries", {}).get(c_key)
    if b_summary is None:
        raise ValueError(f"Baseline job does not have candidate '{b_key}'.")
    if c_summary is None:
        raise ValueError(f"Candidate job does not have candidate '{c_key}'.")

    warnings: list[str] = []
    differences: list[dict[str, Any]] = []

    def _check_field(field: str, label: str, b_val: Any, c_val: Any, *, critical: bool = False) -> None:
        if b_val != c_val:
            differences.append({"field": field, "label": label, "baseline": b_val, "candidate": c_val, "critical": critical})
            prefix = "Incompatible" if critical else "Different"
            warnings.append(f"{prefix} {label}: baseline={b_val!r} vs candidate={c_val!r}.")

    _check_field("dataset_sha256", "dataset SHA-256", b_repro.get("dataset_sha256"), c_repro.get("dataset_sha256"), critical=True)
    _check_field("sequence_length", "sequence_length", b_gen.get("sequence_length"), c_gen.get("sequence_length"), critical=True)
    _check_field("train_ratio", "train_ratio", b_gen.get("train_ratio"), c_gen.get("train_ratio"), critical=True)
    _check_field("validation_ratio", "validation_ratio", b_gen.get("validation_ratio"), c_gen.get("validation_ratio"), critical=True)
    _check_field("epochs", "epochs", b_gen.get("epochs"), c_gen.get("epochs"), critical=False)
    _check_field("hidden_dim", "hidden_dim", b_gen.get("hidden_dim"), c_gen.get("hidden_dim"), critical=False)
    _check_field("batch_size", "batch_size", b_gen.get("batch_size"), c_gen.get("batch_size"), critical=False)
    _check_field("seed", "seed", b_repro.get("seed"), c_repro.get("seed"), critical=False)
    _check_field("rules_signature", "configured rule set", b_gen.get("rules_signature"), c_gen.get("rules_signature"), critical=False)

    same_dataset = b_repro.get("dataset_sha256") == c_repro.get("dataset_sha256")
    trtr_ref = (
        baseline_eval.get("predictive_utility", {})
        .get("trtr_real_training", {})
        .get("features", {})
        .get("close_log_return", {})
        .get("rmse")
        if same_dataset
        else None
    )
    real_acf_ref = (
        _extract_acf1_value(
            baseline_eval.get("temporal_behavior", {})
            .get("sequence_lag1_acf", {})
            .get("real_test")
        )
        if same_dataset
        else None
    )

    delta_table = _delta_direction_table(
        b_summary,
        c_summary,
        trtr_close_rmse=sanitize_json(trtr_ref),
        real_acf1_mean=sanitize_json(real_acf_ref),
    )

    has_critical = any(d["critical"] for d in differences)
    return sanitize_json(
        {
            "compared_at": datetime.now(timezone.utc).isoformat(),
            "baseline_run": {
                "job_id": baseline_job_meta.get("id"),
                "job_type": baseline_job_meta.get("job_type"),
                "dataset_filename": b_repro.get("dataset_filename"),
                "dataset_sha256": b_repro.get("dataset_sha256"),
                "candidate_key": b_key,
                "candidate_label": baseline_eval.get("candidates", {}).get(b_key, {}).get("label", b_key),
                "seed": b_repro.get("seed"),
                "generation_config": b_gen,
                "summary": b_summary,
            },
            "candidate_run": {
                "job_id": candidate_job_meta.get("id"),
                "job_type": candidate_job_meta.get("job_type"),
                "dataset_filename": c_repro.get("dataset_filename"),
                "dataset_sha256": c_repro.get("dataset_sha256"),
                "candidate_key": c_key,
                "candidate_label": candidate_eval.get("candidates", {}).get(c_key, {}).get("label", c_key),
                "seed": c_repro.get("seed"),
                "generation_config": c_gen,
                "summary": c_summary,
            },
            "compatibility": {
                "strictly_comparable": len(differences) == 0,
                "compatible_for_direct_comparison": not has_critical,
                "warnings": warnings,
                "differences": differences,
            },
            "comparison_table": delta_table["rows"],
            "summary_counts": delta_table["summary_counts"],
            "trtr_close_rmse_reference": trtr_ref,
            "real_test_acf1_reference": real_acf_ref,
            "unavailable_metrics": {
                "baseline": baseline_eval.get("unavailable_metrics", []),
                "candidate": candidate_eval.get("unavailable_metrics", []),
            },
        }
    )
