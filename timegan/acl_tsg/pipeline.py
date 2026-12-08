"""Return-feature ACL-TSG pipeline using the existing TimeGAN trainer.

This experiment changes preprocessing and the Recovery output activation only.
It does NOT add an adaptive logic-guided training loss.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
import sklearn
import torch

from data_loading import load_dataset, load_from_csv
from .return_preprocessing import (
    prepare_return_splits,
    inverse_generated_sequences,
    sample_initial_closes,
)
from .logical_loss import LogicalLossConfig, OHLCVLogicalLoss, validate_soft_rules
from .conflicts import detect_conflicts, recommend_resolutions
from .projection import repair_ohlcv
from .rules import (
    OHLCV_FIELDS,
    ConstraintStatus,
    Rule,
    RuleKind,
    evaluate_ohlcv,
    evaluate_rule,
    violation_summary,
)

FIDELITY_WARNING = (
    "Passing supported OHLCV rules establishes feasibility only; it does not "
    "prove statistical, temporal, predictive, or privacy fidelity."
)


@dataclass(frozen=True)
class ACLTSGConfig:
    csv_path: str | Path
    output_dir: str | Path
    seed: int = 42
    sequence_length: int = 8
    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    epochs: int = 1
    hidden_dim: int = 4
    num_layers: int = 2
    batch_size: int = 128
    torch_num_threads: int = 1
    price_floor: float = 1e-12
    cvar_alpha: float = 0.95
    rules: tuple[Rule, ...] = ()
    logical_loss_weights: tuple[float, ...] = ()
    validation_logic_weight: float = 1.0
    smooth_hinge_tau: float = 0.1

    def __post_init__(self) -> None:
        if self.sequence_length < 1:
            raise ValueError("sequence_length must be positive.")
        if not (0 < self.train_ratio < 1 and 0 < self.validation_ratio < 1):
            raise ValueError("Split ratios must be between 0 and 1.")
        if self.train_ratio + self.validation_ratio >= 1:
            raise ValueError("train_ratio + validation_ratio must be less than 1.")
        if self.epochs < 1 or self.hidden_dim < 1 or self.num_layers < 2:
            raise ValueError("Invalid epochs, hidden_dim, or num_layers.")
        if self.batch_size < 2 or self.torch_num_threads < 1:
            raise ValueError("batch_size must be >= 2 and torch_num_threads >= 1.")
        if not math.isfinite(self.price_floor) or self.price_floor <= 0:
            raise ValueError("price_floor must be finite and positive.")
        if not math.isfinite(self.cvar_alpha) or not 0 <= self.cvar_alpha < 1:
            raise ValueError("cvar_alpha must satisfy 0 <= alpha < 1.")
        if not math.isfinite(self.validation_logic_weight) or self.validation_logic_weight < 0:
            raise ValueError("validation_logic_weight must be finite and nonnegative.")
        if not math.isfinite(self.smooth_hinge_tau) or self.smooth_hinge_tau <= 0:
            raise ValueError("smooth_hinge_tau must be finite and positive.")
        normalized = []
        for rule in self.rules:
            if rule.kind is not RuleKind.SOFT:
                raise ValueError("User-configured rules must be soft.")
            normalized.append(replace(rule, feature=rule.feature.strip().casefold()))
        object.__setattr__(self, "rules", validate_soft_rules(tuple(normalized)))
        if any(isinstance(value, bool) for value in self.logical_loss_weights):
            raise ValueError("Logical-loss candidates must be numeric weights, not booleans.")
        candidate_weights = tuple(float(value) for value in self.logical_loss_weights)
        if candidate_weights:
            if len(candidate_weights) < 2:
                raise ValueError("Weight selection requires at least two candidate weights.")
            if any(not math.isfinite(value) or value < 0 for value in candidate_weights):
                raise ValueError("Logical-loss candidates must be finite and nonnegative.")
            if len(set(candidate_weights)) != len(candidate_weights):
                raise ValueError("Logical-loss candidate weights must be unique.")
            if 0.0 not in candidate_weights:
                raise ValueError("Logical-loss weight selection must include zero for baseline parity.")
        object.__setattr__(self, "logical_loss_weights", candidate_weights)


class _SeedContext:
    def __init__(self, seed: int, threads: int):
        self.seed, self.threads = seed, threads

    def __enter__(self):
        self.py_state = random.getstate()
        self.np_state = np.random.get_state()
        self.torch_state = torch.random.get_rng_state()
        self.thread_state = torch.get_num_threads()
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.threads)

    def __exit__(self, exc_type, exc, tb):
        torch.set_num_threads(self.thread_state)
        torch.random.set_rng_state(self.torch_state)
        np.random.set_state(self.np_state)
        random.setstate(self.py_state)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _windows(values: np.ndarray, length: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or len(values) < length:
        raise ValueError(f"Each split must contain at least {length} rows.")
    return np.stack([values[i:i + length] for i in range(len(values) - length + 1)])


def _resolve_ohlcv(frame: pd.DataFrame, values: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    names = [str(c).strip().casefold() for c in frame.columns]
    positions = []
    for field in OHLCV_FIELDS:
        if names.count(field) != 1:
            raise ValueError(f"CSV must contain exactly one '{field}' column.")
        positions.append(names.index(field))
    selected = frame.iloc[:, positions].apply(pd.to_numeric, errors="raise").to_numpy(np.float64)
    if values.ndim != 2 or values.shape[0] != len(frame):
        raise ValueError("CSV loader output does not match the source frame.")
    # Use the frame as the authoritative OHLCV source and canonical field order.
    if not np.isfinite(selected).all():
        raise ValueError("OHLCV data contains non-finite values.")
    return selected, tuple(OHLCV_FIELDS)


def _serialize_validation(report) -> dict[str, Any]:
    per_rule = {k: asdict(v) for k, v in report.rules.items()}
    return {
        "status": report.status.value,
        "row_count": report.row_count,
        "invalid_row_count": report.invalid_row_count,
        "total_rule_violations": int(sum(v.violation_count for v in report.rules.values())),
        "per_rule": per_rule,
    }


def _validate(data: np.ndarray, *, price_floor: float, cvar_alpha: float):
    flat = np.asarray(data, dtype=np.float64).reshape(-1, 5)
    columns = {name: flat[:, i] for i, name in enumerate(OHLCV_FIELDS)}
    return evaluate_ohlcv(columns, price_floor=price_floor, cvar_alpha=cvar_alpha)


def _soft_rules(data: np.ndarray, rules: Sequence[Rule], alpha: float) -> dict[str, Any]:
    flat = np.asarray(data, dtype=np.float64).reshape(-1, 5)
    result = {}
    for rule in rules:
        vals = flat[:, OHLCV_FIELDS.index(rule.feature)]
        summary = violation_summary(
            evaluate_rule(rule, vals, scale=1.0),
            tolerance=rule.tolerance,
            alpha=alpha,
        )
        result[rule.id] = asdict(summary)
    return result


def _tolerance_adjusted_rules(rules: Sequence[Rule]) -> tuple[Rule, ...]:
    adjusted = []
    for rule in rules:
        if rule.operator == "ge":
            threshold = float(rule.threshold) - rule.tolerance
        elif rule.operator == "le":
            threshold = float(rule.threshold) + rule.tolerance
        else:
            lower, upper = (float(value) for value in rule.threshold)
            threshold = (lower - rule.tolerance, upper + rule.tolerance)
        adjusted.append(replace(rule, threshold=threshold, tolerance=0.0))
    return tuple(adjusted)


def _validation_candidate_score(
    generated_scaled: np.ndarray,
    validation_windows: np.ndarray,
    scaler,
    training_close: np.ndarray,
    rules: Sequence[Rule],
    *,
    seed: int,
    price_floor: float,
    cvar_alpha: float,
    validation_logic_weight: float,
) -> dict[str, Any]:
    """Score a candidate from validation moments and unprojected rule reports.

    No row-wise prediction loss, projection, or test observations are used.
    Anchors are sampled exclusively from the training Close pool.
    """

    generated = np.asarray(generated_scaled, dtype=np.float64)
    reference = np.asarray(validation_windows, dtype=np.float64)
    if generated.shape != reference.shape or generated.ndim != 3 or generated.shape[-1] != 5:
        raise ValueError("Validation candidate and validation windows must have matching 3D shapes.")
    if not np.isfinite(generated).all() or not np.isfinite(reference).all():
        raise ValueError("Validation score inputs contain non-finite values.")
    axes = (0, 1)
    mean_gap = float(np.mean((generated.mean(axis=axes) - reference.mean(axis=axes)) ** 2))
    std_gap = float(np.mean((generated.std(axis=axes) - reference.std(axis=axes)) ** 2))
    moment_discrepancy = mean_gap + std_gap

    anchors = sample_initial_closes(training_close, len(generated), seed=seed)
    source_units = inverse_generated_sequences(generated, scaler, anchors)
    built_in = _validate(source_units, price_floor=price_floor, cvar_alpha=cvar_alpha)
    built_in_means = [float(summary.mean) for summary in built_in.rules.values()]
    adjusted_rules = _tolerance_adjusted_rules(rules)
    soft = _soft_rules(source_units, adjusted_rules, cvar_alpha)
    soft_means = [
        float(soft[rule.id]["mean"]) * float(rule.weight)
        for rule in rules
    ]
    all_means = built_in_means + soft_means
    constraint_score = float(np.mean(all_means)) if all_means else 0.0
    score = moment_discrepancy + validation_logic_weight * constraint_score
    if not math.isfinite(score):
        raise ValueError("Validation candidate score is non-finite; inspect generated values and rule bounds.")
    return {
        "validation_score": float(score),
        "standardized_feature_mean_squared_gap": mean_gap,
        "standardized_feature_std_squared_gap": std_gap,
        "standardized_feature_moment_discrepancy": moment_discrepancy,
        "mean_normalized_builtin_rule_violation": float(np.mean(built_in_means)),
        "mean_soft_rule_violation": float(np.mean(soft_means)) if soft_means else 0.0,
        "built_in_validation": _serialize_validation(built_in),
        "soft_rule_validation": soft,
        "anchor_policy": "sampled from training Close values only",
        "projection_applied": False,
    }


def _json_rule(rule: Rule) -> dict[str, Any]:
    result = asdict(rule)
    result["kind"] = rule.kind.value
    if isinstance(rule.threshold, tuple):
        result["threshold"] = list(rule.threshold)
    return result


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _save_csv(path: Path, data: np.ndarray) -> None:
    count, length, _ = data.shape
    frame = pd.DataFrame(np.asarray(data).reshape(-1, 5), columns=list(OHLCV_FIELDS))
    frame.insert(0, "time_step", np.tile(np.arange(length), count))
    frame.insert(0, "sequence_id", np.repeat(np.arange(count), length))
    frame.to_csv(path, index=False, float_format="%.17g")


def _feature_metrics(baseline: np.ndarray, repaired: np.ndarray) -> dict[str, Any]:
    from scripts.evaluate_repair_impact import _feature_metrics as metrics
    return metrics(baseline, repaired)


def run_acl_tsg(config: ACLTSGConfig) -> dict[str, Any]:
    """Train TimeGAN on standardized OHLCV return features, then reconstruct prices."""
    started = time.perf_counter()
    input_path = Path(config.csv_path).expanduser().resolve()
    output_path = Path(config.output_dir).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing results: {output_path}")

    conflict = detect_conflicts(config.rules, price_floor=config.price_floor)
    if not conflict.can_train:
        raise ValueError(
            f"Configured rules block training (status={conflict.status.value}, "
            f"hard_conflicts={len(conflict.hard_conflicts)}, "
            f"unknown_rules={list(conflict.unknown_rule_ids)})."
        )
    recommendations = recommend_resolutions(config.rules, conflict, price_floor=config.price_floor)

    with _SeedContext(config.seed, config.torch_num_threads):
        frame = load_from_csv(input_path)
        loaded = load_dataset(input_path)  # validate loader still reads this input
        raw_ohlcv, feature_order = _resolve_ohlcv(frame, loaded)

        # Preserve CSV source row order. The stock file has no date column, so
        # chronological direction cannot be independently verified.
        splits = prepare_return_splits(
            raw_ohlcv,
            train_ratio=config.train_ratio,
            val_ratio=config.validation_ratio,
        )
        train_windows = _windows(splits["train"], config.sequence_length)
        validation_windows = _windows(splits["validation"], config.sequence_length)

        remainder = len(train_windows) % config.batch_size
        if remainder == 1:
            raise ValueError(
                "batch_size leaves a singleton final batch. Choose a batch size "
                "that does not leave exactly one training window."
            )

        from timegan import TimeGAN
        candidate_weights = config.logical_loss_weights or (0.0,)
        tuning_enabled = bool(config.logical_loss_weights)
        candidate_models: dict[float, TimeGAN] = {}
        candidate_rng_states: dict[float, torch.Tensor] = {}
        candidate_history: dict[float, list[dict[str, Any]]] = {}
        candidate_records: list[dict[str, Any]] = []
        training_seconds = 0.0

        for logical_weight in candidate_weights:
            logical_loss = None
            if logical_weight > 0.0:
                logical_loss = OHLCVLogicalLoss(
                    splits["scaler"].mean_,
                    splits["scaler"].scale_,
                    splits["training_close"],
                    rules=config.rules,
                    price_floor=config.price_floor,
                    config=LogicalLossConfig(smooth_hinge_tau=config.smooth_hinge_tau),
                    seed=config.seed,
                )

            # Reset the same RNG state for each candidate. Logical anchor
            # sampling uses a private seeded NumPy generator, so it cannot
            # perturb TimeGAN's baseline Torch random stream.
            with _SeedContext(config.seed, config.torch_num_threads):
                model = TimeGAN(
                    module_name="gru",
                    input_features=5,
                    hidden_dim=config.hidden_dim,
                    num_layers=config.num_layers,
                    epochs=config.epochs,
                    batch_size=config.batch_size,
                    device="cpu",
                    recovery_output_activation="linear",
                    logical_loss_fn=logical_loss,
                    logical_loss_weight=logical_weight,
                )
                train_started = time.perf_counter()
                model.fit(train_windows)
                this_training_seconds = time.perf_counter() - train_started
                training_seconds += this_training_seconds
                post_fit_rng = torch.random.get_rng_state()
                candidate_history[logical_weight] = model.history["joint"]

                validation_score = None
                if tuning_enabled:
                    # Candidate weights are selected only against validation
                    # data. Save/restore Torch RNG so validation generation
                    # does not change the subsequent test-sized generation.
                    validation_scaled = np.asarray(
                        model.transform(validation_windows.shape), dtype=np.float64
                    )
                    torch.random.set_rng_state(post_fit_rng)
                    if validation_scaled.shape != validation_windows.shape:
                        raise RuntimeError("Validation generation returned an unexpected shape.")
                    validation_score = _validation_candidate_score(
                        validation_scaled,
                        validation_windows,
                        splits["scaler"],
                        splits["training_close"],
                        config.rules,
                        seed=config.seed,
                        price_floor=config.price_floor,
                        cvar_alpha=config.cvar_alpha,
                        validation_logic_weight=config.validation_logic_weight,
                    )
                candidate_models[logical_weight] = model
                candidate_rng_states[logical_weight] = post_fit_rng

            candidate_records.append({
                "logical_loss_weight": float(logical_weight),
                "training_seconds": float(this_training_seconds),
                "joint_history": candidate_history[logical_weight],
                "validation": validation_score,
            })

        if tuning_enabled:
            selected_record = min(
                candidate_records,
                key=lambda row: (
                    row["validation"]["validation_score"],
                    row["logical_loss_weight"],
                ),
            )
            selected_logical_weight = float(selected_record["logical_loss_weight"])
        else:
            selected_record = None
            selected_logical_weight = 0.0
        # Held-out test values are first accessed after candidate selection.
        test_windows = _windows(splits["test"], config.sequence_length)

        def _generate_test_candidate(weight: float) -> np.ndarray:
            previous_rng = torch.random.get_rng_state()
            try:
                torch.random.set_rng_state(candidate_rng_states[weight])
                output = np.asarray(
                    candidate_models[weight].transform(test_windows.shape), dtype=np.float64
                )
            finally:
                torch.random.set_rng_state(previous_rng)
            if output.shape != test_windows.shape:
                raise RuntimeError(
                    f"Unexpected generated shape {output.shape}; expected {test_windows.shape}."
                )
            if not np.isfinite(output).all():
                raise ValueError("TimeGAN generated non-finite return features.")
            return output

        generated_scaled = _generate_test_candidate(0.0)
        acl_scaled = (
            _generate_test_candidate(selected_logical_weight)
            if tuning_enabled else None
        )
        anchors = sample_initial_closes(
            splits["training_close"], len(generated_scaled), seed=config.seed
        )

        def _evaluate_generated(scaled: np.ndarray) -> dict[str, Any]:
            decoded = inverse_generated_sequences(scaled, splits["scaler"], anchors)
            if decoded.shape != (len(test_windows), config.sequence_length, 5):
                raise RuntimeError("Inverse reconstruction returned an unexpected shape.")
            if not np.isfinite(decoded).all():
                raise ValueError("Reconstructed OHLCV values contain non-finite values.")
            before_report = _validate(decoded, price_floor=config.price_floor, cvar_alpha=config.cvar_alpha)
            repair_result = repair_ohlcv(
                decoded, feature_names=feature_order,
                price_floor=config.price_floor, cvar_alpha=config.cvar_alpha,
            )
            repaired_data = repair_result.repaired_data
            after_report = _validate(
                repaired_data, price_floor=config.price_floor, cvar_alpha=config.cvar_alpha
            )
            if _serialize_validation(before_report) != _serialize_validation(repair_result.before):
                raise RuntimeError("Baseline validator and repair operator disagree.")
            if after_report.status is not ConstraintStatus.PASS:
                raise RuntimeError("Repaired data did not pass OHLCV validation.")
            if _serialize_validation(after_report) != _serialize_validation(repair_result.after):
                raise RuntimeError("Repaired validator and repair operator disagree.")
            return {
                "raw": decoded,
                "repaired": repaired_data,
                "before": before_report,
                "after": after_report,
                "repair": repair_result,
                "features": _feature_metrics(decoded, repaired_data),
                "soft_before": _soft_rules(decoded, config.rules, config.cvar_alpha),
                "soft_after": _soft_rules(repaired_data, config.rules, config.cvar_alpha),
            }

        baseline_result = _evaluate_generated(generated_scaled)
        baseline = baseline_result["raw"]
        repaired = baseline_result["repaired"]
        before = baseline_result["before"]
        after = baseline_result["after"]
        repair = baseline_result["repair"]
        metrics = baseline_result["features"]
        soft_before = baseline_result["soft_before"]
        soft_after = baseline_result["soft_after"]

        acl_result = _evaluate_generated(acl_scaled) if acl_scaled is not None else None

    before_record, after_record = _serialize_validation(before), _serialize_validation(after)
    before_count = before_record["total_rule_violations"]
    after_count = after_record["total_rule_violations"]
    changed = int(sum(repair.corrected_value_counts.values()))
    total = int(baseline.size)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.mkdir(exist_ok=False)
    _save_csv(output_path / "baseline_generated.csv", baseline)
    _save_csv(output_path / "repaired_generated.csv", repaired)
    output_files = [
        "baseline_generated.csv", "repaired_generated.csv",
        "configuration.json", "scaler_information.json", "comparison_report.json",
    ]
    if acl_result is not None:
        _save_csv(output_path / "acl_generated.csv", acl_result["raw"])
        _save_csv(output_path / "acl_repaired.csv", acl_result["repaired"])
        _write_json(output_path / "logical_loss_selection.json", {
            "candidate_weights": list(config.logical_loss_weights),
            "selected_weight": selected_logical_weight,
            "validation_score_definition": (
                "mean squared gap of standardized feature means plus standard deviations "
                "+ validation_logic_weight times mean normalized OHLCV and configured-rule violations"
            ),
            "validation_logic_weight": config.validation_logic_weight,
            "selection_tie_break": "smallest logical-loss weight",
            "training_split_only_for_fit_and_scaler": True,
            "price_anchors_sampled_from_training_close_only": True,
            "held_out_test_used_for_selection": False,
            "repair_applied_during_selection": False,
            "candidates": candidate_records,
        })
        _write_json(output_path / "logical_loss_history.json", {
            "selected_weight": selected_logical_weight,
            "candidate_joint_history": {
                f"weight_{weight:g}": candidate_history[weight]
                for weight in config.logical_loss_weights
            },
        })
        output_files.extend((
            "acl_generated.csv", "acl_repaired.csv",
            "logical_loss_selection.json", "logical_loss_history.json",
        ))

    train_rows = int(len(raw_ohlcv) * config.train_ratio)
    val_end = int(len(raw_ohlcv) * (config.train_ratio + config.validation_ratio))
    scaler = splits["scaler"]
    _write_json(output_path / "configuration.json", {
        "input_csv": str(input_path),
        "output_dir": str(output_path),
        "feature_order": list(feature_order),
        "seed": config.seed,
        "sequence_length": config.sequence_length,
        "train_ratio": config.train_ratio,
        "validation_ratio": config.validation_ratio,
        "epochs": config.epochs,
        "hidden_dim": config.hidden_dim,
        "num_layers": config.num_layers,
        "batch_size": config.batch_size,
        "logical_loss_candidates": list(config.logical_loss_weights),
        "selected_logical_loss_weight": selected_logical_weight,
        "validation_logic_weight": config.validation_logic_weight,
        "smooth_hinge_tau": config.smooth_hinge_tau,
        "device": "cpu",
        "preprocessing": "OHLCV log-return features plus log1p(volume), StandardScaler fit on training split only",
        "recovery_output_activation": "linear",
        "row_order": "CSV source order; date direction unverified because no date column",
        "timegan_training_objective": (
            "original TimeGAN objective with default-off logical loss; candidate weights selected on validation only"
            if tuning_enabled else "original TimeGAN objective; logical loss disabled"
        ),
        "configured_soft_rules": [_json_rule(rule) for rule in config.rules],
        "software_versions": {
            "python": sys.version.split()[0], "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
    })
    _write_json(output_path / "scaler_information.json", {
        "feature_order": list(feature_order),
        "transformed_feature_order": list(splits["feature_names"]),
        "fit_split": "training only",
        "fit_rows": int(len(splits["train"])),
        "mean": scaler.mean_.astype(float).tolist(),
        "scale": scaler.scale_.astype(float).tolist(),
        "training_close_min": float(np.min(splits["training_close"])),
        "training_close_max": float(np.max(splits["training_close"])),
        "anchor_policy": "sampled from training closes only; no test close values used",
    })

    report = {
        "pipeline": (
            "ACL-TSG return-feature TimeGAN baseline and validation-selected logical-loss candidate, each with separate repair"
            if tuning_enabled else "ACL-TSG return-feature TimeGAN baseline plus OHLCV repair"
        ),
        "source_csv": str(input_path),
        "source_csv_sha256": _sha256(input_path),
        "feature_order": list(feature_order),
        "generated_sequences": int(len(baseline)),
        "sequence_length": int(config.sequence_length),
        "generated_timepoints": int(baseline.shape[0] * baseline.shape[1]),
        "split": {
            "method": "source-row chronological split before windowing; source direction unverified",
            "training_rows": train_rows,
            "validation_rows": val_end - train_rows,
            "test_rows": len(raw_ohlcv) - val_end,
            "training_windows": len(train_windows),
            "validation_windows": len(validation_windows),
            "test_windows_and_generated_sequences": len(test_windows),
        },
        "rule_counts_baseline": before_record,
        "rule_counts_repaired": after_record,
        "repair_impact": {
            "changed_rows": int(repair.corrected_row_count),
            "changed_values": changed,
            "values_total": total,
            "percentage_values_changed": float(100 * changed / total),
            "violations_removed": int(before_count - after_count),
            "percentage_violations_removed": (
                float(100 * (before_count - after_count) / before_count) if before_count else None
            ),
            "corrected_values_by_feature": dict(repair.corrected_value_counts),
        },
        "features": metrics,
        "configured_soft_rules": {
            "conflict_status": conflict.status.value,
            "soft_tradeoffs": [asdict(item) for item in conflict.soft_tradeoffs],
            "resolution_recommendations": [asdict(item) for item in recommendations],
            "baseline_evaluations": soft_before,
            "repaired_evaluations": soft_after,
            "affects_training": bool(tuning_enabled and selected_logical_weight > 0.0),
            "affects_repair": False,
            "note": (
                "Fixed Rule.weight values are used by the differentiable soft-rule penalty when enabled; "
                "priority is only for conflict recommendations. No adaptive update is implemented."
                if tuning_enabled else "Soft rules are evaluated only; logical training is disabled."
            ),
        },
        "logical_training": (
            {
                "enabled": True,
                "selected_weight": selected_logical_weight,
                "candidate_weights": list(config.logical_loss_weights),
                "selection_split": "chronological validation only",
                "held_out_test_used_for_selection": False,
                "training_component_history_file": "logical_loss_history.json",
                "selected_acl_rule_counts_raw": _serialize_validation(acl_result["before"]),
                "selected_acl_rule_counts_repaired": _serialize_validation(acl_result["after"]),
                "selected_acl_repair_impact": {
                    "changed_rows": int(acl_result["repair"].corrected_row_count),
                    "changed_values": int(sum(acl_result["repair"].corrected_value_counts.values())),
                    "corrected_values_by_feature": dict(acl_result["repair"].corrected_value_counts),
                },
                "selected_acl_features": acl_result["features"],
            }
            if acl_result is not None else {"enabled": False, "selected_weight": 0.0}
        ),
        "training_time_seconds": float(training_seconds),
        "execution_time_seconds": float(time.perf_counter() - started),
        "fidelity_warning": FIDELITY_WARNING,
        "output_files": output_files,
    }
    _write_json(output_path / "comparison_report.json", report)
    return report
