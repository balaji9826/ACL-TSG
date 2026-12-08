"""Phase 4.1: baseline parity, ten-epoch screening, and fixed ACF calibration.

Only the chronological training and validation rows are read. The original
TimeGAN class is loaded from the current git HEAD in memory for parity and
baseline runs; no baseline source file is copied or modified.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
from dataclasses import asdict
from datetime import datetime
import hashlib
import io
import json
import math
import platform
from pathlib import Path
import random
import subprocess
import sys
import time
import types
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from scipy.stats import wasserstein_distance
from sklearn.preprocessing import MinMaxScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from acl_tsg.fidelity import (  # noqa: E402
    evaluate_phase2_fidelity,
    rolling_volatility_groups,
    transition_features,
)
from acl_tsg.projection import repair_ohlcv  # noqa: E402
from acl_tsg.return_preprocessing import (  # noqa: E402
    OHLCV_COLUMNS,
    RETURN_COLUMNS,
    inverse_generated_sequences,
    ohlcv_to_return_features,
    sample_initial_closes,
)
from acl_tsg.rules import OHLCV_FIELDS, evaluate_ohlcv  # noqa: E402
from acl_tsg.sequence_acf import (  # noqa: E402
    DEFAULT_VARIANCE_TOLERANCE,
    UndefinedACFError,
    close_returns_from_ohlcv_sequences,
    sequence_lag1_acf_numpy,
    sequence_lag1_acf_torch,
)
from timegan import TimeGAN as ACLTimeGAN  # noqa: E402


TRAIN_ROWS = 2579
VALIDATION_ROWS = 553
VALIDATION_END = TRAIN_ROWS + VALIDATION_ROWS
SEQUENCE_LENGTH = 8
SEEDS = (17, 42, 73)
HIDDEN_DIM = 4
NUM_LAYERS = 2
BATCH_SIZE = 128
TORCH_THREADS = 1
LEARNING_RATE = 1e-3
TRAINING_EPOCHS = 10
PRICE_FLOOR = 1e-12
VARIANCE_TOLERANCE = DEFAULT_VARIANCE_TOLERANCE
TARGET_GRADIENT_RATIOS = (0.01, 0.10)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(TORCH_THREADS)


def _load_original_timegan() -> tuple[type, str, str]:
    root = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=PROJECT_ROOT, text=True
    ).strip()
    relative = PROJECT_ROOT.resolve().relative_to(Path(root).resolve()).as_posix()
    source_path = f"{relative}/timegan.py"
    source = subprocess.check_output(
        ["git", "show", f"HEAD:{source_path}"], cwd=root, text=True
    )
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    module = types.ModuleType("phase41_original_timegan_reference")
    exec(compile(source, f"git:{commit}:{source_path}", "exec"), module.__dict__)
    return module.TimeGAN, commit, hashlib.sha256(source.encode("utf-8")).hexdigest()


def _load_train_validation(csv_path: Path) -> dict[str, Any]:
    frame = pd.read_csv(csv_path, nrows=VALIDATION_END)
    if len(frame) != VALIDATION_END:
        raise ValueError(
            f"Expected {VALIDATION_END} training+validation rows; read {len(frame)}."
        )
    lookup = {str(column).strip().casefold(): column for column in frame.columns}
    missing = [name for name in OHLCV_COLUMNS if name.casefold() not in lookup]
    if missing:
        raise ValueError(f"Dataset is missing OHLCV columns: {missing}.")
    raw = frame[[lookup[name.casefold()] for name in OHLCV_COLUMNS]].apply(
        pd.to_numeric, errors="raise"
    ).to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("Training/validation OHLCV contains non-finite values.")

    raw_train = raw[:TRAIN_ROWS].copy()
    raw_validation = raw[TRAIN_ROWS:VALIDATION_END].copy()
    return_features = ohlcv_to_return_features(raw)
    scaler = MinMaxScaler(feature_range=(0.0, 1.0)).fit(return_features[:TRAIN_ROWS])
    train_scaled = scaler.transform(return_features[:TRAIN_ROWS]).astype(np.float32)
    validation_scaled = scaler.transform(
        return_features[TRAIN_ROWS:VALIDATION_END]
    ).astype(np.float32)

    def windows(array: np.ndarray) -> np.ndarray:
        if len(array) < SEQUENCE_LENGTH:
            raise ValueError("Not enough rows to create length-8 windows.")
        return np.stack(
            [array[start:start + SEQUENCE_LENGTH]
             for start in range(len(array) - SEQUENCE_LENGTH + 1)]
        )

    def nonoverlap_sequences(array: np.ndarray) -> np.ndarray:
        count = len(array) // SEQUENCE_LENGTH
        if count == 0:
            raise ValueError("Not enough rows for a length-8 ACF sequence.")
        return array[:count * SEQUENCE_LENGTH].reshape(count, SEQUENCE_LENGTH, 5)

    training_sequences = nonoverlap_sequences(raw_train)
    validation_sequences = nonoverlap_sequences(raw_validation)
    training_acf = sequence_lag1_acf_numpy(
        close_returns_from_ohlcv_sequences(training_sequences),
        variance_tolerance=VARIANCE_TOLERANCE,
    )
    validation_acf = sequence_lag1_acf_numpy(
        close_returns_from_ohlcv_sequences(validation_sequences),
        variance_tolerance=VARIANCE_TOLERANCE,
    )
    if training_acf.value is None or validation_acf.value is None:
        raise UndefinedACFError("Real training or validation ACF target is undefined.")

    return {
        "raw_training": raw_train,
        "raw_validation": raw_validation,
        "train_windows": windows(train_scaled),
        "validation_windows": windows(validation_scaled),
        "scaler": scaler,
        "training_close": raw_train[:, 3].copy(),
        "training_acf_sequences": training_sequences,
        "validation_acf_sequences": validation_sequences,
        "training_acf": training_acf,
        "validation_acf": validation_acf,
        "metadata": {
            "csv": str(csv_path.resolve()),
            "rows_read": int(len(frame)),
            "held_out_test_rows_read": 0,
            "source_feature_order": list(OHLCV_COLUMNS),
            "model_feature_order": list(RETURN_COLUMNS),
            "training_rows": TRAIN_ROWS,
            "validation_rows": VALIDATION_ROWS,
            "train_only_scaler_fit_rows": TRAIN_ROWS,
            "scaler": "MinMaxScaler(feature_range=(0, 1)) fitted on training return features only",
            "training_windows": int(len(windows(train_scaled))),
            "validation_windows": int(len(windows(validation_scaled))),
            "window_stride": 1,
            "acf_sequence_length": SEQUENCE_LENGTH,
            "acf_training_sequences": training_acf.sequence_count,
            "acf_training_rows_used": training_acf.sequence_count * SEQUENCE_LENGTH,
            "acf_training_rows_omitted": int(TRAIN_ROWS % SEQUENCE_LENGTH),
            "acf_training_pairs": training_acf.pair_count,
            "acf_validation_sequences": validation_acf.sequence_count,
            "acf_validation_rows_used": validation_acf.sequence_count * SEQUENCE_LENGTH,
            "acf_validation_rows_omitted": int(VALIDATION_ROWS % SEQUENCE_LENGTH),
            "acf_validation_pairs": validation_acf.pair_count,
        },
    }


def _jsonable(value: Any) -> Any:
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    if hasattr(value, "value") and not isinstance(value, (str, bytes)):
        try:
            return value.value
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_jsonable(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _acf_dict(result: Any) -> dict[str, Any]:
    return asdict(result)


def _generate_source_units(
    model: torch.nn.Module,
    data: dict[str, Any],
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, Any]:
    output_shape = tuple(data["validation_windows"].shape)
    _seed_all(seed)
    scaled = np.asarray(model.transform(output_shape), dtype=np.float64)
    anchors = sample_initial_closes(
        data["training_close"], len(scaled), seed=seed + 7000
    )
    raw = inverse_generated_sequences(scaled, data["scaler"], anchors)
    repair = repair_ohlcv(raw, price_floor=PRICE_FLOOR)
    return raw, repair.repaired_data, repair


def _validation_diagnostics(
    data: dict[str, Any], raw_generated: np.ndarray
) -> dict[str, Any]:
    estimate = sequence_lag1_acf_numpy(
        close_returns_from_ohlcv_sequences(raw_generated),
        variance_tolerance=VARIANCE_TOLERANCE,
    )
    real_validation_acf = data["validation_acf"].value
    validation_close_returns = transition_features(data["raw_validation"])[:, 3]
    synthetic_groups = tuple(transition_features(sequence) for sequence in raw_generated)
    synthetic_close_returns = np.concatenate([group[:, 3] for group in synthetic_groups])
    real_vol = rolling_volatility_groups(
        (transition_features(data["raw_validation"]),), 5
    )[0][:, 3]
    generated_vol_groups = rolling_volatility_groups(synthetic_groups, 5)
    generated_vol = np.concatenate([group[:, 3] for group in generated_vol_groups])
    return {
        "acf1": _acf_dict(estimate),
        "validation_acf_target": real_validation_acf,
        "absolute_validation_acf_error": (
            abs(estimate.value - real_validation_acf)
            if estimate.value is not None else None
        ),
        "close_return_wasserstein_vs_validation": float(
            wasserstein_distance(validation_close_returns, synthetic_close_returns)
        ),
        "rolling_close_return_volatility_wasserstein_vs_validation": float(
            wasserstein_distance(real_vol, generated_vol)
        ),
    }


def _validation_curve_hook(
    model: torch.nn.Module,
    data: dict[str, Any],
    *,
    seed: int,
    steps_per_epoch: int,
    enabled: bool,
) -> list[dict[str, Any]]:
    curve: list[dict[str, Any]] = []
    if not enabled:
        return curve
    batches_per_epoch = math.ceil(len(data["train_windows"]) / BATCH_SIZE)
    supervised_pretraining_steps = model.epochs * batches_per_epoch
    state = {"generator_steps": 0, "pending_epoch_end": False}
    original_g_step = model.optimizer_g.step
    original_e_step = model.optimizer_e.step

    def generator_step(*args: Any, **kwargs: Any) -> Any:
        result = original_g_step(*args, **kwargs)
        state["generator_steps"] += 1
        joint_steps = state["generator_steps"] - supervised_pretraining_steps
        if joint_steps > 0 and joint_steps % steps_per_epoch == 0:
            state["pending_epoch_end"] = True
        return result

    def embedder_step(*args: Any, **kwargs: Any) -> Any:
        result = original_e_step(*args, **kwargs)
        if state["pending_epoch_end"]:
            state["pending_epoch_end"] = False
            torch_state = torch.random.get_rng_state()
            numpy_state = np.random.get_state()
            python_state = random.getstate()
            was_training = model.training
            try:
                raw, _, _ = _generate_source_units(
                    model, data, seed=seed + 90000
                )
                curve.append({
                    "epoch": len(curve) + 1,
                    **_validation_diagnostics(data, raw),
                })
            finally:
                torch.random.set_rng_state(torch_state)
                np.random.set_state(numpy_state)
                random.setstate(python_state)
                model.train(was_training)
        return result

    model.optimizer_g.step = generator_step
    model.optimizer_e.step = embedder_step
    return curve


def _norm(parameters: list[torch.nn.Parameter], gradients: tuple[Any, ...]) -> float:
    return math.sqrt(sum(
        float(gradient.detach().double().square().sum())
        for parameter, gradient in zip(parameters, gradients)
        if gradient is not None
    ))


def _calibrate_coefficients(data: dict[str, Any]) -> dict[str, Any]:
    target = float(data["training_acf"].value)
    records = []
    for seed in SEEDS:
        _seed_all(seed)
        model = ACLTimeGAN(
            module_name="gru", input_features=5, hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS, epochs=1, batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE, device="cpu",
        )
        x = torch.as_tensor(data["train_windows"][:BATCH_SIZE], dtype=torch.float32)
        z = torch.rand_like(x)
        h = model.embedder(x)
        e_hat = model.generator(z)
        h_hat = model.supervisor(e_hat)
        h_hat_supervise = model.supervisor(h)
        x_hat = model.recovery(h_hat)
        y_fake = model.discriminator(h_hat)
        y_fake_e = model.discriminator(e_hat)
        base = model.generator_loss(y_fake, y_fake_e, h, h_hat_supervise, x, x_hat)
        generated_returns = x_hat[:, 1:, 3]
        acf_value = sequence_lag1_acf_torch(
            generated_returns, variance_tolerance=VARIANCE_TOLERANCE
        )
        temporal = (acf_value - target).square()
        parameters = list(model.generator.parameters())
        base_grads = torch.autograd.grad(base, parameters, retain_graph=True, allow_unused=True)
        temporal_grads = torch.autograd.grad(temporal, parameters, retain_graph=True, allow_unused=True)
        base_norm = _norm(parameters, base_grads)
        temporal_norm = _norm(parameters, temporal_grads)
        if base_norm <= 0 or temporal_norm <= 0:
            raise RuntimeError(
                f"Cannot calibrate ACF gradient coefficient for seed {seed}: "
                f"base_norm={base_norm}, temporal_norm={temporal_norm}."
            )
        records.append({
            "seed": seed,
            "initial_generator_acf": float(acf_value.detach()),
            "training_acf_target": target,
            "base_generator_gradient_norm": base_norm,
            "unweighted_acf_generator_gradient_norm": temporal_norm,
            "unweighted_gradient_ratio": temporal_norm / base_norm,
        })

    coefficients = {}
    for ratio in TARGET_GRADIENT_RATIOS:
        values = [ratio * row["base_generator_gradient_norm"] /
                  row["unweighted_acf_generator_gradient_norm"] for row in records]
        coefficients[f"target_gradient_ratio_{ratio:g}"] = float(np.median(values))
    return {
        "method": "median coefficient over fixed-seed training-batch gradient probes",
        "target_gradient_ratios": list(TARGET_GRADIENT_RATIOS),
        "records": records,
        "coefficients": coefficients,
    }


def _attach_acf_objective(
    model: torch.nn.Module,
    *,
    coefficient: float,
    training_target: float,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    original_loss = model.generator_loss
    generator_parameters = list(model.generator.parameters())

    def monitored_generator_loss(*args: Any, **kwargs: Any) -> torch.Tensor:
        base = original_loss(*args, **kwargs)
        x_hat = args[5]
        generated_returns = x_hat[:, 1:, 3]
        try:
            estimate = sequence_lag1_acf_torch(
                generated_returns, variance_tolerance=VARIANCE_TOLERANCE
            )
            acf_error = (estimate - training_target).square()
            undefined = None
        except UndefinedACFError as exc:
            if coefficient > 0:
                raise
            estimate = None
            acf_error = None
            undefined = str(exc)

        record: dict[str, Any] = {
            "acf_estimate": float(estimate.detach()) if estimate is not None else None,
            "acf_loss": float(acf_error.detach()) if acf_error is not None else None,
            "weighted_acf_loss": (
                float((coefficient * acf_error).detach())
                if acf_error is not None else None
            ),
            "training_target": training_target,
            "sequence_count": int(generated_returns.shape[0]),
            "return_count": int(generated_returns.numel()),
            "pair_count": int(generated_returns.shape[0] * (generated_returns.shape[1] - 1)),
            "pooled_variance_x": None,
            "pooled_variance_y": None,
            "weighted_acf_generator_gradient_norm": 0.0,
            "total_generator_gradient_norm": None,
            "undefined_reason": undefined,
        }
        if estimate is not None:
            left = generated_returns.to(torch.float64)[:, :-1].reshape(-1)
            right = generated_returns.to(torch.float64)[:, 1:].reshape(-1)
            record["pooled_variance_x"] = float((left - left.mean()).square().mean().detach())
            record["pooled_variance_y"] = float((right - right.mean()).square().mean().detach())
        if coefficient > 0 and acf_error is not None:
            acf_gradients = torch.autograd.grad(
                coefficient * acf_error,
                generator_parameters,
                retain_graph=True,
                allow_unused=True,
            )
            record["weighted_acf_generator_gradient_norm"] = _norm(
                generator_parameters, acf_gradients
            )
        records.append(record)
        if coefficient > 0 and acf_error is not None:
            return base + coefficient * acf_error
        return base

    model.generator_loss = monitored_generator_loss
    original_g_step = model.optimizer_g.step

    def record_total_gradient(*args: Any, **kwargs: Any) -> Any:
        if records:
            total = 0.0
            for parameter in generator_parameters:
                if parameter.grad is not None:
                    total += float(parameter.grad.detach().double().square().sum())
            records[-1]["total_generator_gradient_norm"] = math.sqrt(total)
        return original_g_step(*args, **kwargs)

    model.optimizer_g.step = record_total_gradient
    return records


def _aggregate_training_acf(records: list[dict[str, Any]], steps_per_epoch: int) -> list[dict[str, Any]]:
    result = []
    for start in range(0, len(records), steps_per_epoch):
        group = records[start:start + steps_per_epoch]
        if not group:
            continue
        def mean(key: str) -> float | None:
            values = [row[key] for row in group if row.get(key) is not None]
            return float(np.mean(values)) if values else None
        result.append({
            "epoch": len(result) + 1,
            "generator_steps": len(group),
            "mean_generated_acf1": mean("acf_estimate"),
            "mean_training_target_acf_error": (
                float(np.mean([abs(row["acf_estimate"] - row["training_target"])
                               for row in group if row.get("acf_estimate") is not None]))
                if any(row.get("acf_estimate") is not None for row in group) else None
            ),
            "mean_acf_loss": mean("acf_loss"),
            "mean_weighted_acf_loss": mean("weighted_acf_loss"),
            "mean_weighted_acf_generator_gradient_norm": mean(
                "weighted_acf_generator_gradient_norm"
            ),
            "mean_total_generator_gradient_norm": mean("total_generator_gradient_norm"),
            "undefined_step_count": sum(row.get("acf_estimate") is None for row in group),
            "mean_pooled_variance_x": mean("pooled_variance_x"),
            "mean_pooled_variance_y": mean("pooled_variance_y"),
            "valid_pair_count_per_step": int(group[0]["pair_count"]),
        })
    return result


def _serialize_validation(report: Any) -> dict[str, Any]:
    return {
        "status": report.status.value,
        "row_count": report.row_count,
        "invalid_row_count": report.invalid_row_count,
        "rules": {key: asdict(value) for key, value in report.rules.items()},
    }


def _run_validation_eval(
    data: dict[str, Any], raw: np.ndarray, repaired: np.ndarray
) -> dict[str, Any]:
    before = evaluate_ohlcv({name: raw.reshape(-1, 5)[:, i]
                             for i, name in enumerate(OHLCV_FIELDS)})
    after = evaluate_ohlcv({name: repaired.reshape(-1, 5)[:, i]
                            for i, name in enumerate(OHLCV_FIELDS)})
    acf_raw = sequence_lag1_acf_numpy(
        close_returns_from_ohlcv_sequences(raw),
        variance_tolerance=VARIANCE_TOLERANCE,
    )
    acf_repaired = sequence_lag1_acf_numpy(
        close_returns_from_ohlcv_sequences(repaired),
        variance_tolerance=VARIANCE_TOLERANCE,
    )
    fidelity = evaluate_phase2_fidelity(
        data["raw_training"], data["raw_validation"], raw, repaired,
        max_lag=5, volatility_window=5, predictive_context=3,
    )
    return {
        "feasibility_before_repair": _serialize_validation(before),
        "feasibility_after_repair": _serialize_validation(after),
        "repair_changed_rows": int(np.count_nonzero(np.any(raw != repaired, axis=(1, 2)))),
        "repair_changed_values": int(np.count_nonzero(raw != repaired)),
        "repair_squared_ohlc_movement": float(np.square(raw[..., :4] - repaired[..., :4]).sum()),
        "acf_raw": _acf_dict(acf_raw),
        "acf_repaired": _acf_dict(acf_repaired),
        "acf_training_target": _acf_dict(data["training_acf"]),
        "acf_validation_target": _acf_dict(data["validation_acf"]),
        "acf_raw_training_target_error": (
            abs(acf_raw.value - data["training_acf"].value)
            if acf_raw.value is not None else None
        ),
        "acf_repaired_training_target_error": (
            abs(acf_repaired.value - data["training_acf"].value)
            if acf_repaired.value is not None else None
        ),
        "acf_raw_validation_target_error": (
            abs(acf_raw.value - data["validation_acf"].value)
            if acf_raw.value is not None else None
        ),
        "acf_repaired_validation_target_error": (
            abs(acf_repaired.value - data["validation_acf"].value)
            if acf_repaired.value is not None else None
        ),
        "fidelity": fidelity,
        "fidelity_reference_note": (
            "The fidelity helper's real_test parameter contains the validation split only; "
            "held-out test rows were never loaded."
        ),
    }


def _save_run(
    run_dir: Path,
    model: torch.nn.Module,
    data: dict[str, Any],
    *,
    seed: int,
    arm: str,
    coefficient: float,
    training_target: float,
    training_records: list[dict[str, Any]],
    validation_curve: list[dict[str, Any]],
    wall_seconds: float,
    cpu_seconds: float,
    baseline_commit: str,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=False)
    raw, repaired, repair_result = _generate_source_units(
        model, data, seed=seed + 90000
    )
    np.save(run_dir / "raw_generated_ohlcv.npy", raw, allow_pickle=False)
    np.save(run_dir / "repaired_generated_ohlcv.npy", repaired, allow_pickle=False)
    checkpoint_path = run_dir / "checkpoint.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_e_state_dict": model.optimizer_e.state_dict(),
        "optimizer_g_state_dict": model.optimizer_g.state_dict(),
        "optimizer_d_state_dict": model.optimizer_d.state_dict(),
        "history": model.history,
        "seed": seed,
        "arm": arm,
        "epochs": model.epochs,
    }, checkpoint_path)
    config = {
        "seed": seed,
        "arm": arm,
        "epochs": model.epochs,
        "sequence_length": SEQUENCE_LENGTH,
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "device": "cpu",
        "torch_threads": TORCH_THREADS,
        "logical_loss_weight": 0.0,
        "temporal_loss": "fixed lag-1 Close-return ACF squared error" if coefficient > 0 else None,
        "temporal_loss_coefficient": coefficient,
        "temporal_loss_training_target": training_target,
        "feature_order": list(RETURN_COLUMNS),
        "source_feature_order": list(OHLCV_COLUMNS),
        "split": data["metadata"],
        "scaler_minimum": data["scaler"].data_min_.tolist(),
        "scaler_maximum": data["scaler"].data_max_.tolist(),
        "baseline_git_commit": baseline_commit,
    }
    _write_json(run_dir / "configuration.json", config)
    training_acf_history = _aggregate_training_acf(
        training_records, 2 * math.ceil(len(data["train_windows"]) / BATCH_SIZE)
    )
    history = {
        "embedding": model.history["embedding"],
        "supervised": model.history["supervised"],
        "joint": model.history["joint"],
        "training_acf_by_epoch": training_acf_history,
        "training_acf_step_records": training_records,
        "validation_curve": validation_curve,
        "runtime": {
            "wall_seconds": wall_seconds,
            "process_cpu_seconds": cpu_seconds,
            "one_core_cpu_utilization_percent": (
                100.0 * cpu_seconds / wall_seconds if wall_seconds > 0 else 0.0
            ),
            "torch_threads": TORCH_THREADS,
            "device": "cpu",
        },
        "checkpoint": {
            "file": checkpoint_path.name,
            "bytes": checkpoint_path.stat().st_size,
            "model_state_tensors": len(model.state_dict()),
        },
    }
    _write_json(run_dir / "training_history.json", history)
    validation = _run_validation_eval(data, raw, repaired)
    _write_json(run_dir / "evaluation.json", validation)
    return {
        "seed": seed,
        "arm": arm,
        "coefficient": coefficient,
        "run_dir": str(run_dir),
        "wall_seconds": wall_seconds,
        "process_cpu_seconds": cpu_seconds,
        "validation_acf1": validation["acf_raw"]["value"],
        "validation_acf1_error": (
            abs(validation["acf_raw"]["value"] - data["validation_acf"].value)
            if validation["acf_raw"]["value"] is not None else None
        ),
        "training_acf1_error": validation["acf_raw_training_target_error"],
        "feasibility_before": validation["feasibility_before_repair"]["invalid_row_count"],
        "feasibility_after": validation["feasibility_after_repair"]["invalid_row_count"],
        "repair_changed_rows": validation["repair_changed_rows"],
        "repair_changed_values": validation["repair_changed_values"],
        "history_file": "training_history.json",
        "checkpoint_file": checkpoint_path.name,
        "generated_raw_file": "raw_generated_ohlcv.npy",
        "generated_repaired_file": "repaired_generated_ohlcv.npy",
        "repair_result_before": repair_result.before.invalid_row_count,
        "repair_result_after": repair_result.after.invalid_row_count,
    }


def _run_parity(
    baseline_class: type,
    output_dir: Path,
    data: dict[str, Any],
    *,
    baseline_commit: str,
) -> dict[str, Any]:
    from timegan import TimeGAN as CurrentTimeGAN

    def equal(a: Any, b: Any) -> bool:
        if isinstance(a, torch.Tensor):
            return torch.equal(a, b)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        if isinstance(a, (tuple, list)):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        if isinstance(a, np.ndarray):
            return np.array_equal(a, b)
        return a == b

    def run(cls: type, seed: int, directory: Path) -> dict[str, Any]:
        _seed_all(seed)
        with contextlib.redirect_stdout(io.StringIO()):
            model = cls(
                module_name="gru", input_features=5, hidden_dim=HIDDEN_DIM,
                num_layers=NUM_LAYERS, epochs=1, batch_size=BATCH_SIZE,
                learning_rate=LEARNING_RATE, device="cpu",
            )
        init_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        init_rng = torch.random.get_rng_state().clone()
        batch_hashes: list[str] = []

        def record_batch(_module: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            batch_hashes.append(hashlib.sha256(
                inputs[0].detach().cpu().contiguous().numpy().tobytes()
            ).hexdigest())

        hook = model.embedder.register_forward_pre_hook(record_batch)
        with contextlib.redirect_stdout(io.StringIO()):
            model.fit(data["train_windows"])
        hook.remove()
        train_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        optimizer_state = {
            name: copy.deepcopy(getattr(model, name).state_dict())
            for name in ("optimizer_e", "optimizer_g", "optimizer_d")
        }
        history = copy.deepcopy(model.history)
        train_rng = torch.random.get_rng_state().clone()
        raw, repaired, _ = _generate_source_units(model, data, seed=seed + 123456)
        directory.mkdir(parents=True, exist_ok=False)
        np.save(directory / "raw_generated_ohlcv.npy", raw, allow_pickle=False)
        np.save(directory / "repaired_generated_ohlcv.npy", repaired, allow_pickle=False)
        _write_json(directory / "configuration.json", {
            "seed": seed,
            "arm": "original_baseline" if cls is baseline_class else "acl_zero_loss",
            "epochs": 1,
            "sequence_length": SEQUENCE_LENGTH,
            "hidden_dim": HIDDEN_DIM,
            "num_layers": NUM_LAYERS,
            "batch_size": BATCH_SIZE,
            "device": "cpu",
            "torch_threads": TORCH_THREADS,
            "logical_loss_weight": 0.0,
            "temporal_loss_weight": 0.0,
            "data_split_and_scaling": data["metadata"],
            "baseline_git_commit": baseline_commit,
        })
        _write_json(directory / "training_history.json", {
            "embedding": history["embedding"],
            "supervised": history["supervised"],
            "joint": history["joint"],
        })
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_e_state_dict": model.optimizer_e.state_dict(),
            "optimizer_g_state_dict": model.optimizer_g.state_dict(),
            "optimizer_d_state_dict": model.optimizer_d.state_dict(),
            "history": model.history,
        }, directory / "checkpoint.pt")
        return {
            "model": model,
            "init_state": init_state,
            "init_rng": init_rng,
            "batch_hashes": batch_hashes,
            "train_state": train_state,
            "optimizer_state": optimizer_state,
            "history": history,
            "train_rng": train_rng,
            "raw": raw,
            "repaired": repaired,
            "directory": directory,
        }

    seed_reports = []
    for seed in SEEDS:
        baseline = run(baseline_class, seed, output_dir / f"seed_{seed}" / "original_baseline")
        acl = run(CurrentTimeGAN, seed, output_dir / f"seed_{seed}" / "acl_zero_loss")
        # Re-run transform from identical RNG state to compare generated output.
        _seed_all(seed + 321000)
        baseline_generated = baseline["model"].transform(tuple(data["validation_windows"].shape))
        _seed_all(seed + 321000)
        acl_generated = acl["model"].transform(tuple(data["validation_windows"].shape))
        row = {
            "seed": seed,
            "initial_parameters_exact": equal(baseline["init_state"], acl["init_state"]),
            "torch_rng_after_initialization_exact": torch.equal(baseline["init_rng"], acl["init_rng"]),
            "forward_batch_order_exact": baseline["batch_hashes"] == acl["batch_hashes"],
            "forward_batch_count": len(baseline["batch_hashes"]),
            "loss_history_exact": equal(baseline["history"], acl["history"]),
            "trained_parameters_exact": equal(baseline["train_state"], acl["train_state"]),
            "optimizer_updates_exact": equal(baseline["optimizer_state"], acl["optimizer_state"]),
            "torch_rng_after_training_exact": torch.equal(baseline["train_rng"], acl["train_rng"]),
            "generated_scaled_outputs_exact": np.array_equal(baseline_generated, acl_generated),
            "generated_max_absolute_difference": float(np.max(np.abs(baseline_generated - acl_generated))),
            "training_loss_history": baseline["history"],
        }
        row["parity_pass"] = all(
            row[key] for key in (
                "initial_parameters_exact", "torch_rng_after_initialization_exact",
                "forward_batch_order_exact", "loss_history_exact",
                "trained_parameters_exact", "optimizer_updates_exact",
                "torch_rng_after_training_exact", "generated_scaled_outputs_exact",
            )
        )
        seed_reports.append(row)
    report = {
        "baseline_commit": baseline_commit,
        "model_configuration": {
            "epochs": 1, "sequence_length": SEQUENCE_LENGTH,
            "hidden_dim": HIDDEN_DIM, "num_layers": NUM_LAYERS,
            "batch_size": BATCH_SIZE, "device": "cpu",
            "recovery_output_activation": "original default sigmoid",
            "logical_loss_weight": 0.0,
            "temporal_loss_weight": 0.0,
        },
        "data_windows_identical": True,
        "seeds": seed_reports,
        "overall_parity_pass": all(row["parity_pass"] for row in seed_reports),
        "note": "Parity uses MinMax-scaled return features fit on training rows only. The original source is loaded from git HEAD in memory; no source file is modified.",
    }
    _write_json(output_dir / "parity_report.json", report)
    return report


def _run_training_arm(
    model_class: type,
    data: dict[str, Any],
    run_dir: Path,
    *,
    seed: int,
    arm: str,
    coefficient: float,
    training_target: float,
    epochs: int,
    baseline_commit: str,
    validation_curve_enabled: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    _seed_all(seed)
    model = model_class(
        module_name="gru", input_features=5, hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS, epochs=epochs, batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE, device="cpu",
    )
    training_records = _attach_acf_objective(
        model, coefficient=coefficient, training_target=training_target
    )
    steps_per_epoch = 2 * math.ceil(len(data["train_windows"]) / BATCH_SIZE)
    curve = _validation_curve_hook(
        model, data, seed=seed, steps_per_epoch=steps_per_epoch,
        enabled=validation_curve_enabled,
    )
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    with contextlib.redirect_stdout(io.StringIO()):
        model.fit(data["train_windows"])
    wall = time.perf_counter() - wall_start
    cpu = time.process_time() - cpu_start
    summary = _save_run(
        run_dir, model, data, seed=seed, arm=arm, coefficient=coefficient,
        training_target=training_target, training_records=training_records,
        validation_curve=curve, wall_seconds=wall, cpu_seconds=cpu,
        baseline_commit=baseline_commit,
    )
    return summary, curve


def run_phase41(csv_path: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    data = _load_train_validation(csv_path)
    baseline_class, baseline_commit, baseline_sha = _load_original_timegan()
    output_dir.mkdir(parents=True, exist_ok=False)
    parity = _run_parity(
        baseline_class, output_dir / "parity", data,
        baseline_commit=baseline_commit,
    )
    if not parity["overall_parity_pass"]:
        raise RuntimeError("Baseline parity failed; stopping before calibration.")

    # Original baseline learning curves establish a common fixed budget.
    duration_runs = []
    duration_curves = {}
    for seed in SEEDS:
        summary, curve = _run_training_arm(
            baseline_class, data,
            output_dir / "training_duration" / f"seed_{seed}" / "original_baseline",
            seed=seed, arm="original_baseline", coefficient=0.0,
            training_target=float(data["training_acf"].value),
            epochs=TRAINING_EPOCHS, baseline_commit=baseline_commit,
            validation_curve_enabled=True,
        )
        duration_runs.append(summary)
        duration_curves[str(seed)] = curve
    _write_json(output_dir / "training_duration_curve.json", duration_curves)

    # Coefficients are calibrated on initial training batches only.
    calibration = _calibrate_coefficients(data)
    _write_json(output_dir / "acf_gradient_calibration.json", calibration)
    coefficient_items = list(calibration["coefficients"].items())

    candidate_runs = []
    for seed in SEEDS:
        for label, coefficient in coefficient_items:
            summary, _ = _run_training_arm(
                ACLTimeGAN, data,
                output_dir / "calibration" / f"seed_{seed}" / label,
                seed=seed, arm=label, coefficient=coefficient,
                training_target=float(data["training_acf"].value),
                epochs=TRAINING_EPOCHS, baseline_commit=baseline_commit,
                validation_curve_enabled=False,
            )
            candidate_runs.append(summary)

    scores: dict[str, list[float]] = {label: [] for label, _ in coefficient_items}
    for row in candidate_runs:
        if row["validation_acf1_error"] is not None:
            scores[row["arm"]].append(float(row["validation_acf1_error"]))
    selection = {
        label: (float(np.mean(values)) if values else None)
        for label, values in scores.items()
    }
    valid = [(score, label, coefficient)
             for (label, coefficient) in coefficient_items
             if (score := selection[label]) is not None]
    selected = min(valid) if valid else (None, None, None)
    selected_coefficient = selected[2]

    epoch10_assessment = {}
    for seed, curve in duration_curves.items():
        acf_errors = [row["absolute_validation_acf_error"] for row in curve]
        dist = [row["close_return_wasserstein_vs_validation"] for row in curve]
        last_values = [value for value in acf_errors[-3:] if value is not None]
        epoch10_assessment[seed] = {
            "epochs_observed": len(curve),
            "epoch_1_validation_acf_error": acf_errors[0] if acf_errors else None,
            "epoch_10_validation_acf_error": acf_errors[-1] if acf_errors else None,
            "best_validation_acf_error": min(acf_errors) if acf_errors else None,
            "best_acf_epoch": (int(np.argmin(acf_errors) + 1) if acf_errors else None),
            "last_three_acf_error_range": (
                float(max(last_values) - min(last_values)) if last_values else None
            ),
            "epoch_10_close_return_wasserstein": dist[-1] if dist else None,
            "close_return_wasserstein_last_three_range": (
                float(max(dist[-3:]) - min(dist[-3:])) if len(dist) >= 3 else None
            ),
            "training_wall_seconds": next(
                row["wall_seconds"] for row in duration_runs if row["seed"] == int(seed)
            ),
        }

    report = {
        "study": "Phase 4.1 baseline parity, training duration, and fixed ACF coefficient calibration",
        "generated_at_local": datetime.now().astimezone().isoformat(),
        "input_csv": str(csv_path.resolve()),
        "split_and_acf_targets": {
            **data["metadata"],
            "training_acf1_target": _acf_dict(data["training_acf"]),
            "validation_acf1_target": _acf_dict(data["validation_acf"]),
        },
        "baseline_reference": {
            "git_commit": baseline_commit,
            "source_sha256": baseline_sha,
            "loaded_in_memory": True,
        },
        "model_configuration": {
            "epochs": TRAINING_EPOCHS,
            "sequence_length": SEQUENCE_LENGTH,
            "hidden_dim": HIDDEN_DIM,
            "num_layers": NUM_LAYERS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "device": "cpu",
            "torch_threads": TORCH_THREADS,
            "paired_seeds": list(SEEDS),
            "recovery_activation": "original sigmoid",
            "scaler": "MinMaxScaler fit on the training return-feature rows only",
            "coefficient_selection": "minimum mean absolute validation ACF1 error across paired seeds; same coefficient for all seeds",
        },
        "parity": parity,
        "training_duration": {
            "fixed_epochs": TRAINING_EPOCHS,
            "assessment_by_seed": epoch10_assessment,
            "total_baseline_wall_seconds": float(sum(row["wall_seconds"] for row in duration_runs)),
            "total_baseline_cpu_seconds": float(sum(row["process_cpu_seconds"] for row in duration_runs)),
            "interpretation": "Ten epochs are a fixed preliminary budget. Learning-curve flattening is reported descriptively; it is not a convergence guarantee.",
        },
        "gradient_calibration": calibration,
        "coefficient_validation_scores": selection,
        "selected_coefficient": selected_coefficient,
        "selected_validation_mean_acf_error": selected[0],
        "baseline_duration_runs": duration_runs,
        "calibration_runs": candidate_runs,
        "evaluation_notes": [
            "No held-out test rows were read or evaluated.",
            "The fidelity helper's real_test parameter contains only validation rows in this experiment.",
            "The ACF term is a fixed statistical regularizer, not a hard rule or adaptive multiplier.",
            "A lag-1 ACF improvement is not by itself evidence of improved overall synthetic fidelity.",
            "Raw and repaired outputs are saved separately; the same repair operator is applied to all arms.",
        ],
        "cpu": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "torch_version": torch.__version__,
            "torch_threads": TORCH_THREADS,
        },
    }
    _write_json(output_dir / "phase41_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "data" / "stock_data.csv")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output_dir or PROJECT_ROOT / "results" / f"phase41_acf_calibration_{stamp}"
    result = run_phase41(args.csv, output)
    print(f"Saved Phase 4.1 report: {(output / 'phase41_report.json').resolve()}")
    print(f"Parity: {result['parity']['overall_parity_pass']}")
    print(f"Selected ACF coefficient: {result['selected_coefficient']}")
    print(f"10-epoch baseline wall seconds: {result['training_duration']['total_baseline_wall_seconds']:.3f}")


if __name__ == "__main__":
    main()
