"""Compare baseline TimeGAN and fixed ACL loss weights on train/validation only.

The study intentionally reads source rows only through the chronological
validation boundary. The held-out test rows are not loaded or evaluated.
Example:
    python scripts/run_phase35_effectiveness_study.py
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
from typing import Mapping

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from acl_tsg.fidelity import evaluate_phase2_fidelity  # noqa: E402
from acl_tsg.logical_loss import OHLCVLogicalLoss  # noqa: E402
from acl_tsg.pipeline import (  # noqa: E402
    _SeedContext,
    _serialize_validation,
    _validate,
    _validation_candidate_score,
)
from acl_tsg.projection import repair_ohlcv  # noqa: E402
from acl_tsg.return_preprocessing import (  # noqa: E402
    OHLCV_COLUMNS,
    RETURN_COLUMNS,
    inverse_generated_sequences,
    ohlcv_to_return_features,
    sample_initial_closes,
)
from timegan import TimeGAN  # noqa: E402


SOURCE_ROWS = 3685
TRAIN_ROWS = 2579
VALIDATION_ROWS = 553
TRAIN_END = TRAIN_ROWS
VALIDATION_END = TRAIN_ROWS + VALIDATION_ROWS
SEQUENCE_LENGTH = 8
EPOCHS = 1
HIDDEN_DIM = 4
NUM_LAYERS = 2
BATCH_SIZE = 128
TORCH_THREADS = 1
PRICE_FLOOR = 1e-12
CVaR_ALPHA = 0.95
VALIDATION_LOGIC_WEIGHT = 1.0


class TrackingLogicalLoss:
    """Keep the latest differentiable loss components for gradient probes."""

    def __init__(self, loss: OHLCVLogicalLoss):
        self.loss = loss
        self.latest: Mapping[str, torch.Tensor] | None = None

    def __call__(self, generated: torch.Tensor) -> Mapping[str, torch.Tensor]:
        self.latest = self.loss.components(generated)
        return self.latest


def _load_train_validation(path: Path) -> tuple[np.ndarray, np.ndarray, StandardScaler, np.ndarray, dict]:
    """Read only the established train+validation row interval."""

    frame = pd.read_csv(path, nrows=VALIDATION_END)
    if len(frame) != VALIDATION_END:
        raise ValueError(
            f"Expected at least {VALIDATION_END} source rows for the established split; "
            f"read {len(frame)}."
        )
    lookup = {str(column).strip().casefold(): column for column in frame.columns}
    missing = [column for column in OHLCV_COLUMNS if column.casefold() not in lookup]
    if missing:
        raise ValueError(f"Source CSV is missing OHLCV columns: {missing}.")
    raw = frame[[lookup[name.casefold()] for name in OHLCV_COLUMNS]].apply(
        pd.to_numeric, errors="raise"
    ).to_numpy(dtype=np.float64)
    features = ohlcv_to_return_features(raw)
    scaler = StandardScaler().fit(features[:TRAIN_END])
    train_scaled = scaler.transform(features[:TRAIN_END]).astype(np.float32)
    validation_scaled = scaler.transform(features[TRAIN_END:VALIDATION_END]).astype(np.float32)
    train_close = raw[:TRAIN_END, 3].copy()
    return train_scaled, validation_scaled, scaler, train_close, {
        "source_rows_known_from_existing_dataset_audit": SOURCE_ROWS,
        "rows_loaded_for_this_study": VALIDATION_END,
        "training_rows": TRAIN_ROWS,
        "validation_rows": VALIDATION_ROWS,
        "held_out_test_rows_loaded": 0,
        "training_only_scaler_fit_rows": TRAIN_ROWS,
        "transformed_feature_order": list(RETURN_COLUMNS),
        "source_feature_order": list(OHLCV_COLUMNS),
        "split": "chronological 70% train / 15% validation / 15% held-out test; test values not read",
    }


def _windows(values: np.ndarray, length: int) -> np.ndarray:
    if len(values) < length:
        raise ValueError(f"At least {length} rows are required to make windows.")
    return np.stack([values[i:i + length] for i in range(len(values) - length + 1)])


def _group_norms(parameters: list[torch.nn.Parameter], gradients, groups: dict[str, list[torch.nn.Parameter]]) -> dict[str, float]:
    gradient_by_parameter = {id(parameter): gradient for parameter, gradient in zip(parameters, gradients)}
    output = {}
    for name, group in groups.items():
        squares = []
        for parameter in group:
            gradient = gradient_by_parameter.get(id(parameter))
            if gradient is not None:
                squares.append(float(gradient.detach().double().square().sum()))
        output[name] = math.sqrt(sum(squares)) if squares else 0.0
    return output


def _safe_gradients(loss: torch.Tensor, parameters: list[torch.nn.Parameter]):
    if not loss.requires_grad:
        return tuple(None for _ in parameters)
    return torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)


def _fidelity_summary(report: dict) -> dict:
    ref_name = "real_test"  # evaluate_phase2_fidelity receives validation as its reference argument.
    level = report["level_distribution_distances"]
    returns = report["return_distribution_distances"]
    volatility = report["rolling_volatility"]["distribution_distances"]
    correlations = report["cross_feature_correlation"]["returns"]["mean_absolute_off_diagonal_difference"]
    autocorrelation = report["autocorrelation"]["returns"]
    diversity = report["temporal_diversity"]["statistics"]
    predictive = report["predictive_utility"]["metrics"]
    return {
        "reference_split": "validation (the fidelity helper names this input real_test internally)",
        "sample_sizes": report["sample_sizes"],
        "level_wasserstein_vs_validation": {
            method: level[method][ref_name]
            for method in ("synthetic_baseline", "synthetic_repaired")
        },
        "return_wasserstein_vs_validation": {
            method: returns[method][ref_name]
            for method in ("synthetic_baseline", "synthetic_repaired")
        },
        "rolling_volatility_wasserstein_vs_validation": {
            method: volatility[method][ref_name]
            for method in ("synthetic_baseline", "synthetic_repaired")
        },
        "return_autocorrelation_lag_1": {
            name: {
                feature: values[feature]["lag_1"]
                for feature in values
            }
            for name, values in autocorrelation.items()
            if name in {ref_name, "synthetic_baseline", "synthetic_repaired"}
        },
        "return_correlation_difference_vs_validation": {
            method: correlations[method][ref_name]
            for method in ("synthetic_baseline", "synthetic_repaired")
        },
        "temporal_diversity": {
            name: diversity[name]
            for name in (ref_name, "synthetic_baseline", "synthetic_repaired")
        },
        "predictive_utility": {
            "trtr_real_training_to_validation": predictive["trtr_real_training"],
            "tstr_synthetic_baseline_to_validation": predictive["tstr_synthetic_baseline"],
            "tstr_synthetic_repaired_to_validation": predictive["tstr_synthetic_repaired"],
            "zero_return_reference": predictive["zero_return_reference"],
        },
        "metrics_are_descriptive_only": True,
    }


def _run_candidate(
    *,
    train_windows: np.ndarray,
    validation_windows: np.ndarray,
    scaler: StandardScaler,
    training_close: np.ndarray,
    real_training: np.ndarray,
    real_validation: np.ndarray,
    seed: int,
    logical_weight: float,
) -> dict:
    monitor = OHLCVLogicalLoss(
        scaler.mean_, scaler.scale_, training_close,
        price_floor=PRICE_FLOOR, seed=seed,
    )
    tracker = TrackingLogicalLoss(monitor) if logical_weight > 0 else None
    with _SeedContext(seed, TORCH_THREADS):
        model = TimeGAN(
            module_name="gru", input_features=5, hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS, epochs=EPOCHS, batch_size=BATCH_SIZE,
            device="cpu", recovery_output_activation="linear",
            logical_loss_fn=tracker, logical_loss_weight=logical_weight,
        )

        # Initial, untrained diagnostic. Restore the RNG so model training has
        # precisely the same random stream as the baseline for this seed.
        rng_before_probe = torch.random.get_rng_state()
        probe_count = min(8, len(training_close))
        probe_z = torch.rand((probe_count, SEQUENCE_LENGTH, 5), dtype=torch.float32)
        initial_anchors = sample_initial_closes(training_close, probe_count, seed=seed)
        model.eval()
        with torch.no_grad():
            initial_xhat = model.recovery(model.supervisor(model.generator(probe_z)))
        initial_components = {
            key: float(value.detach())
            for key, value in monitor.components(initial_xhat, anchors=initial_anchors).items()
        }
        torch.random.set_rng_state(rng_before_probe)

        groups = {
            "generator": list(model.generator.parameters()),
            "supervisor": list(model.supervisor.parameters()),
            "recovery": list(model.recovery.parameters()),
        }
        parameters = groups["generator"] + groups["supervisor"] + groups["recovery"]
        original_loss = model.generator_loss
        gradient_steps: list[dict] = []

        def instrumented_generator_loss(*args, logical_loss=None, logical_weight=0.0):
            baseline_loss = original_loss(*args)
            baseline_gradients = _safe_gradients(baseline_loss, parameters)
            base_norms = _group_norms(parameters, baseline_gradients, groups)
            logical_norms = {name: 0.0 for name in groups}
            component_values = {}
            weighted_logic = None
            if logical_loss is not None and logical_weight > 0.0:
                weighted_logic = logical_weight * logical_loss
                logic_gradients = _safe_gradients(weighted_logic, parameters)
                logical_norms = _group_norms(parameters, logic_gradients, groups)
                if tracker is not None and tracker.latest is not None:
                    component_values = {
                        key: float(value.detach())
                        for key, value in tracker.latest.items()
                    }
            record = {
                "baseline_generator_loss": float(baseline_loss.detach()),
                "weighted_logical_loss": float(weighted_logic.detach()) if weighted_logic is not None else 0.0,
                "logical_components": component_values,
                "baseline_gradient_norms": base_norms,
                "weighted_logical_gradient_norms": logical_norms,
                "logical_to_baseline_gradient_norm_ratio": {
                    name: (logical_norms[name] / base_norms[name] if base_norms[name] > 0 else None)
                    for name in groups
                },
                "gradients_finite": all(
                    math.isfinite(value)
                    for value in (*base_norms.values(), *logical_norms.values())
                ),
            }
            gradient_steps.append(record)
            return baseline_loss + weighted_logic if weighted_logic is not None else baseline_loss

        model.generator_loss = instrumented_generator_loss
        train_wall_started = time.perf_counter()
        train_cpu_started = time.process_time()
        model.fit(train_windows)
        training_wall_seconds = time.perf_counter() - train_wall_started
        training_cpu_seconds = time.process_time() - train_cpu_started

        generated_scaled = np.asarray(model.transform(validation_windows.shape), dtype=np.float64)

    anchors = sample_initial_closes(training_close, len(generated_scaled), seed=seed)
    raw_generated = inverse_generated_sequences(generated_scaled, scaler, anchors)
    before = _validate(raw_generated, price_floor=PRICE_FLOOR, cvar_alpha=CVaR_ALPHA)
    repair = repair_ohlcv(raw_generated, price_floor=PRICE_FLOOR, cvar_alpha=CVaR_ALPHA)
    repaired = repair.repaired_data
    after = _validate(repaired, price_floor=PRICE_FLOOR, cvar_alpha=CVaR_ALPHA)

    selection_score = _validation_candidate_score(
        generated_scaled, validation_windows, scaler, training_close, (),
        seed=seed, price_floor=PRICE_FLOOR, cvar_alpha=CVaR_ALPHA,
        validation_logic_weight=VALIDATION_LOGIC_WEIGHT,
    )
    fidelity = evaluate_phase2_fidelity(
        real_training, real_validation, raw_generated, repaired,
        max_lag=5, volatility_window=5, predictive_context=3,
    )

    positive_components = (
        model.history["joint"][0].get("logical_components", {})
        if model.history["joint"] else {}
    )
    active_steps = sum(
        1 for record in gradient_steps
        if any(value > 0.0 for key, value in record["logical_components"].items() if key != "total")
    )
    logical_step_norms = [
        record["weighted_logical_gradient_norms"] for record in gradient_steps
    ]
    gradient_summary = {
        "generator_mean_weighted_logic_norm": float(np.mean([row["generator"] for row in logical_step_norms])) if logical_step_norms else 0.0,
        "supervisor_mean_weighted_logic_norm": float(np.mean([row["supervisor"] for row in logical_step_norms])) if logical_step_norms else 0.0,
        "recovery_mean_weighted_logic_norm": float(np.mean([row["recovery"] for row in logical_step_norms])) if logical_step_norms else 0.0,
        "generator_mean_baseline_norm": float(np.mean([row["baseline_gradient_norms"]["generator"] for row in gradient_steps])) if gradient_steps else 0.0,
        "supervisor_mean_baseline_norm": float(np.mean([row["baseline_gradient_norms"]["supervisor"] for row in gradient_steps])) if gradient_steps else 0.0,
        "recovery_mean_baseline_norm": float(np.mean([row["baseline_gradient_norms"]["recovery"] for row in gradient_steps])) if gradient_steps else 0.0,
        "steps_with_positive_logical_component": int(active_steps),
        "gradient_step_count": len(gradient_steps),
        "all_gradient_norms_finite": all(row["gradients_finite"] for row in gradient_steps),
    }
    return {
        "seed": seed,
        "logical_loss_weight": logical_weight,
        "method": "baseline TimeGAN" if logical_weight == 0 else "fixed-weight ACL-TSG",
        "initial_untrained_components_diagnostic": initial_components,
        "training": {
            "joint_loss_history": model.history["joint"],
            "logical_components_epoch_mean": positive_components,
            "gradient_summary": gradient_summary,
            "gradient_steps": gradient_steps,
            "wall_seconds": float(training_wall_seconds),
            "process_cpu_seconds": float(training_cpu_seconds),
            "one_core_cpu_utilization_percent": (
                float(100 * training_cpu_seconds / training_wall_seconds)
                if training_wall_seconds > 0 else 0.0
            ),
            "torch_device": "cpu",
            "torch_threads": TORCH_THREADS,
            "training_stable": (
                all(math.isfinite(float(value)) for item in model.history["joint"]
                    for key, value in item.items() if key != "logical_components")
                and gradient_summary["all_gradient_norms_finite"]
            ),
        },
        "validation": {
            "candidate_score": selection_score,
            "feasibility_before_repair": _serialize_validation(before),
            "feasibility_after_repair": _serialize_validation(after),
            "repair_changed_rows": repair.corrected_row_count,
            "repair_changed_values": int(sum(repair.corrected_value_counts.values())),
            "repair_changed_values_by_feature": dict(repair.corrected_value_counts),
            "fidelity": _fidelity_summary(fidelity),
            "fidelity_limitation": "Validation metrics are descriptive; no held-out test metrics or claims are included.",
        },
    }


def run_study(input_csv: Path, output_dir: Path, seeds: tuple[int, ...], weights: tuple[float, ...]) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing study results: {output_dir}")
    train_scaled, validation_scaled, scaler, training_close, split_metadata = _load_train_validation(input_csv)
    train_windows = _windows(train_scaled, SEQUENCE_LENGTH)
    validation_windows = _windows(validation_scaled, SEQUENCE_LENGTH)
    raw_trainval = pd.read_csv(input_csv, nrows=VALIDATION_END)
    lookup = {str(column).strip().casefold(): column for column in raw_trainval.columns}
    real = raw_trainval[[lookup[name.casefold()] for name in OHLCV_COLUMNS]].apply(
        pd.to_numeric, errors="raise"
    ).to_numpy(dtype=np.float64)
    real_training, real_validation = real[:TRAIN_END], real[TRAIN_END:VALIDATION_END]

    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    results = []
    for seed in seeds:
        for weight in weights:
            print(f"Running seed={seed}, logical_weight={weight:g}")
            results.append(_run_candidate(
                train_windows=train_windows,
                validation_windows=validation_windows,
                scaler=scaler,
                training_close=training_close,
                real_training=real_training,
                real_validation=real_validation,
                seed=seed,
                logical_weight=weight,
            ))
    total_wall = time.perf_counter() - started_wall
    total_cpu = time.process_time() - started_cpu

    selection_by_seed = {}
    for seed in seeds:
        candidates = [row for row in results if row["seed"] == seed]
        selection_by_seed[str(seed)] = min(
            candidates,
            key=lambda row: (row["validation"]["candidate_score"]["validation_score"], row["logical_loss_weight"]),
        )["logical_loss_weight"]

    report = {
        "study": "Phase 3.5 logical-loss training effectiveness",
        "generated_at_local": datetime.now().astimezone().isoformat(),
        "input_csv": str(input_csv.resolve()),
        "split": split_metadata,
        "training_configuration": {
            "seeds": list(seeds),
            "logical_loss_weights": list(weights),
            "sequence_length": SEQUENCE_LENGTH,
            "epochs": EPOCHS,
            "hidden_dim": HIDDEN_DIM,
            "num_layers": NUM_LAYERS,
            "batch_size": BATCH_SIZE,
            "device": "cpu",
            "torch_threads": TORCH_THREADS,
            "price_floor": PRICE_FLOOR,
            "validation_logic_weight": VALIDATION_LOGIC_WEIGHT,
            "soft_rules": [],
            "data_corrupted": False,
        },
        "weight_selection_by_seed_using_validation_only": selection_by_seed,
        "resource_usage": {
            "total_wall_seconds": float(total_wall),
            "total_process_cpu_seconds": float(total_cpu),
            "aggregate_one_core_cpu_utilization_percent": (
                float(100 * total_cpu / total_wall) if total_wall > 0 else 0.0
            ),
            "device": "CPU",
            "torch_threads": TORCH_THREADS,
            "peak_rss_measured": False,
        },
        "limitations": [
            "This is a one-epoch, small CPU study with three fixed seeds and one dataset.",
            "Validation fidelity is used for comparison and candidate scoring; the held-out test values were not loaded.",
            "The validation score combines standardized per-feature mean/standard-deviation discrepancy and mean normalized rule violations; it is a selection diagnostic, not a universal fidelity metric.",
            "Predictive utility is the existing fixed Ridge benchmark, not a comprehensive utility study.",
            "A zero logical gradient on naturally feasible batches means the penalty provides no update on those batches; it does not show improved fidelity.",
            "No adaptive weighting or multiplier update is implemented.",
        ],
        "runs": results,
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)
    (output_dir / "phase35_effectiveness_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Phase 3.5 Training Effectiveness Study",
        "",
        f"- Seeds: {', '.join(map(str, seeds))}",
        f"- Fixed logical weights: {', '.join(f'{value:g}' for value in weights)}",
        f"- Data split: {TRAIN_ROWS} training rows; {VALIDATION_ROWS} validation rows; test rows not loaded.",
        f"- CPU: {total_wall:.3f}s wall, {total_cpu:.3f}s process CPU, {TORCH_THREADS} Torch thread(s).",
        "- No artificial corruption was applied.",
        "",
        "| Seed | Weight | Train G loss | Logical components (order/floor/volume/soft) | Active steps | G logical/base grad | Validation score | Raw→repaired violations | Train seconds |",
        "|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for run in results:
        training = run["training"]
        validation = run["validation"]
        comps = training["logical_components_epoch_mean"]
        comp_text = ", ".join(f"{comps.get(key, 0.0):.6g}" for key in ("order", "price_floor", "volume", "soft_rules"))
        gradients = training["gradient_summary"]
        logical_g = gradients["generator_mean_weighted_logic_norm"]
        baseline_g = gradients["generator_mean_baseline_norm"]
        ratio = logical_g / baseline_g if baseline_g > 0 else 0.0
        before = validation["feasibility_before_repair"]["total_rule_violations"]
        after = validation["feasibility_after_repair"]["total_rule_violations"]
        lines.append(
            f"| {run['seed']} | {run['logical_loss_weight']:g} | "
            f"{training['joint_loss_history'][0]['generator']:.6g} | {comp_text} | "
            f"{gradients['steps_with_positive_logical_component']}/{gradients['gradient_step_count']} | "
            f"{ratio:.6g} | {validation['candidate_score']['validation_score']:.8g} | "
            f"{before} → {after} | {training['wall_seconds']:.3f} |"
        )
    lines.extend((
        "",
        "Validation fidelity details, per-step gradient records, and every loss component are in `phase35_effectiveness_report.json`.",
        "",
        "Statistical or temporal improvement is not claimed from this preliminary study.",
    ))
    (output_dir / "phase35_effectiveness_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=PROJECT_ROOT / "data" / "stock_data.csv")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seeds", default="17,42,73")
    parser.add_argument("--weights", default="0,0.01,0.1,1")
    args = parser.parse_args()
    seeds = tuple(int(value.strip()) for value in args.seeds.split(",") if value.strip())
    weights = tuple(float(value.strip()) for value in args.weights.split(",") if value.strip())
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide unique fixed random seeds.")
    if not weights or len(set(weights)) != len(weights) or any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Provide unique finite nonnegative logical weights.")
    if 0.0 not in weights:
        raise ValueError("The comparison must include baseline weight 0.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = args.output_dir or PROJECT_ROOT / "results" / f"phase35_effectiveness_{stamp}"
    report = run_study(args.input_csv, output_dir, seeds, weights)
    print(f"Saved report: {output_dir.resolve() / 'phase35_effectiveness_report.json'}")
    print(f"Runs: {len(report['runs'])}; total wall: {report['resource_usage']['total_wall_seconds']:.3f}s")
    for seed, weight in report["weight_selection_by_seed_using_validation_only"].items():
        print(f"Validation-selected weight for seed {seed}: {weight:g}")


if __name__ == "__main__":
    main()
