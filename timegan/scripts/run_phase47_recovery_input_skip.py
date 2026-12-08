"""Run the paired Phase 4.7 Recovery input-skip experiment.

The baseline is checked against saved Phase 4.3 outputs before any intervention
run starts. Only chronological training and validation rows are loaded.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from acl_tsg.projection import repair_ohlcv
from acl_tsg.rules import evaluate_ohlcv
from acl_tsg.training_diagnostics import (
    StageDiversityObserver,
    _representation_metrics,
    _rng_snapshot,
    within_sequence_diversity,
)
from scripts.run_phase41_acf_calibration import (
    BATCH_SIZE,
    HIDDEN_DIM,
    LEARNING_RATE,
    NUM_LAYERS,
    SEQUENCE_LENGTH,
    TORCH_THREADS,
    TRAINING_EPOCHS,
    _load_train_validation,
    _seed_all,
)
from scripts.run_phase45_joint_objective_ablation import (
    DEFAULT_PARITY_REFERENCE,
    _assert_saved_baseline_parity,
    _json_default,
    _metric_digest,
    _sha256_json,
    _tree_equal,
    _write_json,
)
from timegan import TimeGAN


SEEDS = (17, 42, 73)
SAMPLE_COUNT = 546
PRICE_FLOOR = 1e-12
VARIANTS = ("baseline", "recovery_input_skip")


def _write_csv(path: Path, sequences: np.ndarray) -> None:
    import pandas as pd

    values = np.asarray(sequences, dtype=np.float64).reshape(-1, 5)
    frame = pd.DataFrame(values, columns=("Open", "High", "Low", "Close", "Volume"))
    frame.insert(0, "Sequence", np.repeat(np.arange(len(sequences)), sequences.shape[1]))
    frame.insert(1, "TimeStep", np.tile(np.arange(sequences.shape[1]), len(sequences)))
    frame.to_csv(path, index=False)


def _primary_recovery_metrics(scaled_sequences: np.ndarray) -> dict[str, Any]:
    samples = np.asarray(scaled_sequences, dtype=np.float64)
    if samples.ndim != 3 or samples.shape[1:] != (SEQUENCE_LENGTH, 5):
        raise ValueError("Expected generated scaled samples shaped (N, 8, 5).")
    covariance_traces = []
    for time_index in range(samples.shape[1]):
        covariance = np.cov(samples[:, time_index, :], rowvar=False, ddof=1)
        covariance_traces.append(float(np.trace(covariance)))
    representation = _representation_metrics(samples)
    return {
        "mean_per_time_covariance_trace": float(np.mean(covariance_traces)),
        "covariance_trace_by_time": covariance_traces,
        "flattened_sequence_covariance_effective_rank": representation[
            "sequence_covariance_effective_rank"
        ],
        "mean_position_variance_by_feature": representation[
            "mean_variance_by_time_position"
        ],
        "sequence_count": int(len(samples)),
        "feature_count": int(samples.shape[-1]),
    }


def _direct_recovery_gain(
    model: TimeGAN,
    data: dict[str, Any],
    noise_bank: np.ndarray,
    *,
    seed: int,
) -> dict[str, Any]:
    """Measure direct Recovery sensitivity without advancing global RNG state."""
    local_rng = np.random.default_rng(seed + 4747)
    perturbation_inputs: dict[str, torch.Tensor] = {}
    z = torch.as_tensor(noise_bank, dtype=torch.float32, device=model.device)
    with torch.no_grad():
        generated_state = model.supervisor(model.generator(z))
        training_tensor = torch.as_tensor(
            data["train_windows"][:len(noise_bank)],
            dtype=torch.float32,
            device=model.device,
        )
        training_state = model.embedder(training_tensor)
    perturbation_inputs["generated_supervisor_state"] = generated_state.detach()
    perturbation_inputs["training_embedder_state"] = training_state.detach()

    result: dict[str, Any] = {"perturbation_sigma": 0.01, "sources": {}}
    was_training = model.training
    model.eval()
    try:
        for source, inputs in perturbation_inputs.items():
            epsilon_array = local_rng.normal(0.0, 0.01, size=tuple(inputs.shape)).astype(np.float32)
            epsilon = torch.from_numpy(epsilon_array).to(model.device)
            with torch.no_grad():
                hidden, _ = model.recovery.rnn(inputs)
                perturbed_hidden, _ = model.recovery.rnn(inputs + epsilon)
                projected = model.recovery(inputs)
                perturbed_projected = model.recovery(inputs + epsilon)
            input_rms = float(torch.sqrt(torch.mean(epsilon.square())).item())
            recurrent_delta = float(torch.sqrt(torch.mean((perturbed_hidden - hidden).square())).item())
            projected_delta = float(torch.sqrt(torch.mean((perturbed_projected - projected).square())).item())
            result["sources"][source] = {
                "input_rms_perturbation": input_rms,
                "recovery_recurrent_output_rms_change": recurrent_delta,
                "recovery_recurrent_finite_difference_gain": recurrent_delta / input_rms,
                "recovery_projected_output_rms_change": projected_delta,
                "recovery_projected_finite_difference_gain": projected_delta / input_rms,
            }
    finally:
        model.train(was_training)
    return result


def _repair_metrics(
    raw: np.ndarray,
    observer: StageDiversityObserver,
    output_dir: Path,
    *,
    variant: str,
    seed: int,
) -> dict[str, Any]:
    repaired = repair_ohlcv(raw, price_floor=PRICE_FLOOR)
    repaired_path = output_dir / "samples" / f"joint_epoch_0010_bank_A_repaired_ohlcv.npy"
    np.save(repaired_path, repaired.repaired_data)
    csv_path = output_dir / "samples" / "joint_epoch_0010_bank_A_repaired_ohlcv.csv"
    _write_csv(csv_path, repaired.repaired_data)

    feature_mean = observer._reference["feature_mean"]
    feature_scale = observer._reference["feature_scale"]
    within = within_sequence_diversity(
        repaired.repaired_data,
        observer._reference["training_close_return_std"],
        training_feature_mean=feature_mean,
        training_feature_scale=feature_scale,
    )
    fidelity = observer._validation_fidelity_metrics(repaired.repaired_data)
    return {
        "raw_validation": {
            "status": repaired.before.status.value,
            "row_count": repaired.before.row_count,
            "invalid_row_count": repaired.before.invalid_row_count,
            "total_rule_violations": int(sum(item.violation_count for item in repaired.before.rules.values())),
            "per_rule_violations": {
                name: int(item.violation_count) for name, item in repaired.before.rules.items()
            },
        },
        "repaired_validation": {
            "status": repaired.after.status.value,
            "row_count": repaired.after.row_count,
            "invalid_row_count": repaired.after.invalid_row_count,
            "total_rule_violations": int(sum(item.violation_count for item in repaired.after.rules.values())),
            "per_rule_violations": {
                name: int(item.violation_count) for name, item in repaired.after.rules.items()
            },
        },
        "repair_movement": {
            "changed_rows": int(repaired.corrected_row_count),
            "changed_values": int(sum(repaired.corrected_value_counts.values())),
            "changed_values_by_feature": dict(repaired.corrected_value_counts),
            "mean_absolute_movement_by_feature": np.mean(
                np.abs(repaired.repaired_data - repaired.raw_data), axis=(0, 1)
            ).tolist(),
            "output_npy": str(repaired_path.resolve()),
            "output_csv": str(csv_path.resolve()),
        },
        "post_repair_metrics": {
            "within_sequence": within,
            "validation_fidelity": fidelity,
        },
    }


def _new_run(
    *,
    variant: str,
    seed: int,
    data: dict[str, Any],
    output_dir: Path,
    epochs: int,
) -> tuple[TimeGAN, StageDiversityObserver, dict[str, Any]]:
    _seed_all(seed)
    model = TimeGAN(
        module_name="gru",
        input_features=5,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        device="cpu",
        recovery_output_activation="sigmoid",
        logical_loss_weight=0.0,
        recovery_input_skip=(variant == "recovery_input_skip"),
    )
    after_model_rng = _rng_snapshot()
    run_dir = output_dir / variant / f"seed_{seed}"
    observer = StageDiversityObserver(
        run_dir,
        scaler=data["scaler"],
        training_close=data["training_close"],
        training_raw=data["raw_training"],
        validation_raw=data["raw_validation"],
        training_windows=data["train_windows"],
        seed=seed,
        epochs=epochs,
        sample_count=SAMPLE_COUNT,
        sequence_length=SEQUENCE_LENGTH,
    )
    after_observer_rng = _rng_snapshot()
    if not _tree_equal(after_model_rng, after_observer_rng):
        raise RuntimeError("Diagnostic observer changed global RNG state before fitting.")

    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    model.fit(data["train_windows"], diagnostic_observer=observer)
    wall_seconds = time.perf_counter() - wall_start
    cpu_seconds = time.process_time() - cpu_start
    observer.write_training_diagnostics(model)
    post_fit_rng = _rng_snapshot()
    torch.save(after_model_rng, run_dir / "post_model_initialization_rng_state.pt")
    torch.save(post_fit_rng, run_dir / "post_training_rng_state.pt")
    training_windows_hash = hashlib.sha256(
        np.ascontiguousarray(data["train_windows"]).tobytes()
    ).hexdigest()
    record = {
        "variant": variant,
        "seed": seed,
        "wall_seconds": wall_seconds,
        "process_cpu_seconds": cpu_seconds,
        "checkpoint_names": observer.snapshot_names,
        "training_history": model.history,
        "legacy_joint_losses": model.losses,
        "batch_order_hash_sha256": _sha256_json(observer.batch_order_records),
        "batch_order_record_count": len(observer.batch_order_records),
        "diagnostic_noise_sha256": {
            name: hashlib.sha256(value.tobytes()).hexdigest()
            for name, value in observer.noise_banks.items()
        },
        "training_windows_sha256": training_windows_hash,
        "held_out_test_rows_read": 0,
    }
    _write_json(run_dir / "run_metadata.json", record)
    return model, observer, record


def _checkpoint_state(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def _initial_shared_state_check(
    baseline_observer: StageDiversityObserver,
    intervention_observer: StageDiversityObserver,
    baseline_rng_path: Path,
    intervention_rng_path: Path,
    seed: int,
) -> dict[str, Any]:
    base_path = baseline_observer.output_dir / "checkpoints" / "initial_untrained.pt"
    skip_path = intervention_observer.output_dir / "checkpoints" / "initial_untrained.pt"
    base = _checkpoint_state(base_path)
    skip = _checkpoint_state(skip_path)
    base_state = base["model_state_dict"]
    skip_state = skip["model_state_dict"]
    shared = set(base_state).intersection(skip_state)
    required = set(base_state)
    shared_state_equal = required.issubset(skip_state) and all(
        _tree_equal(base_state[name], skip_state[name]) for name in required
    )
    base_rng = torch.load(baseline_rng_path, map_location="cpu", weights_only=False)
    skip_rng = torch.load(intervention_rng_path, map_location="cpu", weights_only=False)
    rng_equal = _tree_equal(base_rng, skip_rng)
    skip_zero = bool(torch.count_nonzero(skip_state["recovery.input_skip"]).item() == 0)
    check = {
        "seed": seed,
        "all_baseline_state_keys_present_and_equal": bool(shared_state_equal),
        "initial_rng_state_equal": bool(rng_equal),
        "skip_parameter_zero": skip_zero,
        "pass": bool(shared_state_equal and rng_equal and skip_zero),
    }
    if not check["pass"]:
        raise RuntimeError(f"Zero-skip initialization parity failed for seed {seed}: {check}")
    return check


def _zero_skip_preflight(seed: int) -> dict[str, Any]:
    """Prove exact initial parity before fitting an intervention model."""
    _seed_all(seed)
    baseline = TimeGAN(
        module_name="gru", input_features=5, hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS, epochs=TRAINING_EPOCHS,
        batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, device="cpu",
        recovery_output_activation="sigmoid", logical_loss_weight=0.0,
        recovery_input_skip=False,
    )
    baseline_rng = _rng_snapshot()

    _seed_all(seed)
    intervention = TimeGAN(
        module_name="gru", input_features=5, hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS, epochs=TRAINING_EPOCHS,
        batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, device="cpu",
        recovery_output_activation="sigmoid", logical_loss_weight=0.0,
        recovery_input_skip=True,
    )
    intervention_rng = _rng_snapshot()
    baseline_state = baseline.state_dict()
    intervention_state = intervention.state_dict()
    shared_state_equal = set(baseline_state).issubset(intervention_state) and all(
        _tree_equal(value, intervention_state[name])
        for name, value in baseline_state.items()
    )
    fixed_z = torch.linspace(0.0, 1.0, steps=2 * SEQUENCE_LENGTH * 5).reshape(
        2, SEQUENCE_LENGTH, 5
    )
    baseline.eval()
    intervention.eval()
    with torch.no_grad():
        baseline_output = baseline.recovery(
            baseline.supervisor(baseline.generator(fixed_z))
        )
        intervention_output = intervention.recovery(
            intervention.supervisor(intervention.generator(fixed_z))
        )
    check = {
        "seed": seed,
        "shared_initial_parameters_equal": bool(shared_state_equal),
        "initial_global_rng_equal": _tree_equal(baseline_rng, intervention_rng),
        "skip_parameter_zero": bool(torch.count_nonzero(intervention.recovery.input_skip).item() == 0),
        "fixed_input_output_bitwise_equal": torch.equal(baseline_output, intervention_output),
    }
    check["pass"] = all(value for key, value in check.items() if key != "seed")
    if not check["pass"]:
        raise RuntimeError(f"Zero-skip preflight failed for seed {seed}: {check}")
    del baseline, intervention
    return check


def _paired_input_checks(
    baseline_record: dict[str, Any],
    intervention_record: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    checks = {
        "seed": seed,
        "same_training_window_hash": baseline_record["training_windows_sha256"]
        == intervention_record["training_windows_sha256"],
        "same_batch_order_hash": baseline_record["batch_order_hash_sha256"]
        == intervention_record["batch_order_hash_sha256"],
        "same_batch_record_count": baseline_record["batch_order_record_count"]
        == intervention_record["batch_order_record_count"],
        "same_fixed_noise_hashes": baseline_record["diagnostic_noise_sha256"]
        == intervention_record["diagnostic_noise_sha256"],
    }
    checks["pass"] = all(value for key, value in checks.items() if key != "seed")
    if not checks["pass"]:
        raise RuntimeError(f"Matched input/control check failed for seed {seed}: {checks}")
    return checks


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _aggregate_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    aggregate: dict[str, Any] = {}
    for variant in VARIANTS:
        selected = [item for item in records if item["variant"] == variant]
        runs = [item["final_metrics"] for item in selected]
        raw_a = [item["bank_A"] for item in runs]
        def summarize(values):
            valid = [float(value) for value in values if _numeric(value) is not None]
            return {
                "values_by_seed": [float(v) if _numeric(v) is not None else None for v in values],
                "mean": float(statistics.mean(valid)) if valid else None,
                "sample_sd": float(statistics.stdev(valid)) if len(valid) > 1 else (0.0 if valid else None),
            }

        acf_lags = {}
        for lag in range(1, 6):
            values = []
            for m in raw_a:
                acf = m["acf_lags_1_to_5"]
                if isinstance(acf, dict):
                    item = acf.get(str(lag), acf.get(f"lag_{lag}"))
                    values.append(item.get("value") if isinstance(item, dict) else item)
                elif isinstance(acf, list) and len(acf) >= lag:
                    item = acf[lag - 1]
                    values.append(item.get("value") if isinstance(item, dict) else item)
                else:
                    values.append(None)
            acf_lags[str(lag)] = summarize(values)

        recovery_gain = [
            item["recovery_perturbation_gain"]["sources"]["generated_supervisor_state"][
                "recovery_projected_finite_difference_gain"
            ]
            for item in selected
        ]
        aggregate[variant] = {
            "sample_count": len(selected),
            "recovery_output_mean_per_time_covariance_trace": summarize([
                item["primary_recovery_metrics"]["mean_per_time_covariance_trace"]
                for item in selected
            ]),
            "recovery_output_flattened_effective_rank": summarize([
                item["primary_recovery_metrics"]["flattened_sequence_covariance_effective_rank"].get("value")
                for item in selected
            ]),
            "close_return_std": summarize([
                m["close_return_std"].get("mean") if isinstance(m["close_return_std"], dict)
                else m["close_return_std"] for m in raw_a
            ]),
            "close_return_std_ratio_to_training": summarize([
                m["close_return_std_ratio_to_training"].get("mean")
                if isinstance(m["close_return_std_ratio_to_training"], dict)
                else m["close_return_std_ratio_to_training"] for m in raw_a
            ]),
            "close_return_wasserstein_vs_validation": summarize([
                m["close_return_wasserstein_vs_validation"] for m in raw_a
            ]),
            "tstr_mean_feature_rmse": summarize([
                m["tstr_predictive_utility_validation"].get("mean_feature_rmse")
                for m in raw_a
            ]),
            "cross_feature_correlation_mean_absolute_difference": summarize([
                m["cross_feature_return_correlation_difference"].get(
                    "mean_absolute_off_diagonal_difference"
                ) if isinstance(m["cross_feature_return_correlation_difference"], dict)
                else m["cross_feature_return_correlation_difference"] for m in raw_a
            ]),
            "raw_rule_violations": summarize([
                m["raw_feasibility"]["total_rule_violations"] for m in raw_a
            ]),
            "post_repair_rule_violations": summarize([
                item["repair"]["repaired_validation"]["total_rule_violations"]
                for item in selected
            ]),
            "recovery_projected_perturbation_gain": summarize(recovery_gain),
            "wall_seconds": summarize([item["wall_seconds"] for item in selected]),
            "acf_lags_1_to_5": acf_lags,
        }
    deltas: dict[str, Any] = {}
    metric_fields = (
        "recovery_output_mean_per_time_covariance_trace",
        "recovery_output_flattened_effective_rank",
        "close_return_std",
        "close_return_std_ratio_to_training",
        "close_return_wasserstein_vs_validation",
        "tstr_mean_feature_rmse",
        "cross_feature_correlation_mean_absolute_difference",
        "raw_rule_violations",
        "recovery_projected_perturbation_gain",
        "wall_seconds",
    )
    for field in metric_fields:
        b = aggregate["baseline"][field]["values_by_seed"]
        i = aggregate["recovery_input_skip"][field]["values_by_seed"]
        paired = [
            (float(iv) - float(bv)) if iv is not None and bv is not None else None
            for bv, iv in zip(b, i)
        ]
        finite = [x for x in paired if x is not None]
        deltas[field] = {
            "paired_differences_by_seed": paired,
            "mean_paired_difference": float(statistics.mean(finite)) if finite else None,
        }
    aggregate["paired_intervention_minus_baseline"] = deltas
    return aggregate


def _markdown(report: dict[str, Any]) -> str:
    cfg = report["configuration"]
    lines = [
        "# Phase 4.7 — Final Recovery Input-Skip Experiment",
        "",
        f"Status: **{report['status']}**. This is a three-seed CPU experiment with a fixed ten-epoch-per-stage training budget.",
        "",
        "## Controls and parity gates",
        "",
        f"- Rows read: {cfg['rows_read']} total: {cfg['training_rows']} training and {cfg['validation_rows']} validation. Held-out test rows read: **0**.",
        f"- Seeds {cfg['seeds']}; sequence length {cfg['sequence_length']}; hidden dimension {cfg['hidden_dim']}; layers {cfg['num_layers']}; batch size {cfg['batch_size']}; epochs per stage {cfg['epochs_per_stage']}; CPU threads {cfg['torch_threads']}.",
        "- MinMaxScaler fitted on training return features only. Fixed noise and batch-order hashes were checked across paired arms.",
        f"- Baseline-to-Phase-4.3 exact parity: **{'PASS' if report['baseline_parity']['all_passed'] else 'FAIL'}**.",
        f"- Zero-skip initial state/RNG parity: **{'PASS' if all(x['pass'] for x in report['zero_skip_initialization_checks']) else 'FAIL'}**.",
        f"- Zero-skip preflight before intervention fitting: **{'PASS' if all(x['pass'] for x in report['zero_skip_preflight_checks']) else 'FAIL'}**.",
        f"- Matched data/batches/diagnostic banks: **{'PASS' if all(x['pass'] for x in report['paired_input_checks']) else 'FAIL'}**.",
        "",
        "## Per-seed final metrics (bank A)",
        "",
        "Raw output statistics are before deterministic feasibility repair. Repair is applied identically to both arms and reported separately.",
        "",
        "| Seed | Arm | Recovery covariance trace | Recovery flat rank | Close-return SD ratio | Close-return W1 | Corr. diff. | TSTR mean RMSE | Raw rule violations | Post-repair violations | Projected Recovery gain | Runtime (s) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["per_seed_results"]:
        m = item["final_metrics"]["bank_A"]
        for variant in VARIANTS:
            if variant != item["variant"]:
                continue
        rank = item["primary_recovery_metrics"]["flattened_sequence_covariance_effective_rank"].get("value")
        gain = item["recovery_perturbation_gain"]["sources"]["generated_supervisor_state"]["recovery_projected_finite_difference_gain"]
        lines.append(
            f"| {item['seed']} | {item['variant']} | {item['primary_recovery_metrics']['mean_per_time_covariance_trace']:.7g} | "
            f"{rank if rank is not None else 'UNDEFINED'} | {m['close_return_std_ratio_to_training'].get('mean')} | "
            f"{m['close_return_wasserstein_vs_validation']:.7g} | "
            f"{m['cross_feature_return_correlation_difference'].get('mean_absolute_off_diagonal_difference')} | "
            f"{m['tstr_predictive_utility_validation'].get('mean_feature_rmse')} | "
            f"{m['raw_feasibility']['total_rule_violations']} | "
            f"{item['repair']['repaired_validation']['total_rule_violations']} | {gain:.7g} | {item['wall_seconds']:.2f} |"
        )
    lines.extend(["", "## Aggregate metrics", ""])
    agg = report["aggregate_results"]
    lines.append("Means and sample standard deviations across the three seeds:")
    lines.extend([
        "",
        "| Arm | Recovery output trace | Recovery flat rank | Close-return SD ratio | Close-return W1 | Corr. diff. | TSTR mean RMSE | Raw violations | Recovery gain | Runtime (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for variant in VARIANTS:
        item = agg[variant]
        def cell(name):
            value = item[name]
            return f"{value['mean']:.6g} ± {value['sample_sd']:.4g}" if value["mean"] is not None else "UNDEFINED"
        lines.append(
            f"| {variant} | {cell('recovery_output_mean_per_time_covariance_trace')} | "
            f"{cell('recovery_output_flattened_effective_rank')} | {cell('close_return_std_ratio_to_training')} | "
            f"{cell('close_return_wasserstein_vs_validation')} | "
            f"{cell('cross_feature_correlation_mean_absolute_difference')} | {cell('tstr_mean_feature_rmse')} | "
            f"{cell('raw_rule_violations')} | {cell('recovery_projected_perturbation_gain')} | {cell('wall_seconds')} |"
        )
    lines.extend(["", "### Paired differences (skip minus baseline)", ""])
    lines.extend([
        "| Metric | Seed 17 | Seed 42 | Seed 73 | Mean paired difference |",
        "|---|---:|---:|---:|---:|",
    ])
    for metric, delta in agg["paired_intervention_minus_baseline"].items():
        v = delta["paired_differences_by_seed"]
        cells = [f"{x:.6g}" if x is not None else "UNDEFINED" for x in v]
        avg = delta["mean_paired_difference"]
        avg_text = f"{avg:.6g}" if avg is not None else "UNDEFINED"
        lines.append(f"| {metric} | {cells[0]} | {cells[1]} | {cells[2]} | {avg_text} |")
    lines.extend([
        "",
        "## Required diagnostic details",
        "",
        "- Full per-seed, per-checkpoint cross-sequence and within-sequence metrics include effective ranks, Close-return variation, ACF at lags 1–5, cross-feature correlations, distribution distances, validation-only TSTR, and raw hard-rule counts in the JSON report.",
        "- Repaired outputs have separate validation, within-sequence, distributional-fidelity, movement, and changed-value metrics. Repair never alters the raw generated files.",
        "- Training histories and batch-level loss/gradient diagnostics are saved for each seed and arm. Runtime and process CPU time are included.",
        "- Recovery input perturbation gains are measured at fixed weights for both generated Supervisor states and training Embedder states, using a local NumPy generator.",
        "",
        "## Interpretation and limitations",
        "",
        "This is a small three-seed CPU experiment, not a convergence study. Validation diagnostics are not held-out test performance. An increase in Recovery output covariance trace alone can reflect increased amplitude; rank, temporal structure, distributional fidelity, utility, and feasibility must be considered together. No superiority claim follows from this experiment without a prespecified assessment of the complete evidence.",
        "",
        f"Output directory: `{report['output_dir']}`",
        "",
    ])
    return "\n".join(lines)


def run_experiment(
    *,
    csv_path: Path,
    output_dir: Path,
    parity_reference_dir: Path = DEFAULT_PARITY_REFERENCE,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing experiment: {output_dir}")
    if not parity_reference_dir.is_dir():
        raise FileNotFoundError(f"Saved Phase 4.3 parity reference not found: {parity_reference_dir}")
    data = _load_train_validation(csv_path)
    if data["metadata"]["held_out_test_rows_read"] != 0:
        raise RuntimeError("Loader read held-out test rows.")
    if data["metadata"]["rows_read"] != 3132:
        raise RuntimeError(f"Expected 3,132 training+validation rows; got {data['metadata']['rows_read']}.")

    output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "title": "Phase 4.7 Final Recovery Input-Skip Experiment",
        "dataset": str(csv_path.resolve()),
        "rows_read": data["metadata"]["rows_read"],
        "held_out_test_rows_read": 0,
        "training_rows": data["metadata"]["training_rows"],
        "validation_rows": data["metadata"]["validation_rows"],
        "feature_order": data["metadata"]["source_feature_order"],
        "model_feature_order": data["metadata"]["model_feature_order"],
        "train_only_scaler": data["metadata"]["scaler"],
        "training_windows": int(len(data["train_windows"])),
        "sequence_length": SEQUENCE_LENGTH,
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "epochs_per_stage": TRAINING_EPOCHS,
        "seeds": list(SEEDS),
        "device": "cpu",
        "torch_threads": TORCH_THREADS,
        "recovery_skip": "Opt-in U=0 skip: sigmoid(W_r h_R + b_r + U s_t); no new loss.",
        "baseline_arm": "recovery_input_skip=False",
        "intervention_arm": "recovery_input_skip=True",
        "fixed_diagnostic_samples_per_bank": SAMPLE_COUNT,
        "fixed_noise_banks": 2,
        "parity_reference_dir": str(parity_reference_dir.resolve()),
        "preprocessing_metadata": data["metadata"],
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "cpu_count": __import__("os").cpu_count(),
    }
    _write_json(output_dir / "experiment_configuration.json", config)

    all_records: dict[tuple[str, int], dict[str, Any]] = {}
    observers: dict[tuple[str, int], StageDiversityObserver] = {}
    models: dict[tuple[str, int], TimeGAN] = {}
    parity_records = []
    total_wall_start = time.perf_counter()
    total_cpu_start = time.process_time()

    # Baseline is a hard gate. No intervention training begins unless all
    # three control runs reproduce Phase 4.3 parameters, optimizer states,
    # histories, RNG states, and fixed generated outputs exactly.
    for seed in SEEDS:
        model, observer, record = _new_run(
            variant="baseline", seed=seed, data=data,
            output_dir=output_dir, epochs=TRAINING_EPOCHS,
        )
        parity = _assert_saved_baseline_parity(
            model, observer, _rng_snapshot(), parity_reference_dir, seed
        )
        parity_records.append(parity)
        all_records[("baseline", seed)] = record
        observers[("baseline", seed)] = observer
        models[("baseline", seed)] = model
        _write_json(output_dir / "baseline_parity_gate.json", {
            "all_passed": all(item["all_passed"] for item in parity_records),
            "seeds_completed": [item["seed"] for item in parity_records],
            "seeds": parity_records,
            "intervention_training_started": False,
        })
        if not parity["all_passed"]:
            raise RuntimeError("Phase 4.7 baseline parity failed; intervention runs were stopped.")

    # The initialization gate confirms U=0 adds no parameter RNG consumption
    # and leaves every original model parameter identical for each seed.
    zero_skip_preflight_checks = [
        _zero_skip_preflight(seed) for seed in SEEDS
    ]
    zero_skip_checks = []
    input_checks = []
    per_seed_results = []
    for seed in SEEDS:
        base_model = models[("baseline", seed)]
        baseline_observer = observers[("baseline", seed)]
        base_record = all_records[("baseline", seed)]
        skip_model, skip_observer, skip_record = _new_run(
            variant="recovery_input_skip", seed=seed, data=data,
            output_dir=output_dir, epochs=TRAINING_EPOCHS,
        )
        init_check = _initial_shared_state_check(
            baseline_observer,
            skip_observer,
            baseline_observer.output_dir / "post_model_initialization_rng_state.pt",
            skip_observer.output_dir / "post_model_initialization_rng_state.pt",
            seed,
        )
        input_check = _paired_input_checks(base_record, skip_record, seed)
        zero_skip_checks.append(init_check)
        input_checks.append(input_check)
        all_records[("recovery_input_skip", seed)] = skip_record
        observers[("recovery_input_skip", seed)] = skip_observer
        models[("recovery_input_skip", seed)] = skip_model

        seed_variants = []
        for variant, model, observer, run_record in (
            ("baseline", base_model, baseline_observer, base_record),
            ("recovery_input_skip", skip_model, skip_observer, skip_record),
        ):
            final_metric_path = observer.output_dir / "metrics" / "joint_epoch_0010.json"
            final_metric = json.loads(final_metric_path.read_text(encoding="utf-8"))
            final_metrics = _metric_digest(final_metric)
            scaled_path = observer.output_dir / "samples" / "joint_epoch_0010_bank_A_scaled.npy"
            raw_path = observer.output_dir / "samples" / "joint_epoch_0010_bank_A_raw_ohlcv.npy"
            scaled = np.load(scaled_path)
            raw = np.load(raw_path)
            primary = _primary_recovery_metrics(scaled)
            repair_metrics = _repair_metrics(
                raw, observer, observer.output_dir,
                variant=variant, seed=seed,
            )
            direct_gain = _direct_recovery_gain(
                model, data, observer.noise_banks["bank_A"], seed=seed,
            )
            result = {
                "variant": variant,
                "seed": seed,
                "wall_seconds": run_record["wall_seconds"],
                "process_cpu_seconds": run_record["process_cpu_seconds"],
                "training_history": run_record["training_history"],
                "final_metrics": final_metrics,
                "primary_recovery_metrics": primary,
                "recovery_perturbation_gain": direct_gain,
                "repair": repair_metrics,
                "artifacts": {
                    "run_dir": str(observer.output_dir.resolve()),
                    "final_metrics_json": str(final_metric_path.resolve()),
                    "raw_scaled_generated_npy": str(scaled_path.resolve()),
                    "raw_ohlcv_generated_npy": str(raw_path.resolve()),
                },
            }
            _write_json(observer.output_dir / "phase47_final_evaluation.json", result)
            seed_variants.append(result)
            per_seed_results.append(result)
        # Release the trained model before loading the next seed to limit CPU
        # memory use. The saved artifacts retain all checkpoints and metrics.
        del skip_model, base_model

    aggregate = _aggregate_results(per_seed_results)
    total_wall = time.perf_counter() - total_wall_start
    total_cpu = time.process_time() - total_cpu_start
    report = {
        "title": "Phase 4.7 Final Recovery Input-Skip Experiment",
        "status": "completed",
        "output_dir": str(output_dir.resolve()),
        "configuration": config,
        "baseline_parity": {
            "all_passed": all(item["all_passed"] for item in parity_records),
            "checks_by_seed": parity_records,
        },
        "zero_skip_preflight_checks": zero_skip_preflight_checks,
        "zero_skip_initialization_checks": zero_skip_checks,
        "paired_input_checks": input_checks,
        "per_seed_results": per_seed_results,
        "aggregate_results": aggregate,
        "total_wall_seconds": total_wall,
        "total_process_cpu_seconds": total_cpu,
        "limitations": [
            "Only three paired seeds and the established ten-epoch-per-stage CPU budget were used; the experiment is not a convergence study.",
            "Validation fidelity and TSTR scores are diagnostics, not held-out test results.",
            "Repair is a deterministic post-processing evaluation; raw generated outputs remain separately preserved.",
            "Recovery skip is one architecture intervention; effects on output variance do not by themselves establish improved temporal diversity or synthetic-data quality.",
        ],
    }
    _write_json(output_dir / "phase47_comparison_report.json", report)
    (output_dir / "phase47_comparison_report.md").write_text(_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "data" / "stock_data.csv")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--parity-reference-dir", type=Path, default=DEFAULT_PARITY_REFERENCE)
    args = parser.parse_args()
    destination = args.output_dir or (
        PROJECT_ROOT / "results" /
        f"phase47_recovery_input_skip_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    )
    report = run_experiment(
        csv_path=args.csv,
        output_dir=destination,
        parity_reference_dir=args.parity_reference_dir,
    )
    print(json.dumps({
        "output_dir": str(destination.resolve()),
        "status": report["status"],
        "baseline_parity": report["baseline_parity"]["all_passed"],
        "total_wall_seconds": report["total_wall_seconds"],
        "total_process_cpu_seconds": report["total_process_cpu_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
