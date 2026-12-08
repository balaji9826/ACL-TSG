"""Run the paired-seed Phase 4.5 TimeGAN joint-objective ablation.

Only the established chronological training and validation rows are loaded.
The full six-arm experiment starts only after Arm A exactly matches the saved
Phase 4.3 baseline and all paired-input/pretraining checks pass.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import platform
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from acl_tsg.joint_objective import ARM_DESCRIPTIONS, ARMS
from acl_tsg.training_diagnostics import StageDiversityObserver, _rng_snapshot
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
from timegan import TimeGAN


DEFAULT_PARITY_REFERENCE = (
    PROJECT_ROOT / "results" / "phase43_training_stage_diversity_20261203_201257_689645"
)
CHECKPOINTS = (
    "initial_untrained", "after_embedding_recovery", "after_supervisor",
    "joint_epoch_0001", "joint_epoch_0002", "joint_epoch_0005", "joint_epoch_0010",
)
DIAGNOSTIC_SAMPLE_COUNT = 546


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot JSON-serialize {type(value).__name__}.")


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, default=_json_default, allow_nan=False)


def _tree_equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return left.shape == right.shape and left.dtype == right.dtype and torch.equal(left.cpu(), right.cpu())
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return left.shape == right.shape and left.dtype == right.dtype and np.array_equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_tree_equal(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(_tree_equal(a, b) for a, b in zip(left, right))
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def _load_torch(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default).encode()
    return hashlib.sha256(encoded).hexdigest()


def _assert_saved_baseline_parity(
    model: TimeGAN,
    observer: StageDiversityObserver,
    post_training_rng: dict[str, Any],
    reference_dir: Path,
    seed: int,
) -> dict[str, Any]:
    reference_seed = reference_dir / f"seed_{seed}"
    reference_checkpoint_path = reference_seed / "checkpoints" / "joint_epoch_0010.pt"
    reference_rng_path = reference_seed / "post_training_rng_state.pt"
    if not reference_checkpoint_path.is_file() or not reference_rng_path.is_file():
        raise FileNotFoundError(f"Missing Phase 4.3 parity evidence for seed {seed}: {reference_seed}")
    reference = _load_torch(reference_checkpoint_path)
    checks = {
        "final_model_parameters": _tree_equal(model.state_dict(), reference["model_state_dict"]),
        "optimizer_e_state": _tree_equal(model.optimizer_e.state_dict(), reference["optimizer_e_state_dict"]),
        "optimizer_g_state": _tree_equal(model.optimizer_g.state_dict(), reference["optimizer_g_state_dict"]),
        "optimizer_d_state": _tree_equal(model.optimizer_d.state_dict(), reference["optimizer_d_state_dict"]),
        "training_history": _tree_equal(model.history, reference["history"]),
        "legacy_losses": _tree_equal(model.losses, reference["losses"]),
        "post_training_rng": _tree_equal(post_training_rng, _load_torch(reference_rng_path)),
    }
    for bank in ("bank_A", "bank_B"):
        current = observer.output_dir / "samples" / f"joint_epoch_0010_{bank}_raw_ohlcv.npy"
        previous = reference_seed / "samples" / f"joint_epoch_0010_{bank}_raw_ohlcv.npy"
        checks[f"fixed_output_{bank}"] = current.is_file() and previous.is_file() and np.array_equal(
            np.load(current), np.load(previous)
        )
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"Arm A parity failed for seed {seed}: {failed}")
    return {"seed": seed, "checks": checks, "all_passed": True}


def _metric_digest(metric: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for bank, generated in metric["generated"].items():
        cross = generated["cross_sequence"]
        within = generated["within_sequence"]
        fidelity = generated["validation_fidelity"]
        return_w1 = fidelity["return_distribution_distances"]["synthetic"]["validation"]
        tstr = fidelity["predictive_utility_validation_only"]["tstr_synthetic_to_validation"]
        result[bank] = {
            "sample_shape": generated["sample_shape"],
            "sequence_count": cross["sequence_count"],
            "pair_count": cross["pair_count"],
            "nearest_neighbor_rms_distance": cross["nearest_neighbor_rms_distance"],
            "near_duplicate_thresholds": cross["near_duplicate_thresholds"],
            "flattened_sequence_covariance_effective_rank": cross["flattened_sequence_covariance_effective_rank"],
            "mean_position_variance_by_feature": cross["mean_position_variance_by_feature"],
            "close_return_std": within["close_return_std"],
            "close_return_std_ratio_to_training": within["close_return_std_ratio_to_training"],
            "acf_lags_1_to_5": within["acf"],
            "temporal_covariance_effective_rank": within["temporal_covariance_effective_rank"],
            "raw_feasibility": generated["raw_feasibility"],
            "close_return_wasserstein_vs_validation": return_w1["close_log_return"]["wasserstein_1"],
            "close_return_ks_vs_validation": return_w1["close_log_return"]["ks_d"],
            "cross_feature_return_correlation_difference": fidelity["cross_feature_correlation"]["return_difference_from_validation"]["synthetic"],
            "tstr_predictive_utility_validation": tstr,
        }
    return result


def _report_markdown(report: dict[str, Any]) -> str:
    def mean_value(value):
        if isinstance(value, dict) and "mean" in value:
            return value["mean"]
        return value

    def fmt(value):
        value = mean_value(value)
        return f"{float(value):.6g}" if value is not None else "UNDEFINED"

    lines = [
        "# Phase 4.5 — Reduced Joint-Objective Ablation",
        "",
        "## Design and controls",
        "",
        f"- Dataset rows read: {report['configuration']['rows_read']} (training {report['configuration']['training_rows']}, validation {report['configuration']['validation_rows']}); held-out rows read: 0.",
        f"- Seeds: {', '.join(map(str, report['configuration']['seeds']))}; epochs per phase: {report['configuration']['epochs_per_stage']}; sequence length: {report['configuration']['sequence_length']}; hidden dimension: {report['configuration']['hidden_dim']}; batch size: {report['configuration']['batch_size']}; CPU threads: {report['configuration']['torch_threads']}.",
        "- The scaler was fit on training return features only. Validation metrics are diagnostic references, not model-selection targets. No held-out test data was read.",
        "- Fixed diagnostic noise and training-only price anchors were reused across arms and checkpoints.",
        "",
        "## Arms",
        "",
    ]
    for arm in ARMS:
        lines.append(f"- **{arm}:** {ARM_DESCRIPTIONS[arm]}")
    lines.extend([
        "",
        "Arm B is an asymmetric mechanistic ablation: the Discriminator keeps its full objective while the Generator receives no adversarial term. Arm C is a matched raw-latent path ablation. Arms D–F remove existing terms only. None is presented as an improved or generally viable alternative TimeGAN method.",
        "",
        "## Exact Arm A parity gate",
        "",
        f"- Status: **{'PASS' if report['baseline_parity']['all_passed'] else 'FAIL'}** against saved Phase 4.3 checkpoints and fixed outputs for seeds {', '.join(map(str, report['configuration']['seeds']))}.",
        "- Compared model parameters, all optimizer states, training history, legacy losses, post-training RNG, and both fixed-noise generated output banks.",
        "",
        "## Final joint checkpoint summary",
        "",
        "Metrics below use unprojected generated data. Full per-checkpoint JSON metrics, generated samples, loss traces, gradient decomposition, hashes and checkpoints are saved under the experiment directory.",
        "",
        "| Arm | Seed | Bank | Flat sequence rank | Close-return SD ratio | Close-return W1 vs validation | Raw violations | TSTR mean feature RMSE | Runtime (s) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for record in report["per_seed_arm_results"]:
        final = record["checkpoints"]["joint_epoch_0010"]
        for bank, values in final.items():
            rank = values["flattened_sequence_covariance_effective_rank"].get("value")
            tstr_rmse = values["tstr_predictive_utility_validation"].get("mean_feature_rmse")
            lines.append(
                f"| {record['arm']} | {record['seed']} | {bank} | {rank if rank is not None else 'UNDEFINED'} | "
                f"{fmt(values['close_return_std_ratio_to_training'])} | "
                f"{values['close_return_wasserstein_vs_validation']:.6g} | "
                f"{values['raw_feasibility']['total_rule_violations']} | "
                f"{tstr_rmse if tstr_rmse is not None else 'UNDEFINED'} | {record['wall_seconds']:.3f} |"
            )
    lines.extend([
        "",
        "## Interpretation limits",
        "",
        "- The table is descriptive; three paired seeds and a fixed short training budget do not establish general superiority or causality beyond the specified objective interventions.",
        "- Raw feasibility is reported before repair. Feasibility does not establish distributional fidelity.",
        "- Validation predictive utility is a fixed Ridge diagnostic and is not held-out test utility.",
        "- Results are not used to tune weights or choose a production model.",
        "",
        "## Reproducibility and artifacts",
        "",
        f"- Output directory: `{report['output_dir']}`",
        f"- Total wall seconds: {report['total_wall_seconds']:.3f}; total process CPU seconds: {report['total_process_cpu_seconds']:.3f}.",
        "- Each arm/seed directory contains stage checkpoints, raw/scaled generated samples, fixed diagnostic banks, per-stage metrics, loss/gradient diagnostics, batch/noise hashes, and run metadata.",
        "",
    ])
    return "\n".join(lines)


def run_experiment(
    *,
    csv_path: Path,
    output_dir: Path,
    parity_reference_dir: Path = DEFAULT_PARITY_REFERENCE,
    seeds: tuple[int, ...] = (17, 42, 73),
    epochs: int = TRAINING_EPOCHS,
    sample_count: int = DIAGNOSTIC_SAMPLE_COUNT,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing experiment: {output_dir}")
    if seeds != (17, 42, 73):
        raise ValueError("Phase 4.5 requires paired seeds (17, 42, 73).")
    if epochs != TRAINING_EPOCHS:
        raise ValueError(f"Phase 4.5 requires the established {TRAINING_EPOCHS}-epoch budget.")
    if sample_count < 2:
        raise ValueError("sample_count must be >= 2.")
    if not parity_reference_dir.is_dir():
        raise FileNotFoundError(f"Saved Phase 4.3 baseline parity directory not found: {parity_reference_dir}")

    data = _load_train_validation(csv_path)
    if data["metadata"]["held_out_test_rows_read"] != 0:
        raise RuntimeError("The established loader read held-out test rows.")
    if data["metadata"]["rows_read"] != 3132:
        raise RuntimeError("Expected exactly the established 3,132 training+validation rows.")

    output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "title": "Phase 4.5 Reduced Joint-Objective Ablation",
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
        "epochs_per_stage": epochs,
        "seeds": list(seeds),
        "arms": {arm: ARM_DESCRIPTIONS[arm] for arm in ARMS},
        "device": "cpu",
        "torch_threads": TORCH_THREADS,
        "recovery_output_activation": "sigmoid",
        "logical_loss_weight": 0.0,
        "acf_regularization": None,
        "diagnostic_samples_per_bank": sample_count,
        "diagnostic_noise_banks": 2,
        "parity_reference_dir": str(parity_reference_dir.resolve()),
        "preprocessing_metadata": data["metadata"],
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "cpu_count": __import__("os").cpu_count(),
    }
    _write_json(output_dir / "experiment_configuration.json", config)

    baseline_parity = []
    baseline_observers = {}
    run_records: dict[tuple[str, int], dict[str, Any]] = {}
    total_wall_start = time.perf_counter()
    total_cpu_start = time.process_time()

    def fit_arm(arm: str, seed: int) -> tuple[TimeGAN, StageDiversityObserver, dict[str, Any]]:
        _seed_all(seed)
        run_dir = output_dir / f"arm_{arm}" / f"seed_{seed}"
        model = TimeGAN(
            module_name="gru", input_features=5, hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS, epochs=epochs, batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE, device="cpu",
            recovery_output_activation="sigmoid", logical_loss_weight=0.0,
            joint_objective_arm=arm,
        )
        observer = StageDiversityObserver(
            run_dir,
            scaler=data["scaler"], training_close=data["training_close"],
            training_raw=data["raw_training"], validation_raw=data["raw_validation"],
            training_windows=data["train_windows"], seed=seed, epochs=epochs,
            sample_count=sample_count, sequence_length=SEQUENCE_LENGTH,
        )
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        model.fit(data["train_windows"], diagnostic_observer=observer)
        wall_seconds = time.perf_counter() - wall_start
        process_cpu_seconds = time.process_time() - cpu_start
        observer.write_training_diagnostics(model)
        post_rng = _rng_snapshot()
        torch.save(post_rng, run_dir / "post_training_rng_state.pt")
        run = {
            "arm": arm, "seed": seed,
            "wall_seconds": wall_seconds,
            "process_cpu_seconds": process_cpu_seconds,
            "checkpoint_names": observer.snapshot_names,
            "training_history": model.history,
            "legacy_joint_losses": model.losses,
            "batch_order_hash_sha256": _sha256_json(observer.batch_order_records),
            "batch_order_record_count": len(observer.batch_order_records),
            "diagnostic_noise_sha256": {
                name: hashlib.sha256(value.tobytes()).hexdigest()
                for name, value in observer.noise_banks.items()
            },
            "anchor_sha256": {
                name: hashlib.sha256(value.tobytes()).hexdigest()
                for name, value in observer.anchors.items()
            },
            "held_out_test_rows_read": 0,
            "status": "completed",
        }
        _write_json(run_dir / "run_metadata.json", run)
        return model, observer, run

    # Run Arm A first. It is both the experiment reference and a hard gate
    # against the saved Phase 4.3 baseline before any ablated arm can start.
    for seed in seeds:
        model, observer, run = fit_arm("A", seed)
        parity = _assert_saved_baseline_parity(
            model, observer, _rng_snapshot(), parity_reference_dir, seed
        )
        baseline_parity.append(parity)
        baseline_observers[seed] = observer
        run_records[("A", seed)] = run
    parity_summary = {"all_passed": all(item["all_passed"] for item in baseline_parity), "seeds": baseline_parity}
    _write_json(output_dir / "arm_a_parity_gate.json", parity_summary)
    if not parity_summary["all_passed"]:
        raise RuntimeError("Arm A baseline parity gate failed; remaining arms were not run.")

    common_pretraining_checks: list[dict[str, Any]] = []
    for arm in ARMS[1:]:
        for seed in seeds:
            model, observer, run = fit_arm(arm, seed)
            baseline_observer = baseline_observers[seed]
            if observer.batch_order_records != baseline_observer.batch_order_records:
                raise RuntimeError(f"Training batch/noise order changed in Arm {arm}, seed {seed}.")
            if observer.noise_banks.keys() != baseline_observer.noise_banks.keys() or any(
                not np.array_equal(observer.noise_banks[name], baseline_observer.noise_banks[name])
                for name in observer.noise_banks
            ):
                raise RuntimeError(f"Fixed diagnostic noise differs in Arm {arm}, seed {seed}.")
            if any(
                not np.array_equal(observer.anchors[name], baseline_observer.anchors[name])
                for name in observer.anchors
            ):
                raise RuntimeError(f"Fixed training-only price anchors differ in Arm {arm}, seed {seed}.")
            checkpoints_equal = {}
            for checkpoint_name in ("after_embedding_recovery", "after_supervisor"):
                baseline_checkpoint = _load_torch(
                    baseline_observer.output_dir / "checkpoints" / f"{checkpoint_name}.pt"
                )
                current_checkpoint = _load_torch(
                    observer.output_dir / "checkpoints" / f"{checkpoint_name}.pt"
                )
                checkpoints_equal[checkpoint_name] = all(
                    _tree_equal(current_checkpoint[key], baseline_checkpoint[key])
                    for key in (
                        "model_state_dict", "optimizer_e_state_dict",
                        "optimizer_g_state_dict", "optimizer_d_state_dict",
                    )
                )
                if not checkpoints_equal[checkpoint_name]:
                    raise RuntimeError(
                        f"Common pretraining state differs in Arm {arm}, seed {seed}, {checkpoint_name}."
                    )
            common_pretraining_checks.append({
                "arm": arm, "seed": seed,
                "batch_order_and_noise_hashes_match": True,
                "fixed_diagnostic_noise_match": True,
                "fixed_training_anchors_match": True,
                "pretraining_checkpoints_equal": checkpoints_equal,
            })
            run_records[(arm, seed)] = run

    per_seed_arm_results = []
    for arm in ARMS:
        for seed in seeds:
            observer = baseline_observers[seed] if arm == "A" else None
            if observer is None:
                observer_dir = output_dir / f"arm_{arm}" / f"seed_{seed}"
            else:
                observer_dir = observer.output_dir
            checkpoint_results = {}
            for checkpoint_name in CHECKPOINTS:
                metric_path = observer_dir / "metrics" / f"{checkpoint_name}.json"
                if not metric_path.is_file():
                    continue
                metric = json.loads(metric_path.read_text(encoding="utf-8"))
                checkpoint_results[checkpoint_name] = _metric_digest(metric)
            run = run_records[(arm, seed)]
            per_seed_arm_results.append({
                "arm": arm, "arm_description": ARM_DESCRIPTIONS[arm], "seed": seed,
                "wall_seconds": run["wall_seconds"],
                "process_cpu_seconds": run["process_cpu_seconds"],
                "batch_order_hash_sha256": run["batch_order_hash_sha256"],
                "checkpoint_names": run["checkpoint_names"],
                "training_history": run["training_history"],
                "checkpoints": checkpoint_results,
            })

    total_wall = time.perf_counter() - total_wall_start
    total_cpu = time.process_time() - total_cpu_start
    report = {
        "title": "Phase 4.5 Reduced Joint-Objective Ablation",
        "status": "completed",
        "output_dir": str(output_dir.resolve()),
        "configuration": config,
        "baseline_parity": parity_summary,
        "common_pretraining_and_input_checks": common_pretraining_checks,
        "per_seed_arm_results": per_seed_arm_results,
        "total_wall_seconds": total_wall,
        "total_process_cpu_seconds": total_cpu,
        "limitations": [
            "Arm B is an asymmetric mechanistic objective ablation, not a viable standard TimeGAN training alternative.",
            "Arms C-F are controlled mechanistic ablations of existing terms; they do not add training objectives.",
            "Only training and validation data were loaded. Validation diagnostics are not held-out test performance and were not used for arm selection.",
            "No quality or superiority claim follows from this ablation without a separate prespecified analysis and adequate replication.",
            "All feasibility metrics are computed before projection/repair; feasibility is distinct from statistical fidelity.",
        ],
    }
    _write_json(output_dir / "phase45_detailed_report.json", report)
    (output_dir / "phase45_detailed_report.md").write_text(_report_markdown(report), encoding="utf-8")
    return report


def finalize_report(output_dir: Path) -> Path:
    """Create the readable report from a completed run without rerunning it."""
    report_path = output_dir / "phase45_detailed_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Completed Phase 4.5 JSON report not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    markdown_path = output_dir / "phase45_detailed_report.md"
    markdown_path.write_text(_report_markdown(report), encoding="utf-8")
    return markdown_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "data" / "stock_data.csv")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--parity-reference-dir", type=Path, default=DEFAULT_PARITY_REFERENCE)
    parser.add_argument("--finalize-report-only", action="store_true",
                        help="Write Markdown from an existing completed JSON report; performs no training.")
    args = parser.parse_args()
    if args.finalize_report_only:
        if args.output_dir is None:
            parser.error("--finalize-report-only requires --output-dir")
        markdown_path = finalize_report(args.output_dir)
        print(json.dumps({"report": str(markdown_path.resolve()), "training_performed": False}, indent=2))
        return
    destination = args.output_dir or (
        PROJECT_ROOT / "results" /
        f"phase45_joint_objective_ablation_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    )
    report = run_experiment(
        csv_path=args.csv,
        output_dir=destination,
        parity_reference_dir=args.parity_reference_dir,
    )
    print(json.dumps({
        "output_dir": str(destination.resolve()),
        "status": report["status"],
        "baseline_parity": report["baseline_parity"],
        "total_wall_seconds": report["total_wall_seconds"],
        "total_process_cpu_seconds": report["total_process_cpu_seconds"],
    }, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
