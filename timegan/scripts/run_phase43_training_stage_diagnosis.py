"""Run the paired-seed, training-stage TimeGAN diversity diagnosis.

This driver reuses the Phase 4.1 train/validation loader and its training-only
MinMaxScaler. It reads only the first 3,132 stock rows and never loads the
chronological held-out test portion.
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

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"Cannot JSON-serialize {type(value).__name__}.")


def _write_json(path: Path, payload) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default, allow_nan=False)


def run_diagnosis(
    *,
    csv_path: Path,
    output_dir: Path,
    seeds: tuple[int, ...] = (17, 42, 73),
    epochs: int = TRAINING_EPOCHS,
    sample_count: int = 546,
) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing experiment: {output_dir}")
    if epochs < 1 or not seeds:
        raise ValueError("epochs and seeds must be non-empty positive values.")
    data = _load_train_validation(csv_path)
    if data["metadata"]["held_out_test_rows_read"] != 0:
        raise RuntimeError("Phase 4.1 loader unexpectedly read held-out test rows.")

    output_dir.mkdir(parents=True, exist_ok=False)
    train_source = (PROJECT_ROOT / "timegan.py").read_bytes()
    run_config = {
        "dataset": str(csv_path.resolve()),
        "rows_read": data["metadata"]["rows_read"],
        "held_out_test_rows_read": 0,
        "training_rows": data["metadata"]["training_rows"],
        "validation_rows": data["metadata"]["validation_rows"],
        "feature_order": data["metadata"]["source_feature_order"],
        "model_feature_order": data["metadata"]["model_feature_order"],
        "scaler": data["metadata"]["scaler"],
        "sequence_length": SEQUENCE_LENGTH,
        "training_windows": len(data["train_windows"]),
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "epochs_per_stage": epochs,
        "seeds": list(seeds),
        "device": "cpu",
        "torch_threads": TORCH_THREADS,
        "recovery_output_activation": "sigmoid",
        "logical_loss_weight": 0.0,
        "temporal_regularizer": None,
        "repair_applied_to_diagnostic_samples": False,
        "diagnostic_samples_per_noise_bank": sample_count,
        "diagnostic_noise_banks": 2,
        "timegan_source_sha256": hashlib.sha256(train_source).hexdigest(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "preprocessing_metadata": data["metadata"],
    }
    _write_json(output_dir / "experiment_configuration.json", run_config)
    seed_summaries = []
    total_wall_start = time.perf_counter()

    for seed in seeds:
        _seed_all(seed)
        run_dir = output_dir / f"seed_{seed}"
        model = TimeGAN(
            module_name="gru", input_features=5, hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS, epochs=epochs, batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE, device="cpu",
            recovery_output_activation="sigmoid",
            logical_loss_weight=0.0,
        )
        observer = StageDiversityObserver(
            run_dir,
            scaler=data["scaler"],
            training_close=data["training_close"],
            training_raw=data["raw_training"],
            validation_raw=data["raw_validation"],
            training_windows=data["train_windows"],
            seed=seed,
            epochs=epochs,
            sample_count=sample_count,
            sequence_length=SEQUENCE_LENGTH,
        )
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        model.fit(data["train_windows"], diagnostic_observer=observer)
        wall_seconds = time.perf_counter() - wall_start
        cpu_seconds = time.process_time() - cpu_start
        observer.write_training_diagnostics(model)
        final_rng = _rng_snapshot()
        torch.save(final_rng, run_dir / "post_training_rng_state.pt")
        _write_json(run_dir / "run_metadata.json", {
            "seed": seed,
            "wall_seconds": wall_seconds,
            "process_cpu_seconds": cpu_seconds,
            "checkpoint_names": observer.snapshot_names,
            "training_history": model.history,
            "legacy_joint_losses": model.losses,
            "global_rng_state_after_fit_saved": "post_training_rng_state.pt",
            "held_out_test_rows_read": 0,
        })
        seed_summaries.append({
            "seed": seed,
            "wall_seconds": wall_seconds,
            "process_cpu_seconds": cpu_seconds,
            "checkpoint_names": observer.snapshot_names,
            "snapshot_count": len(observer.snapshot_names),
            "batch_diagnostic_records": len(observer.batch_records),
        })

    report = {
        "title": "Phase 4.3 Training-Stage Diversity Diagnosis",
        "status": "completed",
        "preliminary_training_budget": f"{epochs} epochs per TimeGAN phase; not a convergence claim",
        "seeds": seed_summaries,
        "total_wall_seconds": time.perf_counter() - total_wall_start,
        "held_out_test_rows_read": 0,
        "limitations": [
            "The study diagnoses checkpoints from a fixed short training budget; it does not establish convergence.",
            "Validation is used only as a reference distribution, not for optimization or model selection.",
            "Generated samples are unprojected. Feasibility is reported separately from diversity.",
        ],
    }
    _write_json(output_dir / "experiment_summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "data" / "stock_data.csv")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=TRAINING_EPOCHS)
    parser.add_argument("--sample-count", type=int, default=546)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 73])
    args = parser.parse_args()
    destination = args.output_dir or (
        PROJECT_ROOT / "results" /
        f"phase43_training_stage_diversity_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    )
    report = run_diagnosis(
        csv_path=args.csv,
        output_dir=destination,
        seeds=tuple(args.seeds),
        epochs=args.epochs,
        sample_count=args.sample_count,
    )
    print(json.dumps({
        "output_dir": str(destination.resolve()),
        "summary": report,
    }, indent=2))


if __name__ == "__main__":
    main()
