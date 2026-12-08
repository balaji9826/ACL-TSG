"""Evaluate OHLCV feasibility repair on saved TimeGAN baseline outputs.

The script verifies the saved MinMax scaler against the stock CSV and the
baseline's chronological training split before deciding whether an artifact is
normalized. It fails closed on ambiguous schemas, scalers, or value ranges.

Run from any directory with:
    python scripts/evaluate_saved_baseline_repair.py

By default, every results/timegan_baseline* directory with both a generated
array and scaler metadata is evaluated. Outputs are written to a new results
directory; source arrays and run directories are read-only inputs.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from acl_tsg.projection import repair_ohlcv  # noqa: E402
from acl_tsg.rules import OHLCV_FIELDS, evaluate_ohlcv  # noqa: E402


STOCK_CSV = PROJECT_ROOT / "data" / "stock_data.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
TRAIN_RATIO = 0.70  # Same chronological split ratio used by main_timegan.py.
FEATURE_COLUMNS = tuple(name.title() for name in OHLCV_FIELDS)
RANGE_ATOL = 1e-6


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_stock_source() -> tuple[np.ndarray, tuple[str, ...]]:
    if not STOCK_CSV.is_file():
        raise FileNotFoundError(f"Stock source CSV is missing: {STOCK_CSV}")
    frame = pd.read_csv(STOCK_CSV)
    # Mirror data_loading.load_dataset(): drop the duplicated adjusted close
    # column while preserving the remaining source order.
    if "Adj_Close" in frame.columns:
        frame = frame.drop(columns=["Adj_Close"])
    source_columns = tuple(str(column) for column in frame.columns)
    canonical_columns = tuple(column.casefold() for column in source_columns)
    if canonical_columns != OHLCV_FIELDS:
        raise ValueError(
            "Stock source column order is not the supported OHLCV order: "
            f"{source_columns!r}."
        )
    try:
        values = frame.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Stock source contains non-numeric OHLCV columns.") from exc
    if values.ndim != 2 or values.shape[1] != len(OHLCV_FIELDS):
        raise ValueError("Stock source must contain exactly five OHLCV columns.")
    if not np.isfinite(values).all():
        raise ValueError("Stock source contains non-finite OHLCV values.")
    return values, source_columns


def _load_scaler_metadata(run_dir: Path) -> dict[str, Any]:
    metadata_path = run_dir / "scaler_information.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Scaler metadata missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    minimum = metadata.get("feature_minimum", metadata.get("data_min"))
    maximum = metadata.get("feature_maximum", metadata.get("data_max"))
    if minimum is None or maximum is None:
        raise ValueError(f"Scaler metadata has no feature min/max: {metadata_path}")

    minimum = np.asarray(minimum, dtype=np.float64)
    maximum = np.asarray(maximum, dtype=np.float64)
    feature_range = np.asarray(metadata.get("feature_range", (0.0, 1.0)), dtype=np.float64)
    if minimum.shape != (5,) or maximum.shape != (5,) or feature_range.shape != (2,):
        raise ValueError(f"Scaler metadata has unsupported dimensions: {metadata_path}")
    if not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
        raise ValueError(f"Scaler metadata contains non-finite min/max: {metadata_path}")
    if np.any(maximum <= minimum) or not np.isfinite(feature_range).all():
        raise ValueError(f"Scaler metadata contains invalid feature ranges: {metadata_path}")
    if feature_range[1] <= feature_range[0]:
        raise ValueError(f"Scaler feature_range is invalid: {metadata_path}")

    metadata["_minimum"] = minimum
    metadata["_maximum"] = maximum
    metadata["_feature_range"] = feature_range
    metadata["_path"] = metadata_path
    return metadata


def _verify_run_and_scaler(
    run_dir: Path,
    generated: np.ndarray,
    metadata: dict[str, Any],
    source_data: np.ndarray,
) -> tuple[MinMaxScaler, str, tuple[str, ...]]:
    config_path = run_dir / "experiment_config.json"
    config: dict[str, Any] = {}
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        dataset_name = str(config.get("dataset", "")).replace("\\", "/").split("/")[-1]
        if dataset_name != STOCK_CSV.name:
            raise ValueError(
                f"Run {run_dir.name} names dataset {dataset_name!r}, not {STOCK_CSV.name!r}."
            )
        expected_shape = config.get("generated_shape")
        if expected_shape is not None and tuple(expected_shape) != generated.shape:
            raise ValueError(
                f"Saved generated shape {generated.shape} disagrees with run metadata {expected_shape}."
            )

    if generated.ndim != 3 or generated.shape[-1] != len(OHLCV_FIELDS):
        raise ValueError(
            f"Expected generated sequences shaped (samples, steps, 5); got {generated.shape}."
        )
    if not np.isfinite(generated).all():
        raise ValueError(f"Saved generated array contains non-finite values: {run_dir}")

    feature_range = tuple(float(value) for value in metadata["_feature_range"])
    train_end = int(len(source_data) * TRAIN_RATIO)
    scaler = MinMaxScaler(feature_range=feature_range).fit(source_data[:train_end])

    if not np.allclose(metadata["_minimum"], scaler.data_min_, rtol=1e-8, atol=1e-8):
        raise ValueError(f"Saved scaler minima do not match stock training data: {run_dir}")
    if not np.allclose(metadata["_maximum"], scaler.data_max_, rtol=1e-8, atol=1e-8):
        raise ValueError(f"Saved scaler maxima do not match stock training data: {run_dir}")
    if "scale" in metadata and not np.allclose(
        np.asarray(metadata["scale"], dtype=np.float64), scaler.scale_, rtol=1e-8, atol=1e-10
    ):
        raise ValueError(f"Saved scaler scale vector does not match stock training data: {run_dir}")
    if "samples_seen" in metadata and int(metadata["samples_seen"]) != train_end:
        raise ValueError(f"Saved scaler sample count does not match chronological split: {run_dir}")

    if config:
        configured_data_shape = config.get("original_data_shape")
        if configured_data_shape and tuple(configured_data_shape) != source_data.shape:
            raise ValueError(f"Source stock shape disagrees with run metadata: {run_dir}")
        configured_features = config.get("generated_shape", [None, None, None])[-1]
        if configured_features != len(OHLCV_FIELDS):
            raise ValueError(f"Run metadata does not confirm five OHLCV features: {run_dir}")

    return scaler, "stock_data.csv after dropping Adj_Close", FEATURE_COLUMNS


def _determine_data_space(
    generated: np.ndarray,
    data_min: np.ndarray,
    data_max: np.ndarray,
    feature_range: tuple[float, float],
) -> str:
    target_min, target_max = feature_range
    target_space = bool(
        np.all(generated >= target_min - RANGE_ATOL)
        and np.all(generated <= target_max + RANGE_ATOL)
    )
    raw_space = bool(
        np.all(generated >= data_min - RANGE_ATOL)
        and np.all(generated <= data_max + RANGE_ATOL)
    )
    if target_space == raw_space:
        raise ValueError(
            "Generated value range does not distinguish normalized values from "
            "original stock units; refusing to guess."
        )
    return "normalized" if target_space else "original_units"


def _to_original_units(
    generated: np.ndarray,
    data_min: np.ndarray,
    data_max: np.ndarray,
    feature_range: tuple[float, float],
) -> np.ndarray:
    target_min, target_max = feature_range
    return data_min + (
        (generated - target_min)
        * (data_max - data_min)
        / (target_max - target_min)
    )


def _validate_sequences(
    sequences: np.ndarray,
    feature_columns: tuple[str, ...],
    price_floor: float,
) -> Any:
    flattened = sequences.reshape((-1, len(OHLCV_FIELDS)))
    canonical = tuple(column.casefold() for column in feature_columns)
    column_data = {
        field: flattened[:, index]
        for index, field in enumerate(canonical)
    }
    return evaluate_ohlcv(column_data, price_floor=price_floor)


def _report_counts(report: Any) -> dict[str, Any]:
    return {
        "generated_timepoints": report.row_count,
        "invalid_rows": report.invalid_row_count,
        "total_rule_violations": int(sum(item.violation_count for item in report.rules.values())),
        "per_rule_violation_counts": {
            rule_id: int(summary.violation_count)
            for rule_id, summary in report.rules.items()
        },
    }


def _prepare_run(run_dir: Path, source_data: np.ndarray, source_columns: tuple[str, ...], price_floor: float) -> dict[str, Any]:
    generated_path = run_dir / "generated_data.npy"
    if not generated_path.is_file():
        raise FileNotFoundError(f"Saved generated array missing: {generated_path}")
    generated = np.load(generated_path, allow_pickle=False)
    metadata = _load_scaler_metadata(run_dir)
    scaler, source_description, feature_columns = _verify_run_and_scaler(
        run_dir, generated, metadata, source_data
    )
    if tuple(column.casefold() for column in source_columns) != OHLCV_FIELDS:
        raise ValueError("Verified stock source columns do not match canonical OHLCV order.")

    saved_feature_range = tuple(float(value) for value in metadata["_feature_range"])
    data_space = _determine_data_space(
        generated,
        metadata["_minimum"],
        metadata["_maximum"],
        saved_feature_range,
    )
    if data_space == "normalized":
        original_units = _to_original_units(
            generated,
            metadata["_minimum"],
            metadata["_maximum"],
            saved_feature_range,
        )
        transform = (
            "x_original = data_min + (x_normalized - range_min) * "
            "(data_max - data_min) / (range_max - range_min)"
        )
    else:
        original_units = np.asarray(generated, dtype=np.float64).copy()
        transform = "No inverse scaling applied; saved values verified in original units."

    baseline_report = _validate_sequences(original_units, feature_columns, price_floor)
    repaired = repair_ohlcv(
        original_units.copy(),
        feature_names=tuple(column.casefold() for column in feature_columns),
        price_floor=price_floor,
    )
    after_report = _validate_sequences(repaired.repaired_data, feature_columns, price_floor)
    if baseline_report != repaired.before or after_report != repaired.after:
        raise RuntimeError("Direct validation and repair reports disagree.")

    before = _report_counts(baseline_report)
    after = _report_counts(after_report)
    before_total = before["total_rule_violations"]
    after_total = after["total_rule_violations"]
    removed_percent = (
        100.0 * (before_total - after_total) / before_total
        if before_total
        else None
    )

    return {
        "run_dir": run_dir,
        "generated_path": generated_path,
        "scaler_path": metadata["_path"],
        "generated": generated,
        "repaired_data": repaired.repaired_data,
        "data_space": data_space,
        "transform": transform,
        "feature_columns": feature_columns,
        "before": before,
        "after": after,
        "violations_removed_percent": removed_percent,
        "corrected_rows": repaired.corrected_row_count,
        "corrected_values_by_feature": dict(repaired.corrected_value_counts),
        "corrected_values": int(sum(repaired.corrected_value_counts.values())),
        "scaler_min": metadata["_minimum"].tolist(),
        "scaler_max": metadata["_maximum"].tolist(),
        "feature_range": metadata["_feature_range"].tolist(),
        "source_description": source_description,
    }


def _find_runs(results_dir: Path, requested: list[Path] | None) -> list[Path]:
    if requested:
        runs = [path if path.is_absolute() else PROJECT_ROOT / path for path in requested]
    else:
        runs = sorted(
            path for path in results_dir.glob("timegan_baseline*")
            if (path / "generated_data.npy").is_file()
            and (path / "scaler_information.json").is_file()
        )
    if not runs:
        raise FileNotFoundError("No baseline run directories with generated data and scaler metadata were found.")
    for run in runs:
        if not run.is_dir():
            raise FileNotFoundError(f"Baseline run directory does not exist: {run}")
    return runs


def _resolve_output_dir(value: str | None) -> Path:
    if value:
        candidate = Path(value)
        return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return RESULTS_DIR / f"acl_ohlcv_repair_evaluation_{timestamp}"


def run_evaluation(
    run_dirs: list[Path] | None = None,
    output_dir: Path | None = None,
    price_floor: float = 1e-12,
) -> dict[str, Any]:
    if not np.isfinite(price_floor) or price_floor <= 0:
        raise ValueError("price_floor must be finite and positive.")
    source_data, source_columns = _read_stock_source()
    results_dir = RESULTS_DIR
    runs = _find_runs(results_dir, run_dirs)

    # Preflight and compute everything before creating the output directory.
    prepared = [
        _prepare_run(run, source_data, source_columns, price_floor)
        for run in runs
    ]
    output_dir = output_dir or _resolve_output_dir(None)
    output_dir = output_dir if output_dir.is_absolute() else PROJECT_ROOT / output_dir
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing evaluation directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    run_reports: list[dict[str, Any]] = []
    for item in prepared:
        run_name = item["run_dir"].name
        repaired_name = f"{run_name}_generated_repaired_original_units.npy"
        report_name = f"{run_name}_comparison.json"
        repaired_path = output_dir / repaired_name
        np.save(repaired_path, item["repaired_data"], allow_pickle=False)

        run_report = {
            "source_run": run_name,
            "source_generated_file": str(item["generated_path"].relative_to(PROJECT_ROOT)),
            "source_generated_sha256": _sha256(item["generated_path"]),
            "source_scaler_file": str(item["scaler_path"].relative_to(PROJECT_ROOT)),
            "source_scaler_sha256": _sha256(item["scaler_path"]),
            "data_space_detected": item["data_space"],
            "evaluation_units": "original stock units after inverse MinMax scaling",
            "inverse_transform": item["transform"],
            "scaler_feature_range": item["feature_range"],
            "scaler_data_min": item["scaler_min"],
            "scaler_data_max": item["scaler_max"],
            "feature_order": list(item["feature_columns"]),
            "source_feature_order_evidence": item["source_description"],
            "price_floor": price_floor,
            "repair_operator": "acl_tsg.projection.repair_ohlcv",
            "repair_is_minimum_distance_projection": False,
            "raw_baseline": item["before"],
            "repaired": item["after"],
            "violations_removed_percent": item["violations_removed_percent"],
            "corrected_rows": item["corrected_rows"],
            "corrected_values": item["corrected_values"],
            "corrected_values_by_feature": item["corrected_values_by_feature"],
            "repaired_output_file": repaired_name,
        }
        (output_dir / report_name).write_text(
            json.dumps(run_report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        run_reports.append(run_report)

    comparison = {
        "evaluation": "Saved TimeGAN baseline OHLCV feasibility repair",
        "scope": "Rule validity only; no statistical or research-quality comparison.",
        "stock_source_file": str(STOCK_CSV.relative_to(PROJECT_ROOT)),
        "stock_source_sha256": _sha256(STOCK_CSV),
        "stock_source_shape": list(source_data.shape),
        "stock_source_column_order": list(source_columns),
        "train_ratio_used_to_verify_scaler": TRAIN_RATIO,
        "price_floor": price_floor,
        "runs": run_reports,
    }
    report_path = output_dir / "comparison_report.json"
    report_path.write_text(
        json.dumps(comparison, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    for item, report in zip(prepared, run_reports):
        print(item["run_dir"].name)
        print(f"  generated timepoints: {report['raw_baseline']['generated_timepoints']}")
        print(
            "  baseline invalid rows / total violations: "
            f"{report['raw_baseline']['invalid_rows']} / "
            f"{report['raw_baseline']['total_rule_violations']}"
        )
        print(
            "  repaired invalid rows / total violations: "
            f"{report['repaired']['invalid_rows']} / "
            f"{report['repaired']['total_rule_violations']}"
        )
        print(f"  violations removed: {report['violations_removed_percent']}%")
        print(
            f"  changed rows / values: {report['corrected_rows']} / "
            f"{report['corrected_values']}"
        )
    print(f"Saved repaired arrays and reports under: {output_dir}")
    print(f"Aggregate report: {report_path}")
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        action="append",
        type=Path,
        help="Baseline result directory to evaluate; repeat to select multiple runs.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="New output directory (must not exist); defaults to a timestamped results directory.",
    )
    parser.add_argument("--price-floor", type=float, default=1e-12)
    args = parser.parse_args()

    run_evaluation(
        run_dirs=args.run_dir,
        output_dir=_resolve_output_dir(args.output_dir),
        price_floor=args.price_floor,
    )


if __name__ == "__main__":
    main()
