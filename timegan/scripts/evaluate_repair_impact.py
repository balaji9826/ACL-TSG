"""Measure per-feature changes caused by saved OHLCV feasibility repair.

The script reloads each Stage 2 baseline artifact, verifies its hashes and
scaler, inverse-scales it with the same metadata, and compares it to the
corresponding Stage 2 repaired array. A new results folder is created on every
run; prior Stage 2 outputs are read-only.

Example:
    python scripts/evaluate_repair_impact.py \
        --stage2-dir results/acl_ohlcv_repair_evaluation_20261203
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from acl_tsg.rules import OHLCV_FIELDS  # noqa: E402
from scripts.evaluate_saved_baseline_repair import (  # noqa: E402
    RESULTS_DIR,
    _determine_data_space,
    _load_scaler_metadata,
    _read_stock_source,
    _report_counts,
    _sha256,
    _to_original_units,
    _validate_sequences,
    _verify_run_and_scaler,
)


FIDELITY_WARNING = (
    "Zero supported rule violations establishes validity for those rules only; "
    "it does not prove statistical fidelity, distributional similarity, "
    "temporal fidelity, predictive utility, or privacy."
)


def _path_from_report(value: str) -> Path:
    normalized = value.replace("\\", "/")
    return PROJECT_ROOT / Path(normalized)


def _discover_stage2_dir(value: str | None) -> Path:
    if value:
        path = Path(value)
        path = path if path.is_absolute() else PROJECT_ROOT / path
        if not path.is_dir():
            raise FileNotFoundError(f"Stage 2 results directory not found: {path}")
        return path

    candidates = sorted(
        path for path in RESULTS_DIR.glob("acl_ohlcv_repair_evaluation_*")
        if (path / "comparison_report.json").is_file()
    )
    if not candidates:
        raise FileNotFoundError("No Stage 2 OHLCV repair report was found.")
    return candidates[-1]


def _stats(values: np.ndarray) -> dict[str, float]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size == 0 or not np.isfinite(flat).all():
        raise ValueError("Impact metrics require non-empty finite feature values.")
    return {
        "mean": float(np.mean(flat)),
        "standard_deviation_population_ddof_0": float(np.std(flat, ddof=0)),
        "minimum": float(np.min(flat)),
        "maximum": float(np.max(flat)),
    }


def _feature_metrics(baseline: np.ndarray, repaired: np.ndarray) -> dict[str, Any]:
    if baseline.shape != repaired.shape:
        raise ValueError(
            f"Baseline and repaired arrays must have identical shapes: "
            f"{baseline.shape} != {repaired.shape}."
        )
    if baseline.ndim != 3 or baseline.shape[-1] != len(OHLCV_FIELDS):
        raise ValueError(f"Expected sequence arrays with five OHLCV features; got {baseline.shape}.")
    if not np.isfinite(baseline).all() or not np.isfinite(repaired).all():
        raise ValueError("Baseline and repaired arrays must contain only finite values.")

    before = baseline.reshape((-1, len(OHLCV_FIELDS)))
    after = repaired.reshape((-1, len(OHLCV_FIELDS)))
    difference = after - before
    observations = before.shape[0]
    result: dict[str, Any] = {}

    for index, feature in enumerate(OHLCV_FIELDS):
        baseline_values = before[:, index]
        repaired_values = after[:, index]
        changed = difference[:, index] != 0.0
        changed_count = int(np.count_nonzero(changed))
        result[feature] = {
            "baseline": _stats(baseline_values),
            "repaired": _stats(repaired_values),
            "mean_absolute_change": float(np.mean(np.abs(difference[:, index]))),
            "values_changed": changed_count,
            "values_total": int(observations),
            "percentage_values_changed": float(100.0 * changed_count / observations),
        }
    return result


def _load_and_compare_run(
    run_record: dict[str, Any],
    stage2_dir: Path,
    source_data: np.ndarray,
    source_columns: tuple[str, ...],
) -> dict[str, Any]:
    baseline_path = _path_from_report(run_record["source_generated_file"])
    scaler_path = _path_from_report(run_record["source_scaler_file"])
    repaired_path = stage2_dir / run_record["repaired_output_file"]

    for path in (baseline_path, scaler_path, repaired_path):
        if not path.is_file():
            raise FileNotFoundError(f"Stage 2 comparison input is missing: {path}")
    if _sha256(baseline_path) != run_record["source_generated_sha256"]:
        raise ValueError(f"Baseline array hash differs from the Stage 2 report: {baseline_path}")
    if _sha256(scaler_path) != run_record["source_scaler_sha256"]:
        raise ValueError(f"Scaler hash differs from the Stage 2 report: {scaler_path}")

    generated_normalized = np.load(baseline_path, allow_pickle=False)
    metadata = _load_scaler_metadata(baseline_path.parent)
    scaler, source_description, feature_columns = _verify_run_and_scaler(
        baseline_path.parent, generated_normalized, metadata, source_data
    )
    feature_range = tuple(float(value) for value in metadata["_feature_range"])
    data_space = _determine_data_space(
        generated_normalized,
        metadata["_minimum"],
        metadata["_maximum"],
        feature_range,
    )
    if data_space != run_record["data_space_detected"]:
        raise ValueError(f"Stage 2 data-space label disagrees for {baseline_path.parent.name}.")
    if data_space == "normalized":
        baseline = _to_original_units(
            generated_normalized,
            metadata["_minimum"],
            metadata["_maximum"],
            feature_range,
        )
    elif data_space == "original_units":
        baseline = np.asarray(generated_normalized, dtype=np.float64).copy()
    else:
        raise ValueError(f"Unsupported saved data space: {data_space}")

    repaired = np.load(repaired_path, allow_pickle=False)
    if repaired.shape != baseline.shape:
        raise ValueError(
            f"Repaired artifact shape {repaired.shape} differs from baseline {baseline.shape}."
        )
    if not np.isfinite(repaired).all():
        raise ValueError(f"Repaired artifact contains non-finite values: {repaired_path}")

    baseline_report = _validate_sequences(baseline, feature_columns, float(run_record["price_floor"]))
    repaired_report = _validate_sequences(repaired, feature_columns, float(run_record["price_floor"]))
    if _report_counts(baseline_report) != run_record["raw_baseline"]:
        raise ValueError(f"Baseline rule counts disagree with Stage 2 report: {baseline_path.parent.name}")
    if _report_counts(repaired_report) != run_record["repaired"]:
        raise ValueError(f"Repaired rule counts disagree with Stage 2 report: {repaired_path}")

    metrics = _feature_metrics(baseline, repaired)
    changed_by_feature = {
        feature: metrics[feature]["values_changed"]
        for feature in OHLCV_FIELDS
    }
    if changed_by_feature != run_record["corrected_values_by_feature"]:
        raise ValueError(
            "Per-feature changed-value counts disagree with Stage 2 repair report: "
            f"{baseline_path.parent.name}."
        )

    changed_rows = int(np.count_nonzero(np.any(repaired.reshape((-1, 5)) != baseline.reshape((-1, 5)), axis=1)))
    if changed_rows != int(run_record["corrected_rows"]):
        raise ValueError(f"Changed-row count disagrees with Stage 2 report: {baseline_path.parent.name}.")

    return {
        "source_run": baseline_path.parent.name,
        "baseline_generated_file": str(baseline_path.relative_to(PROJECT_ROOT)),
        "baseline_generated_sha256": run_record["source_generated_sha256"],
        "scaler_file": str(scaler_path.relative_to(PROJECT_ROOT)),
        "scaler_sha256": run_record["source_scaler_sha256"],
        "repaired_file": str(repaired_path.relative_to(PROJECT_ROOT)),
        "repaired_sha256": _sha256(repaired_path),
        "data_space": data_space,
        "evaluation_units": "original source stock units after saved-scaler inverse transform",
        "feature_order": list(feature_columns),
        "feature_order_evidence": source_description,
        "generated_timepoints": int(baseline.reshape((-1, 5)).shape[0]),
        "rule_counts_baseline": _report_counts(baseline_report),
        "rule_counts_repaired": _report_counts(repaired_report),
        "changed_rows": changed_rows,
        "changed_values": int(sum(changed_by_feature.values())),
        "features": metrics,
        "_baseline_array": baseline,
        "_repaired_array": repaired,
    }


def _plot_feature_metrics(features: dict[str, Any], output_path: Path, title: str) -> None:
    figure, axes = plt.subplots(4, len(OHLCV_FIELDS), figsize=(17, 10), squeeze=False)
    figure.suptitle(f"{title}: baseline vs repaired generated stock data", fontsize=15, fontweight="bold")

    for column, feature in enumerate(OHLCV_FIELDS):
        item = features[feature]
        mean_values = [item["baseline"]["mean"], item["repaired"]["mean"]]
        std_values = [
            item["baseline"]["standard_deviation_population_ddof_0"],
            item["repaired"]["standard_deviation_population_ddof_0"],
        ]
        axes[0, column].bar(["baseline", "repaired"], mean_values, color=["#64748b", "#2563eb"])
        axes[0, column].set_title(feature.title())
        axes[0, column].set_ylabel("Mean")
        axes[1, column].bar(["baseline", "repaired"], std_values, color=["#64748b", "#2563eb"])
        axes[1, column].set_ylabel("Std. dev. (ddof=0)")
        axes[2, column].bar(["MAE"], [item["mean_absolute_change"]], color="#d97706")
        axes[2, column].set_ylabel("Repair MAE")
        axes[3, column].bar(
            ["changed"], [item["percentage_values_changed"]], color="#7c3aed"
        )
        axes[3, column].set_ylabel("Values changed (%)")
        axes[3, column].set_ylim(0, 100)

    figure.text(0.5, 0.012, FIDELITY_WARNING, ha="center", va="bottom", fontsize=9, wrap=True)
    figure.tight_layout(rect=(0, 0.055, 1, 0.94))
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _resolve_output_dir(value: str | None) -> Path:
    if value:
        path = Path(value)
        return path if path.is_absolute() else PROJECT_ROOT / path
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return RESULTS_DIR / f"acl_repair_impact_{timestamp}"


def run_impact_evaluation(stage2_dir: Path, output_dir: Path) -> dict[str, Any]:
    stage2_report_path = stage2_dir / "comparison_report.json"
    if not stage2_report_path.is_file():
        raise FileNotFoundError(f"Stage 2 aggregate report missing: {stage2_report_path}")
    stage2_report = json.loads(stage2_report_path.read_text(encoding="utf-8"))
    if not stage2_report.get("runs"):
        raise ValueError("Stage 2 report contains no evaluated runs.")
    if stage2_report.get("scope") != "Rule validity only; no statistical or research-quality comparison.":
        raise ValueError("Unexpected Stage 2 report scope; refusing to infer artifact semantics.")

    source_data, source_columns = _read_stock_source()
    stock_path = PROJECT_ROOT / "data" / "stock_data.csv"
    if stage2_report.get("stock_source_sha256") != _sha256(stock_path):
        raise ValueError("Stock source hash differs from the Stage 2 report.")
    prepared_runs = [
        _load_and_compare_run(record, stage2_dir, source_data, source_columns)
        for record in stage2_report["runs"]
    ]
    first_baseline = prepared_runs[0]["_baseline_array"]
    baseline_arrays_identical = all(
        np.array_equal(first_baseline, item["_baseline_array"])
        for item in prepared_runs[1:]
    )
    repaired_arrays_identical = all(
        np.array_equal(prepared_runs[0]["_repaired_array"], item["_repaired_array"])
        for item in prepared_runs[1:]
    )

    output_dir = output_dir if output_dir.is_absolute() else PROJECT_ROOT / output_dir
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing Stage 3 results: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    # Plot once when baseline data are identical, and state the duplication in
    # the report. Otherwise plot the first run and retain full metrics per run.
    plot_run = prepared_runs[0]
    plot_name = "feature_impact_comparison.png"
    _plot_feature_metrics(
        plot_run["features"],
        output_dir / plot_name,
        title=plot_run["source_run"],
    )

    runs_for_json = []
    for item in prepared_runs:
        report_item = {key: value for key, value in item.items() if not key.startswith("_")}
        runs_for_json.append(report_item)

    report = {
        "evaluation": "Stage 3 per-feature impact of OHLCV feasibility repair",
        "warning": FIDELITY_WARNING,
        "statistics_definition": {
            "standard_deviation": "Population standard deviation (ddof=0).",
            "mean_absolute_change": "Mean absolute difference between inverse-scaled baseline and repaired values.",
            "value_changed": "Exact inequality after both arrays are represented in float64 original units.",
            "percentage_values_changed": "Changed values divided by all generated timepoints for that feature, times 100.",
        },
        "source_stage2_directory": str(stage2_dir.relative_to(PROJECT_ROOT)),
        "source_stage2_report_sha256": _sha256(stage2_report_path),
        "source_stock_csv_sha256": _sha256(PROJECT_ROOT / "data" / "stock_data.csv"),
        "source_stock_columns": list(source_columns),
        "baseline_arrays_identical_across_runs": baseline_arrays_identical,
        "repaired_arrays_identical_across_runs": repaired_arrays_identical,
        "comparison_plot": plot_name,
        "runs": runs_for_json,
    }
    report_path = output_dir / "feature_impact_report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    for item in prepared_runs:
        print(item["source_run"])
        print(
            f"  timepoints: {item['generated_timepoints']}; "
            f"rule violations before/after: "
            f"{item['rule_counts_baseline']['total_rule_violations']}/"
            f"{item['rule_counts_repaired']['total_rule_violations']}"
        )
        for feature in OHLCV_FIELDS:
            values = item["features"][feature]
            print(
                f"  {feature}: mean {values['baseline']['mean']:.8g} -> "
                f"{values['repaired']['mean']:.8g}; "
                f"std {values['baseline']['standard_deviation_population_ddof_0']:.8g} -> "
                f"{values['repaired']['standard_deviation_population_ddof_0']:.8g}; "
                f"MAE {values['mean_absolute_change']:.8g}; "
                f"changed {values['values_changed']}/{values['values_total']} "
                f"({values['percentage_values_changed']:.4f}%)"
            )
    print(f"Warning: {FIDELITY_WARNING}")
    print(f"Saved metrics and plot under: {output_dir}")
    print(f"Metrics report: {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-dir", type=str, help="Stage 2 result directory; defaults to latest.")
    parser.add_argument("--output-dir", type=str, help="New output directory; existing directories are refused.")
    args = parser.parse_args()

    stage2_dir = _discover_stage2_dir(args.stage2_dir)
    output_dir = _resolve_output_dir(args.output_dir)
    run_impact_evaluation(stage2_dir, output_dir)


if __name__ == "__main__":
    main()
