"""Preliminary statistical-fidelity evaluation for a saved ACL-TSG run.

Compares the real chronological held-out segment with baseline and repaired
generated distributions. It does not compute row-aligned prediction error.

Example:
    python scripts/evaluate_statistical_fidelity.py
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy
from scipy.stats import ks_2samp, wasserstein_distance


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from acl_tsg.rules import OHLCV_FIELDS, evaluate_ohlcv  # noqa: E402
from data_loading import load_dataset, load_from_csv  # noqa: E402


DEFAULT_EXPERIMENT = Path("results/acl_tsg_real_stock_validation_20261203")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required report is missing: {path}")
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return result


def _finite_matrix(values: np.ndarray, label: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{label} must be a non-empty 2D feature matrix.")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} contains NaN or infinite values.")
    return array


def _summary(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "standard_deviation_population_ddof_0": float(np.std(array, ddof=0)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


def _distribution_distance(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    real_std = float(np.std(reference, ddof=0))
    distance = float(wasserstein_distance(reference, candidate))
    ks_statistic = float(ks_2samp(reference, candidate).statistic)
    return {
        "wasserstein_1_source_units": distance,
        "wasserstein_1_divided_by_real_test_std": (
            distance / real_std if real_std > 0 else 0.0
        ),
        "kolmogorov_smirnov_d_statistic_descriptive_only": ks_statistic,
    }


def _correlation(matrix: np.ndarray) -> list[list[float]]:
    corr = np.corrcoef(matrix, rowvar=False)
    if not np.isfinite(corr).all():
        raise ValueError("Correlation matrix is undefined for a constant/non-finite feature.")
    return [[float(value) for value in row] for row in corr]


def _correlation_difference(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> tuple[list[list[float]], dict[str, float]]:
    difference = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    off_diagonal = difference[~np.eye(difference.shape[0], dtype=bool)]
    return (
        [[float(value) for value in row] for row in difference],
        {
            "mean_absolute_off_diagonal_difference": float(np.mean(np.abs(off_diagonal))),
            "maximum_absolute_off_diagonal_difference": float(np.max(np.abs(off_diagonal))),
        },
    )


def _lag1_autocorrelation(values: np.ndarray) -> list[float]:
    """Pearson correlation for adjacent levels, excluding generated sequence boundaries."""

    matrix = np.asarray(values, dtype=np.float64)
    left = matrix[:-1]
    right = matrix[1:]
    output: list[float] = []
    for feature in range(matrix.shape[1]):
        if np.std(left[:, feature]) == 0 or np.std(right[:, feature]) == 0:
            output.append(0.0)
        else:
            output.append(float(np.corrcoef(left[:, feature], right[:, feature])[0, 1]))
    return output


def _sequence_lag1_autocorrelation(sequences: np.ndarray) -> list[float]:
    """Pool adjacent pairs inside each generated sequence, never across boundaries."""

    if sequences.ndim != 3 or sequences.shape[1] < 2:
        raise ValueError("Generated sequences need at least two time steps for lag-1 correlation.")
    left = sequences[:, :-1, :].reshape((-1, sequences.shape[-1]))
    right = sequences[:, 1:, :].reshape((-1, sequences.shape[-1]))
    output: list[float] = []
    for feature in range(sequences.shape[-1]):
        if np.std(left[:, feature]) == 0 or np.std(right[:, feature]) == 0:
            output.append(0.0)
        else:
            output.append(float(np.corrcoef(left[:, feature], right[:, feature])[0, 1]))
    return output


def _validation(matrix: np.ndarray, feature_order: Sequence[str], price_floor: float) -> dict[str, Any]:
    names = tuple(name.strip().casefold() for name in feature_order)
    columns = {
        canonical: matrix[:, names.index(canonical)]
        for canonical in OHLCV_FIELDS
    }
    report = evaluate_ohlcv(columns, price_floor=price_floor)
    return {
        "status": report.status.value,
        "rows": report.row_count,
        "invalid_rows": report.invalid_row_count,
        "total_rule_violations": int(sum(item.violation_count for item in report.rules.values())),
        "per_rule": {
            rule_id: {
                "violations": int(item.violation_count),
                "violation_rate": float(item.violation_rate),
            }
            for rule_id, item in report.rules.items()
        },
    }


def _feature_index(feature_order: Sequence[str], feature: str) -> int:
    return tuple(name.strip().casefold() for name in feature_order).index(feature)


def _load_generated(
    run_dir: Path,
    report: Mapping[str, Any],
    feature_order: Sequence[str],
    file_name: str,
) -> tuple[np.ndarray, np.ndarray, Path]:
    path = run_dir / file_name
    if not path.is_file():
        raise FileNotFoundError(f"Generated CSV is missing: {path}")
    frame = pd.read_csv(path, float_precision="round_trip")
    expected_columns = ["sequence_id", "time_step", *feature_order]
    if list(frame.columns) != expected_columns:
        raise ValueError(
            f"Unexpected generated CSV columns in {path}: {list(frame.columns)}; "
            f"expected {expected_columns}."
        )
    sequence_count = int(report["generated_sequences"])
    sequence_length = int(report["sequence_length"])
    expected_rows = sequence_count * sequence_length
    if len(frame) != expected_rows or expected_rows != int(report["generated_timepoints"]):
        raise ValueError(f"Generated row count in {path} disagrees with its run report.")
    sequences = frame[list(feature_order)].to_numpy(dtype=np.float64).reshape(
        (sequence_count, sequence_length, len(feature_order))
    )
    if not np.isfinite(sequences).all():
        raise ValueError(f"Generated CSV contains non-finite feature values: {path}")
    return sequences, sequences.reshape((-1, len(feature_order))), path


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def _fmt(value: float, digits: int = 5) -> str:
    return f"{value:.{digits}g}"


def _make_markdown(report: Mapping[str, Any]) -> str:
    feature_rows = []
    distribution_rows = []
    autocorrelation_rows = []
    feature_order = report["feature_order"]
    for feature in feature_order:
        values = report["features"][feature]
        stats = values["statistics"]
        feature_rows.append([
            feature,
            *[_fmt(stats[dataset]["mean"]) for dataset in ("real_held_out", "baseline_generated", "repaired_generated")],
            *[_fmt(stats[dataset]["standard_deviation_population_ddof_0"]) for dataset in ("real_held_out", "baseline_generated", "repaired_generated")],
            *[
                f"{_fmt(stats[dataset]['minimum'])}–{_fmt(stats[dataset]['maximum'])}"
                for dataset in ("real_held_out", "baseline_generated", "repaired_generated")
            ],
        ])
        distances = values["distribution_distances"]
        distribution_rows.append([
            feature,
            _fmt(distances["real_vs_baseline"]["wasserstein_1_source_units"]),
            _fmt(distances["real_vs_repaired"]["wasserstein_1_source_units"]),
            _fmt(distances["baseline_vs_repaired"]["wasserstein_1_source_units"]),
            _fmt(distances["real_vs_baseline"]["kolmogorov_smirnov_d_statistic_descriptive_only"]),
            _fmt(distances["real_vs_repaired"]["kolmogorov_smirnov_d_statistic_descriptive_only"]),
        ])
        temporal = report["temporal_autocorrelation_lag_1"][feature]
        autocorrelation_rows.append([
            feature,
            _fmt(temporal["real_held_out"]),
            _fmt(temporal["baseline_generated"]),
            _fmt(temporal["repaired_generated"]),
        ])

    violation_rows = []
    for dataset in ("real_held_out", "baseline_generated", "repaired_generated"):
        result = report["rule_violations"][dataset]
        violation_rows.append([
            dataset.replace("_", " "),
            result["rows"],
            result["invalid_rows"],
            result["total_rule_violations"],
            result["status"].upper(),
        ])

    correlation_rows = []
    for comparison, summary in report["correlation_difference_summaries"].items():
        correlation_rows.append([
            comparison.replace("_", " "),
            _fmt(summary["mean_absolute_off_diagonal_difference"]),
            _fmt(summary["maximum_absolute_off_diagonal_difference"]),
        ])

    run = report["experiment"]
    lines = [
        "# Preliminary one-epoch statistical fidelity evaluation",
        "",
        "## Scope and sample sizes",
        "",
        "This is a preliminary descriptive evaluation of one fixed-seed, one-epoch TimeGAN run. "
        "It compares distributions and statistical properties; it does not calculate row-by-row "
        "prediction error against held-out observations.",
        "",
        f"- Real reference: **{report['sample_sizes']['real_held_out_rows']:,}** chronological held-out rows.",
        f"- Baseline generated: **{report['sample_sizes']['baseline_generated_timepoints']:,}** timepoints "
        f"({report['sample_sizes']['generated_sequences']:,} sequences × {report['sample_sizes']['sequence_length']} steps).",
        f"- Repaired generated: **{report['sample_sizes']['repaired_generated_timepoints']:,}** timepoints.",
        f"- Feature order and units: `{', '.join(report['feature_order'])}`, original stock CSV units.",
        f"- Training: {run['epochs']} epoch, seed {run['seed']}; source file row order defines chronology.",
        "",
        "The CSV has no date column; the held-out segment is selected by the saved chronological row split. "
        "Generated timepoints are grouped into sequences, so marginal distances and correlations are descriptive, not independent-sample inference.",
        "",
        "## Feature statistics",
        "",
        _markdown_table(
            ["Feature", "Real mean", "Baseline mean", "Repaired mean", "Real SD", "Baseline SD", "Repaired SD", "Real min–max", "Baseline min–max", "Repaired min–max"],
            feature_rows,
        ),
        "",
        "## Marginal distribution distances",
        "",
        "Wasserstein-1 values are in source units. KS D is shown as a descriptive empirical-CDF distance; no p-values are used.",
        "",
        _markdown_table(
            ["Feature", "W1 real↔baseline", "W1 real↔repaired", "W1 baseline↔repaired", "KS D real↔baseline", "KS D real↔repaired"],
            distribution_rows,
        ),
        "",
        "## Contemporaneous feature correlation",
        "",
        "The JSON report contains all three Pearson correlation matrices and their element-wise difference matrices. "
        "The table summarizes off-diagonal differences:",
        "",
        _markdown_table(["Comparison (left − right)", "Mean absolute off-diagonal Δ", "Maximum absolute off-diagonal Δ"], correlation_rows),
        "",
        "## Lag-1 temporal autocorrelation",
        "",
        "Pearson correlation of adjacent feature levels. Generated pairs do not cross sequence boundaries.",
        "",
        _markdown_table(["Feature", "Real held-out", "Baseline generated", "Repaired generated"], autocorrelation_rows),
        "",
        "## OHLCV feasibility",
        "",
        _markdown_table(["Dataset", "Rows", "Invalid rows", "Total rule violations", "Status"], violation_rows),
        "",
        f"The feasibility repair changed {report['repair_impact']['changed_rows']:,} rows and "
        f"{report['repair_impact']['changed_values']:,} values. The Low-feature repair MAE was "
        f"{_fmt(report['repair_impact']['feature_mae']['Low'])} source units; this impact is retained in the statistics above.",
        "",
        "## Interpretation limits",
        "",
        "Passing OHLCV rules establishes feasibility for the supported rules only. It does not establish statistical fidelity. "
        "Per-feature Wasserstein distances can move in different directions after repair; correlation and lag-1 changes are reported separately. "
        "This single one-epoch run does not support claims of overall improvement, superiority, or generalization.",
        "",
        f"Source experiment: `{report['source_experiment_directory']}`. Baseline file: `{report['source_files']['baseline_generated_csv']}`. "
        f"Repaired file: `{report['source_files']['repaired_generated_csv']}`.",
        "",
    ]
    return "\n".join(lines)


def evaluate(
    experiment_dir: Path,
    primary_run_name: str,
    repeat_run_name: str,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing statistical-fidelity results: {output_dir}")

    primary_dir = experiment_dir / primary_run_name
    repeat_dir = experiment_dir / repeat_run_name
    run_report = _read_json(primary_dir / "comparison_report.json")
    run_config = _read_json(primary_dir / "configuration.json")
    repeat_report = _read_json(repeat_dir / "comparison_report.json")

    feature_order = tuple(run_report["feature_order"])
    canonical_features = tuple(name.strip().casefold() for name in feature_order)
    if len(feature_order) != len(OHLCV_FIELDS) or set(canonical_features) != set(OHLCV_FIELDS):
        raise ValueError(f"Expected the five supported OHLCV features; got {feature_order}.")
    if tuple(repeat_report.get("feature_order", ())) != feature_order:
        raise ValueError("Primary and repeat runs have different feature orders.")

    baseline_sequences, baseline_matrix, baseline_path = _load_generated(
        primary_dir, run_report, feature_order, "baseline_generated.csv"
    )
    repaired_sequences, repaired_matrix, repaired_path = _load_generated(
        primary_dir, run_report, feature_order, "repaired_generated.csv"
    )
    repeat_baseline_path = repeat_dir / "baseline_generated.csv"
    repeat_repaired_path = repeat_dir / "repaired_generated.csv"
    if not repeat_baseline_path.is_file() or not repeat_repaired_path.is_file():
        raise FileNotFoundError("Repeat run is missing its generated CSV outputs.")

    source_path = _resolve_project_path(run_report["source_csv"])
    source_values = load_dataset(source_path)
    source_frame = load_from_csv(source_path)
    names_lower = [str(name).strip().casefold() for name in source_frame.columns]
    positions = [names_lower.index(name.casefold()) for name in feature_order]
    selected_source = source_frame.iloc[:, positions].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    if source_values.shape != selected_source.shape or not np.array_equal(source_values, selected_source):
        raise ValueError("Loaded source feature values/order disagree with the saved experiment feature order.")
    if not np.isfinite(source_values).all():
        raise ValueError("Real stock source contains non-finite feature values.")

    train_ratio = float(run_config["train_ratio"])
    validation_ratio = float(run_config["validation_ratio"])
    train_end = int(len(source_values) * train_ratio)
    heldout_start = int(len(source_values) * (train_ratio + validation_ratio))
    real_test = _finite_matrix(source_values[heldout_start:], "Real chronological held-out segment")
    expected_real_rows = int(run_report["split"]["test_rows"])
    if len(real_test) != expected_real_rows:
        raise ValueError(f"Held-out rows {len(real_test)} differ from saved split {expected_real_rows}.")

    real_stats = {
        feature: _summary(real_test[:, index])
        for index, feature in enumerate(feature_order)
    }
    baseline_stats = {
        feature: _summary(baseline_matrix[:, index])
        for index, feature in enumerate(feature_order)
    }
    repaired_stats = {
        feature: _summary(repaired_matrix[:, index])
        for index, feature in enumerate(feature_order)
    }

    feature_results: dict[str, Any] = {}
    for index, feature in enumerate(feature_order):
        real_values = real_test[:, index]
        baseline_values = baseline_matrix[:, index]
        repaired_values = repaired_matrix[:, index]
        distances = {
            "real_vs_baseline": _distribution_distance(real_values, baseline_values),
            "real_vs_repaired": _distribution_distance(real_values, repaired_values),
            "baseline_vs_repaired": {
                "wasserstein_1_source_units": float(wasserstein_distance(baseline_values, repaired_values)),
                "kolmogorov_smirnov_d_statistic_descriptive_only": float(
                    ks_2samp(baseline_values, repaired_values).statistic
                ),
            },
        }
        baseline_distance = distances["real_vs_baseline"]["wasserstein_1_source_units"]
        repaired_distance = distances["real_vs_repaired"]["wasserstein_1_source_units"]
        direction = (
            "closer" if repaired_distance < baseline_distance
            else "farther" if repaired_distance > baseline_distance
            else "unchanged"
        )
        feature_results[feature] = {
            "statistics": {
                "real_held_out": real_stats[feature],
                "baseline_generated": baseline_stats[feature],
                "repaired_generated": repaired_stats[feature],
            },
            "distribution_distances": distances,
            "repaired_marginal_wasserstein_direction_vs_baseline": direction,
        }

    correlations = {
        "real_held_out": _correlation(real_test),
        "baseline_generated": _correlation(baseline_matrix),
        "repaired_generated": _correlation(repaired_matrix),
    }
    corr_baseline_real, corr_baseline_real_summary = _correlation_difference(
        correlations["baseline_generated"], correlations["real_held_out"]
    )
    corr_repaired_real, corr_repaired_real_summary = _correlation_difference(
        correlations["repaired_generated"], correlations["real_held_out"]
    )
    corr_repaired_baseline, corr_repaired_baseline_summary = _correlation_difference(
        correlations["repaired_generated"], correlations["baseline_generated"]
    )

    real_lag1 = _lag1_autocorrelation(real_test)
    baseline_lag1 = _sequence_lag1_autocorrelation(baseline_sequences)
    repaired_lag1 = _sequence_lag1_autocorrelation(repaired_sequences)
    temporal = {
        feature: {
            "real_held_out": real_lag1[index],
            "baseline_generated": baseline_lag1[index],
            "repaired_generated": repaired_lag1[index],
            "repaired_minus_baseline": repaired_lag1[index] - baseline_lag1[index],
        }
        for index, feature in enumerate(feature_order)
    }

    price_floor = float(run_config["price_floor"])
    real_validation = _validation(real_test, feature_order, price_floor)
    baseline_validation = _validation(baseline_matrix, feature_order, price_floor)
    repaired_validation = _validation(repaired_matrix, feature_order, price_floor)
    for name, recomputed, saved in (
        ("baseline", baseline_validation, run_report["rule_counts_baseline"]),
        ("repaired", repaired_validation, run_report["rule_counts_repaired"]),
    ):
        if recomputed["total_rule_violations"] != saved["total_rule_violations"]:
            raise ValueError(f"Recomputed {name} rule counts disagree with saved experiment report.")

    baseline_identical = baseline_path.read_bytes() == repeat_baseline_path.read_bytes()
    repaired_identical = repaired_path.read_bytes() == repeat_repaired_path.read_bytes()
    feature_mae = {
        feature: float(run_report["features"][feature.casefold()]["mean_absolute_change"])
        for feature in feature_order
    }
    report: dict[str, Any] = {
        "evaluation": "Preliminary one-epoch statistical-fidelity comparison of real held-out, baseline-generated, and repaired-generated stock data",
        "experiment_label": "PRELIMINARY ONE-EPOCH EVALUATION",
        "method": {
            "comparison_type": "Empirical distribution and statistical-property comparison; no row-by-row prediction error",
            "real_reference": "Chronological held-out segment selected by the saved Stage 4 split; no fitting or scaling on held-out data",
            "feature_order": list(feature_order),
            "units": "Original stock CSV units. Generated data are read after the saved train-only scaler inverse transform.",
            "distribution_metrics": "Empirical Wasserstein-1 in source units and descriptive two-sample KS D statistic; no p-values or inferential claims",
            "correlation": "Contemporaneous Pearson correlation across features",
            "temporal_autocorrelation": "Pearson correlation of adjacent feature levels; generated pairs pooled within each sequence, excluding sequence boundaries",
            "correlation_difference_sign": "left dataset minus right dataset",
            "chronology_note": "Input CSV row order defines chronology; the stock CSV has no explicit date column.",
        },
        "feature_order": list(feature_order),
        "source_experiment_directory": experiment_dir.relative_to(PROJECT_ROOT).as_posix(),
        "source_files": {
            "real_stock_csv": source_path.relative_to(PROJECT_ROOT).as_posix(),
            "real_stock_csv_sha256": _sha256(source_path),
            "baseline_generated_csv": baseline_path.relative_to(PROJECT_ROOT).as_posix(),
            "baseline_generated_csv_sha256": _sha256(baseline_path),
            "repaired_generated_csv": repaired_path.relative_to(PROJECT_ROOT).as_posix(),
            "repaired_generated_csv_sha256": _sha256(repaired_path),
            "repeat_baseline_generated_csv": repeat_baseline_path.relative_to(PROJECT_ROOT).as_posix(),
            "repeat_repaired_generated_csv": repeat_repaired_path.relative_to(PROJECT_ROOT).as_posix(),
        },
        "experiment": {
            "epochs": int(run_config["epochs"]),
            "seed": int(run_config["seed"]),
            "sequence_length": int(run_config["sequence_length"]),
            "hidden_dim": int(run_config["hidden_dim"]),
            "batch_size": int(run_config["batch_size"]),
            "device": run_config["device"],
            "execution_time_seconds": float(run_report["execution_time_seconds"]),
            "repeat_execution_time_seconds": float(repeat_report["execution_time_seconds"]),
            "baseline_csv_byte_identical_to_repeat": baseline_identical,
            "repaired_csv_byte_identical_to_repeat": repaired_identical,
        },
        "sample_sizes": {
            "real_source_rows": int(len(source_values)),
            "real_held_out_rows": int(len(real_test)),
            "baseline_generated_timepoints": int(len(baseline_matrix)),
            "repaired_generated_timepoints": int(len(repaired_matrix)),
            "generated_sequences": int(baseline_sequences.shape[0]),
            "sequence_length": int(baseline_sequences.shape[1]),
            "train_rows_excluded_from_real_reference": int(train_end),
            "validation_rows_excluded_from_real_reference": int(heldout_start - train_end),
        },
        "features": feature_results,
        "correlation_matrices": correlations,
        "correlation_difference_matrices": {
            "baseline_minus_real_held_out": corr_baseline_real,
            "repaired_minus_real_held_out": corr_repaired_real,
            "repaired_minus_baseline": corr_repaired_baseline,
        },
        "correlation_difference_summaries": {
            "baseline_minus_real_held_out": corr_baseline_real_summary,
            "repaired_minus_real_held_out": corr_repaired_real_summary,
            "repaired_minus_baseline": corr_repaired_baseline_summary,
        },
        "temporal_autocorrelation_lag_1": temporal,
        "rule_violations": {
            "real_held_out": real_validation,
            "baseline_generated": baseline_validation,
            "repaired_generated": repaired_validation,
        },
        "repair_impact": {
            "changed_rows": int(run_report["repair_impact"]["changed_rows"]),
            "changed_values": int(run_report["repair_impact"]["changed_values"]),
            "percentage_violations_removed": run_report["repair_impact"]["percentage_violations_removed"],
            "feature_mae": feature_mae,
            "low_feature_mae_source_units": feature_mae.get("Low"),
        },
        "interpretation": {
            "feasibility_is_not_fidelity": "Zero repaired OHLCV violations establish feasibility only; they do not establish distributional or temporal fidelity.",
            "preliminary_scope": "This is a single one-epoch experiment. Per-feature distances can move in different directions; no overall improvement, superiority, or generalization claim is made.",
            "sample_dependence": "Generated observations are grouped in sequences and held-out real observations are chronological; reported metrics are descriptive and no significance testing is claimed.",
        },
        "software_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
    }

    markdown = _make_markdown(report)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)
    json_path = output_dir / "statistical_fidelity_report.json"
    markdown_path = output_dir / "statistical_fidelity_report.md"
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(markdown, encoding="utf-8")
    print(f"Real held-out rows: {len(real_test)}; generated timepoints: {len(baseline_matrix)}")
    print(
        "Violations baseline/repaired: "
        f"{baseline_validation['total_rule_violations']}/"
        f"{repaired_validation['total_rule_violations']}"
    )
    print(f"Saved report: {json_path}")
    print(f"Saved Markdown: {markdown_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", default=str(DEFAULT_EXPERIMENT))
    parser.add_argument("--primary-run", default="run_seed42_first")
    parser.add_argument("--repeat-run", default="run_seed42_repeat")
    parser.add_argument("--output-dir", help="New results directory; existing paths are refused.")
    args = parser.parse_args()

    experiment_dir = _resolve_project_path(args.experiment_dir)
    if args.output_dir:
        output_dir = _resolve_project_path(args.output_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = PROJECT_ROOT / "results" / f"acl_tsg_statistical_fidelity_{stamp}"
    evaluate(experiment_dir, args.primary_run, args.repeat_run, output_dir)


if __name__ == "__main__":
    main()
