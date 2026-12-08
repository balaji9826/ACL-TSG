"""Evaluate saved return-feature ACL-TSG output without retraining TimeGAN."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from acl_tsg.fidelity import (  # noqa: E402
    OHLCV_FEATURES,
    RETURN_FEATURES,
    concatenate_groups,
    evaluate_phase2_fidelity,
    rolling_volatility_groups,
    sequence_transition_groups,
)
from acl_tsg.rules import evaluate_ohlcv  # noqa: E402
from data_loading import load_from_csv  # noqa: E402


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _load_sequences(path: Path, feature_order: tuple[str, ...], expected_length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    normalized = {str(column).strip().casefold(): column for column in frame.columns}
    required = ("sequence_id", "time_step", *feature_order)
    missing = [column for column in required if column not in normalized]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}.")

    sequence_ids = pd.to_numeric(frame[normalized["sequence_id"]], errors="raise").to_numpy()
    time_steps = pd.to_numeric(frame[normalized["time_step"]], errors="raise").to_numpy()
    feature_values = frame[[normalized[name] for name in feature_order]].apply(
        pd.to_numeric, errors="raise"
    ).to_numpy(dtype=np.float64)
    if not np.isfinite(feature_values).all():
        raise ValueError(f"{path} contains non-finite feature values.")

    ordered = pd.DataFrame({"sequence_id": sequence_ids, "time_step": time_steps})
    for index, name in enumerate(feature_order):
        ordered[name] = feature_values[:, index]
    ordered = ordered.sort_values(["sequence_id", "time_step"], kind="stable")
    ids = np.sort(ordered["sequence_id"].unique())
    grouped = []
    for sequence_id in ids:
        group = ordered.loc[ordered["sequence_id"] == sequence_id]
        steps = group["time_step"].to_numpy()
        if len(group) != expected_length or not np.array_equal(steps, np.arange(expected_length)):
            raise ValueError(f"{path} has an incomplete or malformed sequence {sequence_id}.")
        grouped.append(group[list(feature_order)].to_numpy(dtype=np.float64))
    if not grouped:
        raise ValueError(f"{path} contains no generated sequences.")
    return np.stack(grouped), ids, np.arange(expected_length)


def _validate_rows(values: np.ndarray) -> dict[str, object]:
    columns = {name: values[:, index] for index, name in enumerate(OHLCV_FEATURES)}
    report = evaluate_ohlcv(columns)
    return {
        "rows": int(report.row_count),
        "invalid_rows": int(report.invalid_row_count),
        "total_rule_violations": int(sum(item.violation_count for item in report.rules.values())),
        "status": report.status.value,
    }


def _plot_level_ecdfs(levels: dict[str, np.ndarray], output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for index, feature in enumerate(OHLCV_FEATURES):
        axis = axes.flat[index]
        for label, matrix in levels.items():
            values = np.sort(matrix[:, index])
            y = np.arange(1, len(values) + 1) / len(values)
            axis.plot(values, y, label=label, linewidth=1.5)
        axis.set_title(feature.title())
        axis.set_xlabel("Source units")
        axis.set_ylabel("Empirical CDF")
        axis.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("OHLCV level distributions")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _plot_return_histograms(returns: dict[str, np.ndarray], output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for index, feature in enumerate(RETURN_FEATURES):
        axis = axes.flat[index]
        for label, matrix in returns.items():
            axis.hist(matrix[:, index], bins=45, density=True, histtype="step", linewidth=1.5, label=label)
        axis.set_title(feature.replace("_", " ").title())
        axis.set_xlabel("Log return / log-volume change")
        axis.set_ylabel("Density")
        axis.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Within-sequence return distributions")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _plot_autocorrelation(report: dict, output: Path, max_lag: int) -> None:
    datasets = ("real_training", "real_test", "synthetic_baseline", "synthetic_repaired")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    lags = np.arange(1, max_lag + 1)
    for index, feature in enumerate(RETURN_FEATURES):
        axis = axes.flat[index]
        for dataset in datasets:
            values = report["autocorrelation"]["returns"][dataset][feature]
            y = [values.get(f"lag_{lag}") for lag in lags]
            axis.plot(lags, [np.nan if value is None else value for value in y], marker="o", label=dataset)
        axis.set_title(feature.replace("_", " ").title())
        axis.set_xlabel("Lag")
        axis.set_ylabel("Pearson autocorrelation")
        axis.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Return autocorrelation (sequence boundaries excluded)")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _plot_correlations(report: dict, output: Path) -> None:
    datasets = ("real_training", "real_test", "synthetic_baseline", "synthetic_repaired")
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    for column, dataset in enumerate(datasets):
        for row, mode in enumerate(("levels", "returns")):
            matrix = np.asarray(report["cross_feature_correlation"][mode]["matrices"][dataset], dtype=np.float64)
            image = axes[row, column].imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
            feature_names = OHLCV_FEATURES if mode == "levels" else RETURN_FEATURES
            ticks = [name.replace("_", "\n") for name in feature_names]
            axes[row, column].set_xticks(range(5), ticks, fontsize=7)
            axes[row, column].set_yticks(range(5), ticks, fontsize=7)
            axes[row, column].set_title(f"{dataset.replace('_', ' ').title()}\n{mode.title()}")
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.75, label="Pearson r")
    fig.suptitle("Cross-feature correlation matrices")
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_volatility(return_groups: dict[str, tuple[np.ndarray, ...]], output: Path, window: int) -> None:
    datasets = ("real_training", "real_test", "synthetic_baseline", "synthetic_repaired")
    volatility = {
        name: np.concatenate(rolling_volatility_groups(return_groups[name], window), axis=0)
        for name in datasets
    }
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for index, feature in enumerate(RETURN_FEATURES):
        axis = axes.flat[index]
        axis.boxplot([volatility[name][:, index] for name in datasets], tick_labels=[name.replace("_", "\n") for name in datasets], showfliers=False)
        axis.set_title(feature.replace("_", " ").title())
        axis.set_ylabel(f"Rolling SD ({window} transitions)")
        axis.grid(axis="y", alpha=0.2)
    axes.flat[-1].axis("off")
    fig.suptitle("Rolling return volatility")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _plot_predictive_utility(report: dict, output: Path) -> None:
    scores = report["predictive_utility"]["metrics"]
    methods = ("zero_return_reference", "trtr_real_training", "tstr_synthetic_baseline", "tstr_synthetic_repaired")
    x = np.arange(len(RETURN_FEATURES))
    width = 0.19
    fig, axis = plt.subplots(figsize=(13, 6))
    for offset, method in enumerate(methods):
        values = [
            scores[method]["features"][feature]["rmse_over_test_standard_deviation"]
            for feature in RETURN_FEATURES
        ]
        axis.bar(x + (offset - 1.5) * width, values, width, label=method.replace("_", " "))
    axis.set_xticks(x, [feature.replace("_", " ") for feature in RETURN_FEATURES])
    axis.set_ylabel("Held-out next-step RMSE / feature SD")
    axis.set_title("Fixed Ridge TSTR/TRTR predictive utility benchmark")
    axis.legend(fontsize=8)
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _plot_temporal_diversity(report: dict, output: Path) -> None:
    metrics = report["temporal_diversity"]["statistics"]
    names = tuple(metrics)
    ranks = [metrics[name]["effective_covariance_rank"] for name in names]
    distances = [metrics[name]["mean_standardized_adjacent_transition_distance"] for name in names]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(names, ranks)
    axes[0].set_ylabel("Effective covariance rank")
    axes[0].set_title("Return-window embedding rank")
    axes[1].bar(names, distances)
    axes[1].set_ylabel("Mean standardized L2 distance")
    axes[1].set_title("Adjacent transition diversity")
    for axis in axes:
        axis.tick_params(axis="x", rotation=25)
        axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run_evaluation(experiment_dir: Path, dataset_path: Path | None, output_dir: Path | None) -> dict:
    started = time.perf_counter()
    experiment_dir = experiment_dir.resolve()
    configuration = _read_json(experiment_dir / "configuration.json")
    saved_report = _read_json(experiment_dir / "comparison_report.json")
    scaler_info = _read_json(experiment_dir / "scaler_information.json")

    feature_order = tuple(str(name).strip().casefold() for name in configuration.get("feature_order", ()))
    if feature_order != OHLCV_FEATURES:
        raise ValueError(f"Saved feature order {feature_order} does not match the evaluator's OHLCV order.")
    if tuple(str(name).strip().casefold() for name in scaler_info.get("feature_order", ())) != feature_order:
        raise ValueError("Saved configuration and scaler feature orders differ.")
    if scaler_info.get("fit_split") != "training only":
        raise ValueError("The saved scaler metadata does not state that fitting used training data only.")

    if dataset_path is None:
        dataset_path = _resolve_project_path(configuration["input_csv"])
    else:
        dataset_path = dataset_path.resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(dataset_path)
    source_hash = _sha256(dataset_path)
    expected_hash = saved_report.get("source_csv_sha256")
    if not expected_hash or source_hash != expected_hash:
        raise ValueError("Dataset SHA-256 does not match the saved experiment report.")

    frame = load_from_csv(dataset_path)
    columns = {str(name).strip().casefold(): name for name in frame.columns}
    if any(name not in columns for name in feature_order):
        raise ValueError("The source CSV is missing one or more saved OHLCV features.")
    source = frame[[columns[name] for name in feature_order]].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(source).all():
        raise ValueError("Source data contains non-finite OHLCV values.")

    train_ratio = float(configuration["train_ratio"])
    validation_ratio = float(configuration["validation_ratio"])
    train_end = int(len(source) * train_ratio)
    validation_end = int(len(source) * (train_ratio + validation_ratio))
    split = saved_report.get("split", {})
    expected_split = {
        "training_rows": train_end,
        "validation_rows": validation_end - train_end,
        "test_rows": len(source) - validation_end,
    }
    if any(int(split.get(key, -1)) != value for key, value in expected_split.items()):
        raise ValueError(f"Saved split metadata does not match source rows and configuration: {expected_split}.")

    sequence_length = int(configuration["sequence_length"])
    baseline, baseline_ids, baseline_steps = _load_sequences(
        experiment_dir / "baseline_generated.csv", feature_order, sequence_length
    )
    repaired, repaired_ids, repaired_steps = _load_sequences(
        experiment_dir / "repaired_generated.csv", feature_order, sequence_length
    )
    if not np.array_equal(baseline_ids, repaired_ids) or not np.array_equal(baseline_steps, repaired_steps):
        raise ValueError("Baseline and repaired sequence layouts differ.")
    if len(baseline) != int(saved_report.get("generated_sequences", -1)):
        raise ValueError("Saved generated sequence count does not match the CSV files.")
    if baseline.shape[0] * baseline.shape[1] != int(saved_report.get("generated_timepoints", -1)):
        raise ValueError("Saved generated timepoint count does not match the CSV files.")
    if int(scaler_info.get("fit_rows", -1)) != train_end:
        raise ValueError("Scaler fit row count does not match the chronological training split.")

    real_training = source[:train_end]
    # The validation segment remains excluded; held-out test begins at validation_end.
    real_test = source[validation_end:]
    metrics = evaluate_phase2_fidelity(real_training, real_test, baseline, repaired)

    from acl_tsg.fidelity import (
        RETURN_FEATURES,
        concatenate_groups,
        sequence_transition_groups,
        transition_features,
    )

    level_data = {
        "real_training": real_training,
        "real_test": real_test,
        "synthetic_baseline": baseline.reshape(-1, 5),
        "synthetic_repaired": repaired.reshape(-1, 5),
    }
    return_groups = {
        "real_training": (transition_features(real_training),),
        "real_test": (transition_features(real_test),),
        "synthetic_baseline": sequence_transition_groups(baseline, "Baseline sequences"),
        "synthetic_repaired": sequence_transition_groups(repaired, "Repaired sequences"),
    }
    return_data = {
        name: concatenate_groups(groups, name)
        for name, groups in return_groups.items()
    }

    root = PROJECT_ROOT / "results"
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = root / f"phase2_fidelity_return_stock_seed42_{stamp}"
    elif not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing evaluation directory: {output_dir}")

    plot_names = {
        "level_distributions": "level_distribution_ecdfs.png",
        "return_distributions": "return_distribution_histograms.png",
        "return_autocorrelation": "return_autocorrelation.png",
        "cross_feature_correlations": "cross_feature_correlations.png",
        "rolling_volatility": "rolling_volatility.png",
        "predictive_utility": "predictive_utility.png",
        "temporal_diversity": "temporal_diversity.png",
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    _plot_level_ecdfs(level_data, output_dir / plot_names["level_distributions"])
    _plot_return_histograms(return_data, output_dir / plot_names["return_distributions"])
    _plot_autocorrelation(metrics, output_dir / plot_names["return_autocorrelation"], max_lag=5)
    _plot_correlations(metrics, output_dir / plot_names["cross_feature_correlations"])
    _plot_volatility(return_groups, output_dir / plot_names["rolling_volatility"], window=5)
    _plot_predictive_utility(metrics, output_dir / plot_names["predictive_utility"])
    _plot_temporal_diversity(metrics, output_dir / plot_names["temporal_diversity"])

    validation = {
        name: _validate_rows(matrix.reshape(-1, 5) if matrix.ndim == 3 else matrix)
        for name, matrix in {
            "real_training": real_training,
            "real_test": real_test,
            "synthetic_baseline": baseline,
            "synthetic_repaired": repaired,
        }.items()
    }
    report = {
        "evaluation": "ACL-TSG Phase 2 statistical and temporal fidelity",
        "generated_at_local": datetime.now().astimezone().isoformat(),
        "output_directory": str(output_dir),
        "experiment_directory": str(experiment_dir),
        "source_dataset": str(dataset_path),
        "source_dataset_sha256": source_hash,
        "saved_experiment": {
            "configuration": configuration,
            "split": expected_split,
            "scaler_fit_rows": int(scaler_info["fit_rows"]),
            "transformed_feature_order": scaler_info.get("transformed_feature_order"),
            "anchor_policy": scaler_info.get("anchor_policy"),
            "existing_training_seconds": saved_report.get("training_time_seconds"),
            "existing_execution_seconds": saved_report.get("execution_time_seconds"),
            "existing_baseline_rule_violations": saved_report["rule_counts_baseline"]["total_rule_violations"],
            "existing_repaired_rule_violations": saved_report["rule_counts_repaired"]["total_rule_violations"],
            "existing_repair_impact": saved_report.get("repair_impact"),
            "generated_sequences": int(saved_report["generated_sequences"]),
            "generated_timepoints": int(saved_report["generated_timepoints"]),
        },
        "dataset_policy": {
            "feature_order": list(OHLCV_FEATURES),
            "level_units": "Original OHLCV source units from stock_data.csv.",
            "real_training_row_interval": [0, train_end],
            "validation_row_interval_excluded": [train_end, validation_end],
            "real_test_row_interval": [validation_end, len(source)],
            "chronology": "Source CSV row order is used; actual date direction cannot be checked because the source has no date column.",
            "synthetic_layout": "Saved sequence_id/time_step ordering checked; rows are not joined across sequence boundaries.",
        },
        "rule_validation": validation,
        "metrics": metrics,
        "limitations": [
            "This evaluation does not retrain TimeGAN and does not modify existing experiment files.",
            "Synthetic reconstruction anchor closes are not stored. All sequence rows are used for level metrics, but each sequence's first row is excluded from transition, volatility, autocorrelation, diversity, and predictive metrics.",
            "Price return features are log(current OHLC / previous Close); Volume temporal change is difference in log1p(Volume). The trained model used log1p(Volume) levels, so the predictive task is a fixed evaluation benchmark rather than a direct replay of the training target.",
            "Validation rows are excluded from the real-data reference and are not used to tune metric parameters.",
            "Real train and test are chronological source segments; synthetic samples are grouped generated sequences. Distribution distances are descriptive and no significance claim is made.",
            "Temporal effective rank depends on the selected return-window embedding and is not a universal measure of diversity.",
            "Predictive utility is a single fixed Ridge TSTR/TRTR one-step return benchmark with context length 3, not a full downstream utility study.",
            "One saved experiment, one seed, and five training epochs are insufficient to establish generalization or research superiority.",
        ],
        "plots": plot_names,
        "evaluation_execution_seconds": float(time.perf_counter() - started),
    }
    report_path = output_dir / "statistical_temporal_fidelity_report.json"
    report["report_file"] = str(report_path)
    with report_path.open("w", encoding="utf-8", newline="\n") as target:
        json.dump(report, target, indent=2, sort_keys=True, allow_nan=False)
        target.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", default="results/return_stock_seed42_20261203")
    parser.add_argument("--dataset", help="Defaults to the CSV recorded in the experiment configuration.")
    parser.add_argument("--output-dir", help="New output directory; an existing directory is refused.")
    args = parser.parse_args()

    experiment_dir = _resolve_project_path(args.experiment_dir)
    dataset_path = _resolve_project_path(args.dataset) if args.dataset else None
    output_dir = _resolve_project_path(args.output_dir) if args.output_dir else None
    report = run_evaluation(experiment_dir, dataset_path, output_dir)
    print(f"Evaluation report: {report['report_file']}")
    print(
        "Generated sequences/timepoints: "
        f"{report['saved_experiment']['generated_sequences']}/"
        f"{report['saved_experiment']['generated_timepoints']}"
    )
    print(f"Baseline violations: {report['saved_experiment']['existing_baseline_rule_violations']}")
    print(f"Repaired violations: {report['saved_experiment']['existing_repaired_rule_violations']}")
    print(f"Execution time: {report['evaluation_execution_seconds']:.3f}s")


if __name__ == "__main__":
    main()
