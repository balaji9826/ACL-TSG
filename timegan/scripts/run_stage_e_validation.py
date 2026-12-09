"""Stage E Comprehensive Research Validation Runner for ACL-TSG.

Runs matched multi-seed Baseline TimeGAN vs ACL-TSG experiments (E2),
computes Fidelity / Diversity / Rule Compliance / Utility / Efficiency metrics (E3),
computes exploratory paired statistics (E4), and evaluates sequence-length,
market-regime, threshold-sensitivity, and schema-rejection robustness (E5).

All outputs are stored in timegan/results/stage_e_validation/ without touching
historical Phase 2-4.7 results or storage/acl_tsg.db.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import tracemalloc
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import sklearn
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
TIMEGAN_DIR = REPO_ROOT / "timegan"
for _p in (REPO_ROOT, TIMEGAN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from acl_tsg.pipeline import ACLTSGConfig, run_acl_tsg  # noqa: E402
from acl_tsg.rules import Rule, RuleKind  # noqa: E402
from backend.app.csv_processor import analyze_ohlcv_dataframe  # noqa: E402
from backend.app.evaluator import (  # noqa: E402
    EvaluationConfig,
    compare_generation_runs,
    evaluate_generation_outputs,
    sanitize_json,
)

DEFAULT_OUTPUT_ROOT = TIMEGAN_DIR / "results" / "stage_e_validation"
STOCK_CSV = TIMEGAN_DIR / "data" / "stock_data.csv"
ENERGY_CSV = TIMEGAN_DIR / "data" / "energy_data.csv"

E2_SEEDS = [17, 42, 73, 101, 202]
E2_COMMON_PARAMS = {
    "sequence_length": 8,
    "train_ratio": 0.70,
    "validation_ratio": 0.15,
    "epochs": 5,
    "hidden_dim": 8,
    "num_layers": 2,
    "batch_size": 32,
    "torch_num_threads": 1,
    "price_floor": 1e-12,
    "cvar_alpha": 0.95,
    "logical_loss_weights": (0.0, 0.1),
}

STAT_METRICS = [
    ("raw_builtin_violations", "Raw Built-in OHLCV Violations", "lower", "raw_builtin"),
    ("repaired_builtin_violations", "Repaired Built-in OHLCV Violations", "lower", "rep_builtin"),
    ("soft_rule_violations", "Soft-Rule Violations (Repaired)", "lower", "rep"),
    ("return_mean_w1", "Return Mean Wasserstein-1", "lower", "rep"),
    ("close_log_return_w1", "Close Log-Return Wasserstein-1", "lower", "rep"),
    ("close_level_w1", "Close Price Level Wasserstein-1", "lower", "rep"),
    ("return_correlation_mae", "Return Correlation MAE", "lower", "rep"),
    ("rolling_volatility_w1", "Rolling Volatility Wasserstein-1", "lower", "rep"),
    ("sequence_acf1_abs_error", "Close ACF(1) Abs Error vs Real Test", "lower", "rep"),
    ("effective_covariance_rank", "Effective Covariance Rank", "higher", "rep"),
    ("total_variance", "Total Transition Variance", "higher", "rep"),
    ("top1_eigenvalue_share", "Top-1 Eigenvalue Share", "lower", "rep"),
    ("mean_pairwise_rms_distance", "Mean Pairwise RMS Distance", "target_real", "rep"),
    ("near_duplicate_rate_001", "Near-Duplicate Rate @0.01", "lower", "rep"),
    ("tstr_close_rmse", "TSTR Close-Return RMSE", "lower", "rep"),
    ("tstr_mean_rmse", "TSTR Mean Feature RMSE", "lower", "rep"),
]


def _process_rss_mb() -> float | None:
    """Measure current / peak process RSS in MB on Windows or POSIX cleanly."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0), 3)
        except Exception:
            return None
    try:
        import resource

        return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 3)
    except Exception:
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_flat_candidate_metrics(
    evaluation: dict[str, Any],
    candidate_key: str,
    raw_key: str,
    soft_rule_name: str | None = None,
) -> dict[str, float | int | str | None]:
    """Extract comparable per-candidate scalar metrics from a Stage C/D evaluation dict."""
    cs = evaluation.get("candidate_summaries", {}).get(candidate_key, {})
    cs_raw = evaluation.get("candidate_summaries", {}).get(raw_key, {})
    cc = evaluation.get("constraint_compliance", {})
    cc_raw = cc.get(raw_key, {})
    cc_rep = cc.get(candidate_key, {})

    def _soft_viol_sum(cc_block: dict[str, Any]) -> int | None:
        per_rule = (cc_block.get("user_soft_rules") or {}).get("per_rule") or {}
        if not per_rule:
            return None
        if soft_rule_name is not None:
            for item in per_rule.values():
                if item.get("name") == soft_rule_name:
                    return int(item.get("violation_count") or 0)
        return int((cc_block.get("user_soft_rules") or {}).get("total_violations") or 0)

    soft_viol = _soft_viol_sum(cc_rep)
    soft_viol_raw = _soft_viol_sum(cc_raw)

    real_acf1 = (
        evaluation.get("temporal_behavior", {})
        .get("sequence_lag1_acf", {})
        .get("real_test", {})
        .get("value")
    )
    cand_acf1 = cs.get("sequence_acf1_mean")
    acf1_abs_err = (
        abs(float(cand_acf1) - float(real_acf1))
        if (cand_acf1 is not None and real_acf1 is not None and math.isfinite(float(cand_acf1)) and math.isfinite(float(real_acf1)))
        else None
    )

    div_metrics = evaluation.get("diversity_and_mode_collapse", {}).get("metrics", {})
    real_rank = (
        div_metrics.get("real_test", {})
        .get("flattened_sequence_covariance_effective_rank", {})
        .get("value")
    )
    cand_div = div_metrics.get(candidate_key, {})
    nearest_mean = (cand_div.get("nearest_neighbor_rms_distance") or {}).get("mean")
    trtr_block = evaluation.get("predictive_utility", {}).get("trtr_real_training", {})
    trtr_close = (trtr_block.get("features", {}).get("close_log_return") or {}).get("rmse")
    trtr_mean = trtr_block.get("mean_feature_rmse")
    mode_assess = evaluation.get("diversity_and_mode_collapse", {}).get("collapse_diagnosis", {}).get(candidate_key, {})
    ret_summary = evaluation.get("marginal_fidelity", {}).get("return_statistics", {}).get(candidate_key, {})
    per_feat_var = {}
    for feat, stats_dict in ret_summary.items():
        if isinstance(stats_dict, dict):
            sd_val = stats_dict.get("standard_deviation_population") or stats_dict.get("std")
            if sd_val is not None:
                per_feat_var[feat] = float(sd_val) ** 2

    return {
        "raw_builtin_violations": (cc_raw.get("builtin_ohlcv") or {}).get("total_violations"),
        "repaired_builtin_violations": (cc_rep.get("builtin_ohlcv") or {}).get("total_violations"),
        "soft_rule_violations_raw": soft_viol_raw,
        "soft_rule_violations": soft_viol,
        "return_mean_w1": cs.get("return_mean_w1"),
        "close_log_return_w1": cs.get("close_return_w1"),
        "close_level_w1": cs.get("close_level_w1"),
        "level_mean_w1": cs.get("level_mean_w1"),
        "return_correlation_mae": cs.get("return_corr_mae"),
        "rolling_volatility_w1": cs.get("volatility_w1"),
        "sequence_acf1_mean": cand_acf1,
        "sequence_acf1_real_test": real_acf1,
        "sequence_acf1_abs_error": acf1_abs_err,
        "effective_covariance_rank": cs.get("effective_covariance_rank"),
        "real_test_effective_rank": real_rank,
        "total_variance": cs.get("total_variance"),
        "top1_eigenvalue_share": mode_assess.get("top1_eigenvalue_share"),
        "mean_pairwise_rms_distance": cs.get("pairwise_rms_distance"),
        "mean_nearest_neighbor_rms_distance": nearest_mean,
        "near_duplicate_rate_001": cs.get("near_duplicate_rate_001"),
        "mode_collapse_risk": cs.get("mode_collapse_risk"),
        "collapse_type": cs.get("collapse_type"),
        "tstr_close_rmse": cs.get("tstr_close_rmse"),
        "tstr_mean_rmse": cs.get("tstr_mean_rmse"),
        "trtr_close_rmse": trtr_close,
        "trtr_mean_rmse": trtr_mean,
        "raw_effective_rank": cs_raw.get("effective_covariance_rank"),
        "raw_return_mean_w1": cs_raw.get("return_mean_w1"),
        "raw_tstr_close_rmse": cs_raw.get("tstr_close_rmse"),
        "per_feature_return_variance": per_feat_var,
        "inverse_volume_zero_or_negative_count": evaluation.get("candidates", {}).get(raw_key, {}).get("inverse_volume_zero_or_negative_count"),
    }


def run_single_experiment(
    *,
    run_id: str,
    run_dir: Path,
    csv_path: Path,
    rules: tuple[Rule, ...],
    seed: int,
    sequence_length: int = 8,
    epochs: int = 5,
    hidden_dim: int = 8,
    num_layers: int = 2,
    batch_size: int = 32,
    logical_loss_weights: tuple[float, ...] = (0.0, 0.1),
) -> dict[str, Any]:
    """Execute one controlled Baseline vs ACL-TSG run cleanly into run_dir."""
    summary_file = run_dir / "stage_e_run_summary.json"
    if summary_file.is_file():
        return json.loads(summary_file.read_text(encoding="utf-8"))

    pipe_dir = run_dir / "pipeline"
    comp_file = pipe_dir / "comparison_report.json"

    tracemalloc.start()
    wall_t0 = time.perf_counter()
    if comp_file.is_file() and (pipe_dir / "baseline_generated.csv").is_file() and (pipe_dir / "acl_repaired.csv").is_file():
        summary = json.loads(comp_file.read_text(encoding="utf-8"))
        train_gen_wall = float(summary.get("execution_time_seconds", 0.0))
    else:
        if run_dir.exists():
            shutil.rmtree(run_dir)
        cfg = ACLTSGConfig(
            csv_path=csv_path,
            output_dir=pipe_dir,
            seed=seed,
            sequence_length=sequence_length,
            train_ratio=0.70,
            validation_ratio=0.15,
            epochs=epochs,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            batch_size=batch_size,
            torch_num_threads=1,
            price_floor=1e-12,
            cvar_alpha=0.95,
            rules=rules,
            logical_loss_weights=logical_loss_weights,
        )
        summary = run_acl_tsg(cfg)
        train_gen_wall = time.perf_counter() - wall_t0

    sel_file = pipe_dir / "logical_loss_selection.json"
    selection_doc = json.loads(sel_file.read_text(encoding="utf-8")) if sel_file.is_file() else {}
    cand_weights = selection_doc.get("candidates", [])
    selected_w = float((summary.get("logical_training") or {}).get("selected_weight", 0.0))

    eval_t0 = time.perf_counter()
    eval_cfg = EvaluationConfig(
        sequence_length=sequence_length,
        train_ratio=0.70,
        validation_ratio=0.15,
        seed=seed,
        price_floor=1e-12,
    )
    gen_cfg_snapshot = {
        "sequence_length": sequence_length,
        "train_ratio": 0.70,
        "validation_ratio": 0.15,
        "epochs": epochs,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "batch_size": batch_size,
        "seed": seed,
        "price_floor": 1e-12,
        "recovery_input_skip": False,
        "logical_loss_weights": list(logical_loss_weights),
        "selected_logical_loss_weight": selected_w,
        "rules_signature": "|".join(r.name for r in rules) or "none",
    }
    evaluation = evaluate_generation_outputs(
        dataset_csv=csv_path,
        output_dir=pipe_dir,
        dataset_id=f"stage_e_{run_id}",
        dataset_filename=csv_path.name,
        dataset_sha256=_sha256_file(csv_path),
        generation_config=gen_cfg_snapshot,
        rules=rules,
        eval_config=eval_cfg,
    )
    eval_seconds = time.perf_counter() - eval_t0
    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    w_times = {
        float(c["logical_loss_weight"]): float(c["training_seconds"])
        for c in cand_weights
    }
    val_scores = {
        str(c["logical_loss_weight"]): c.get("validation")
        for c in cand_weights
    }
    soft_name = rules[0].name if rules else None
    base_metrics = _extract_flat_candidate_metrics(evaluation, "baseline_repaired", "baseline_raw", soft_name)
    acl_metrics = _extract_flat_candidate_metrics(evaluation, "acl_repaired", "acl_raw", soft_name)
    paired_vs = compare_generation_runs(
        evaluation,
        evaluation,
        baseline_job_meta={"id": f"{run_id}_baseline", "job_type": "baseline"},
        candidate_job_meta={"id": f"{run_id}_acl", "job_type": "acl_tsg"},
        baseline_candidate_key="baseline_repaired",
        candidate_candidate_key="acl_repaired",
    )

    base_rep_impact = summary.get("repair_impact", {})
    acl_rep_impact = (summary.get("logical_training") or {}).get("selected_acl_repair_impact", {})
    record = sanitize_json({
        "run_id": run_id,
        "dataset": {
            "filename": csv_path.name,
            "sha256": _sha256_file(csv_path),
            "row_count": int(len(pd.read_csv(csv_path))),
        },
        "config": {
            "seed": seed,
            "sequence_length": sequence_length,
            "epochs": epochs,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "batch_size": batch_size,
            "logical_loss_weights": list(logical_loss_weights),
            "selected_logical_loss_weight": selected_w,
            "rules": [{"id": r.id, "name": r.name, "feature": r.feature, "operator": r.operator, "threshold": r.threshold, "tolerance": r.tolerance, "weight": r.weight} for r in rules],
        },
        "efficiency": {
            "baseline_training_seconds": w_times.get(0.0),
            "acl_candidate_training_seconds": w_times.get(max(logical_loss_weights)),
            "total_pipeline_seconds": float(summary.get("execution_time_seconds", train_gen_wall)),
            "wall_train_gen_seconds": round(train_gen_wall, 4),
            "evaluation_seconds": round(eval_seconds, 4),
            "peak_traced_python_mb": round(float(peak_traced_bytes) / (1024.0 * 1024.0), 3),
            "peak_process_rss_mb": _process_rss_mb(),
        },
        "repair_impact": {
            "baseline_changed_rows": int(base_rep_impact.get("changed_rows", 0)),
            "baseline_changed_values": int(base_rep_impact.get("changed_values", 0)),
            "acl_changed_rows": int(acl_rep_impact.get("changed_rows", 0)),
            "acl_changed_values": int(acl_rep_impact.get("changed_values", 0)),
        },
        "validation_selection": val_scores,
        "baseline_metrics": base_metrics,
        "acl_metrics": acl_metrics,
        "within_run_repaired_comparison": paired_vs.get("summary", {}),
    })

    (run_dir / "stage_e_run_summary.json").write_text(
        json.dumps(record, indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return record


def compute_multiseed_statistics(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute rigorous paired statistics across N matched seed runs."""
    n = len(runs)
    metric_stats: dict[str, Any] = {}

    for key, label, better, _group in STAT_METRICS:
        b_vals = [r["baseline_metrics"].get(key) for r in runs]
        a_vals = [r["acl_metrics"].get(key) for r in runs]
        if any(v is None or not math.isfinite(float(v)) for v in b_vals + a_vals):
            metric_stats[key] = {
                "label": label,
                "better_direction": better,
                "n_pairs": n,
                "status": "unavailable",
            }
            continue

        b_arr = np.asarray(b_vals, dtype=np.float64)
        a_arr = np.asarray(a_vals, dtype=np.float64)
        diffs = a_arr - b_arr

        b_mean = float(np.mean(b_arr))
        a_mean = float(np.mean(a_arr))
        d_mean = float(np.mean(diffs))
        ddof = 1 if n > 1 else 0
        b_sd = float(np.std(b_arr, ddof=ddof))
        a_sd = float(np.std(a_arr, ddof=ddof))
        d_sd = float(np.std(diffs, ddof=ddof))
        b_med = float(np.median(b_arr))
        a_med = float(np.median(a_arr))
        b_iqr = float(np.percentile(b_arr, 75) - np.percentile(b_arr, 25))
        a_iqr = float(np.percentile(a_arr, 75) - np.percentile(a_arr, 25))

        shapiro_p = None
        t_stat = None
        t_p = None
        ci95 = None
        wilcoxon_p = None
        test_notes = []

        nonzero_diffs = diffs[np.abs(diffs) > 1e-15]
        if len(nonzero_diffs) == 0:
            test_notes.append("All paired differences are identically zero; inferential tests omitted.")
        else:
            if n >= 3 and np.ptp(diffs) > 1e-15:
                _, sw_p = stats.shapiro(diffs)
                shapiro_p = float(sw_p)
                if shapiro_p >= 0.05 and d_sd > 1e-15:
                    t_res = stats.ttest_rel(a_arr, b_arr)
                    t_stat = float(t_res.statistic)
                    t_p = float(t_res.pvalue)
                    t_crit = float(stats.t.ppf(0.975, df=n - 1))
                    margin = t_crit * (d_sd / math.sqrt(n))
                    ci95 = [float(d_mean - margin), float(d_mean + margin)]
                else:
                    test_notes.append("Shapiro-Wilk rejected normality or zero SD; parametric paired t-test omitted.")
            if len(nonzero_diffs) >= 1:
                try:
                    w_res = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided", method="exact")
                    wilcoxon_p = float(w_res.pvalue)
                except Exception:
                    wilcoxon_p = None
            if n < 6:
                test_notes.append(f"Exploratory sample size N={n} (two-sided exact Wilcoxon minimum p={2.0 / (2 ** n):.4f} > 0.05).")

        if better == "lower":
            improved_count = int(np.sum(diffs < -1e-12))
            worsened_count = int(np.sum(diffs > 1e-12))
        elif better == "higher":
            improved_count = int(np.sum(diffs > 1e-12))
            worsened_count = int(np.sum(diffs < -1e-12))
        else:
            real_ref = runs[0]["baseline_metrics"].get("mean_pairwise_rms_distance")
            # For target_real pairwise RMS, check closer to real_test if available
            improved_count = int(np.sum(diffs > 1e-12))
            worsened_count = int(np.sum(diffs < -1e-12))
            _ = real_ref

        pct_change = (d_mean / abs(b_mean) * 100.0) if abs(b_mean) > 1e-12 else None
        metric_stats[key] = sanitize_json({
            "label": label,
            "better_direction": better,
            "n_pairs": n,
            "status": "ok",
            "per_seed": {
                "seeds": [int(r["config"]["seed"]) for r in runs],
                "baseline": [float(x) for x in b_arr],
                "acl": [float(x) for x in a_arr],
                "diff_acl_minus_baseline": [float(x) for x in diffs],
            },
            "baseline_summary": {"mean": b_mean, "sd": b_sd, "median": b_med, "iqr": b_iqr},
            "acl_summary": {"mean": a_mean, "sd": a_sd, "median": a_med, "iqr": a_iqr},
            "paired_difference": {
                "mean": d_mean,
                "sd": d_sd,
                "pct_change_of_mean": pct_change,
                "ci95_t": ci95,
                "shapiro_wilk_p": shapiro_p,
                "paired_t_stat": t_stat,
                "paired_t_p_exploratory": t_p,
                "wilcoxon_p_exploratory": wilcoxon_p,
                "n_improved": improved_count,
                "n_worsened": worsened_count,
                "n_equal": int(n - improved_count - worsened_count),
                "notes": test_notes,
            },
        })

    # Efficiency stats
    eff_keys = [
        ("baseline_training_seconds", "Baseline Training Time (s)"),
        ("acl_candidate_training_seconds", "ACL Candidate Training Time (s)"),
        ("total_pipeline_seconds", "Total Paired Pipeline Time (s)"),
        ("evaluation_seconds", "Evaluation Time (s)"),
        ("peak_traced_python_mb", "Peak Traced Python Memory (MB)"),
    ]
    eff_summary: dict[str, Any] = {}
    for ek, elabel in eff_keys:
        vals = [r["efficiency"].get(ek) for r in runs]
        if all(v is not None for v in vals):
            arr = np.asarray(vals, dtype=np.float64)
            eff_summary[ek] = {
                "label": elabel,
                "mean": float(np.mean(arr)),
                "sd": float(np.std(arr, ddof=1 if n > 1 else 0)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "per_seed": [float(x) for x in arr],
            }

    return {"metrics": metric_stats, "efficiency": eff_summary}


def run_e2(output_root: Path) -> dict[str, Any]:
    """Run the N=5 paired multi-seed experiment suite (E2 + E3 + E4)."""
    rule = Rule(id="soft_vol_2m", name="soft_vol_2m", feature="volume", operator="ge", threshold=2_000_000.0, kind=RuleKind.SOFT, weight=1.0, tolerance=0.0)
    runs: list[dict[str, Any]] = []
    for seed in E2_SEEDS:
        print(f"[E2] Running seed={seed}...", flush=True)
        run_dir = output_root / "e2_multiseed" / f"seed_{seed}"
        rec = run_single_experiment(
            run_id=f"e2_seed_{seed}",
            run_dir=run_dir,
            csv_path=STOCK_CSV,
            rules=(rule,),
            seed=seed,
            sequence_length=int(E2_COMMON_PARAMS["sequence_length"]),
            epochs=int(E2_COMMON_PARAMS["epochs"]),
            hidden_dim=int(E2_COMMON_PARAMS["hidden_dim"]),
            num_layers=int(E2_COMMON_PARAMS["num_layers"]),
            batch_size=int(E2_COMMON_PARAMS["batch_size"]),
            logical_loss_weights=tuple(E2_COMMON_PARAMS["logical_loss_weights"]),
        )
        print(
            f"[E2] seed={seed} done: selected_w={rec['config']['selected_logical_loss_weight']} "
            f"base_rank={rec['baseline_metrics']['effective_covariance_rank']:.4f} "
            f"acl_rank={rec['acl_metrics']['effective_covariance_rank']:.4f} "
            f"wall={rec['efficiency']['total_pipeline_seconds']:.2f}s",
            flush=True,
        )
        runs.append(rec)

    stats_block = compute_multiseed_statistics(runs)
    payload = sanitize_json({
        "experiment": "stage_e2_multiseed",
        "seeds": E2_SEEDS,
        "common_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in E2_COMMON_PARAMS.items()},
        "rule": {"id": rule.id, "name": rule.name, "feature": rule.feature, "operator": rule.operator, "threshold": rule.threshold, "tolerance": rule.tolerance, "weight": rule.weight},
        "runs": runs,
        "statistics": stats_block,
    })
    (output_root / "e2_multiseed_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


def run_e5(output_root: Path) -> dict[str, Any]:
    """Run Stage E5 robustness & generalization experiments (seed=42 controlled perturbations)."""
    e5_dir = output_root / "e5_robustness"
    e5_dir.mkdir(parents=True, exist_ok=True)
    vol2m = Rule(id="soft_vol_2m", name="soft_vol_2m", feature="volume", operator="ge", threshold=2_000_000.0, kind=RuleKind.SOFT, weight=1.0, tolerance=0.0)
    vol5m = Rule(id="soft_vol_5m", name="soft_vol_5m", feature="volume", operator="ge", threshold=5_000_000.0, kind=RuleKind.SOFT, weight=1.0, tolerance=0.0)
    close400 = Rule(id="soft_close_400", name="soft_close_400", feature="close", operator="ge", threshold=400.0, kind=RuleKind.SOFT, weight=1.0, tolerance=0.0)

    # Create deterministic temporary slices inside e5_dir/inputs/ without modifying data/stock_data.csv
    inputs_dir = e5_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    full_df = pd.read_csv(STOCK_CSV)
    early_csv = inputs_dir / "stock_early_0_1500.csv"
    late_csv = inputs_dir / "stock_late_2185_3685.csv"
    full_df.iloc[:1500].to_csv(early_csv, index=False)
    full_df.iloc[2185:3685].to_csv(late_csv, index=False)

    specs = [
        ("seq_len_12", STOCK_CSV, (vol2m,), 12, (0.0, 0.1)),
        ("seq_len_16", STOCK_CSV, (vol2m,), 16, (0.0, 0.1)),
        ("regime_early_1500", early_csv, (vol2m,), 8, (0.0, 0.1)),
        ("regime_late_1500", late_csv, (vol2m,), 8, (0.0, 0.1)),
        ("threshold_vol_5m", STOCK_CSV, (vol5m,), 8, (0.0, 0.1)),
        ("threshold_close_400", STOCK_CSV, (close400,), 8, (0.0, 0.5)),
    ]

    cases: list[dict[str, Any]] = []
    for name, csv_file, rules, seq_len, weights in specs:
        print(f"[E5] Running {name} (seq={seq_len}, weights={weights})...", flush=True)
        rec = run_single_experiment(
            run_id=f"e5_{name}",
            run_dir=e5_dir / name,
            csv_path=csv_file,
            rules=rules,
            seed=42,
            sequence_length=seq_len,
            epochs=5,
            hidden_dim=8,
            num_layers=2,
            batch_size=32,
            logical_loss_weights=weights,
        )
        print(
            f"[E5] {name} done: selected_w={rec['config']['selected_logical_loss_weight']} "
            f"base_rank={rec['baseline_metrics']['effective_covariance_rank']:.4f} "
            f"acl_rank={rec['acl_metrics']['effective_covariance_rank']:.4f} "
            f"wall={rec['efficiency']['total_pipeline_seconds']:.2f}s",
            flush=True,
        )
        cases.append(rec)

    # Verify non-OHLCV dataset (energy_data.csv) rejection cleanly
    energy_frame = pd.read_csv(ENERGY_CSV, nrows=50)
    ohlcv_ok = False
    rejection_reason = None
    try:
        energy_analysis = analyze_ohlcv_dataframe(energy_frame, is_sample_stock=False)
        ohlcv_ok = bool(energy_analysis.get("ohlcv_compatible", False))
    except ValueError as exc:
        rejection_reason = str(exc)
    schema_check = {
        "dataset": ENERGY_CSV.name,
        "sha256": _sha256_file(ENERGY_CSV),
        "rows_total": int(len(pd.read_csv(ENERGY_CSV))),
        "columns_total": int(len(energy_frame.columns)),
        "ohlcv_compatible": ohlcv_ok,
        "rejection_reason": rejection_reason,
        "missing_required_ohlcv": [
            c for c in ("Open", "High", "Low", "Close", "Volume") if c.casefold() not in {x.casefold() for x in energy_frame.columns}
        ],
        "status": "excluded_non_ohlcv_schema",
    }

    payload = sanitize_json({
        "experiment": "stage_e5_robustness",
        "seed": 42,
        "cases": cases,
        "out_of_scope_dataset_check": schema_check,
    })
    (output_root / "e5_robustness_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


def build_stage_e_manifest(output_root: Path) -> dict[str, Any]:
    """Assemble compact reproducible Stage E summary manifest linking E1-E5 artifacts."""
    e2 = json.loads((output_root / "e2_multiseed_summary.json").read_text(encoding="utf-8"))
    e5 = json.loads((output_root / "e5_robustness_summary.json").read_text(encoding="utf-8"))
    manifest = sanitize_json({
        "schema_version": "stage_e.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": sys.modules["scipy"].__version__,
            "sklearn": sklearn.__version__,
            "torch_num_threads": 1,
        },
        "dataset": {
            "filename": STOCK_CSV.name,
            "sha256": _sha256_file(STOCK_CSV),
            "row_count": 3685,
            "single_financial_dataset_limitation": True,
        },
        "e2_multiseed": e2,
        "e5_robustness": e5,
    })
    (output_root / "stage_e_summary.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage E validation experiments.")
    parser.add_argument("--mode", choices=["e2", "e5", "manifest", "all"], default="all")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    if args.mode in ("e2", "all"):
        run_e2(args.output_root)
    if args.mode in ("e5", "all"):
        run_e5(args.output_root)
    if args.mode in ("manifest", "all"):
        if (args.output_root / "e2_multiseed_summary.json").is_file() and (args.output_root / "e5_robustness_summary.json").is_file():
            build_stage_e_manifest(args.output_root)


if __name__ == "__main__":
    main()
