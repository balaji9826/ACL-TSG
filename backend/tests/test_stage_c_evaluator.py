"""Unit tests for Stage C evaluation and comparison engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.app.evaluator import (
    EvaluationConfig,
    _assess_mode_collapse,
    compare_generation_runs,
    evaluate_generation_outputs,
    extract_candidate_summary,
)


def _write_synthetic_ohlcv_csv(path: Path, rows: int = 120, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    close = np.empty(rows, dtype=np.float64)
    close[0] = 100.0
    for i in range(1, rows):
        ret = 0.0005 + 0.015 * rng.standard_normal()
        close[i] = close[i - 1] * np.exp(ret)
    open_p = np.empty_like(close)
    open_p[0] = close[0] * (1.0 + 0.002 * rng.standard_normal())
    open_p[1:] = close[:-1] * np.exp(0.004 * rng.standard_normal(rows - 1))
    spread_hi = np.abs(0.008 * rng.standard_normal(rows)) + 0.001
    spread_lo = np.abs(0.008 * rng.standard_normal(rows)) + 0.001
    high = np.maximum(open_p, close) * (1.0 + spread_hi)
    low = np.minimum(open_p, close) * np.maximum(0.5, 1.0 - spread_lo)
    volume = 1_000_000.0 * np.exp(0.25 * rng.standard_normal(rows))
    data = np.column_stack([open_p, high, low, close, volume])
    frame = pd.DataFrame(data, columns=["Open", "High", "Low", "Close", "Volume"])
    frame.to_csv(path, index=False)
    return data


def _write_sequences_csv(path: Path, seqs: np.ndarray) -> None:
    n, t, _ = seqs.shape
    frame = pd.DataFrame(seqs.reshape(-1, 5), columns=["open", "high", "low", "close", "volume"])
    frame.insert(0, "time_step", np.tile(np.arange(t), n))
    frame.insert(0, "sequence_id", np.repeat(np.arange(n), t))
    frame.to_csv(path, index=False)


def _window_sequences(rows: np.ndarray, length: int) -> np.ndarray:
    return np.stack([rows[i : i + length] for i in range(len(rows) - length + 1)], axis=0)


def test_evaluator_identical_vs_shifted_and_deterministic_projections(tmp_path: Path) -> None:
    dataset_csv = tmp_path / "source.csv"
    raw = _write_synthetic_ohlcv_csv(dataset_csv, rows=120, seed=7)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    seq_len = 8
    test_start = int(len(raw) * 0.85)
    real_test_seqs = _window_sequences(raw[test_start:], seq_len)

    # Shifted noisy baseline vs exact test-cloned ACL (to verify fidelity metric sensitivity cleanly).
    rng = np.random.default_rng(99)
    noisy = real_test_seqs.copy()
    noisy[:, :, :4] = noisy[:, :, :4] * np.exp(0.08 * rng.standard_normal(noisy[:, :, :4].shape))
    noisy[:, :, 4] = noisy[:, :, 4] * 3.5

    _write_sequences_csv(out_dir / "baseline_generated.csv", noisy)
    _write_sequences_csv(out_dir / "repaired_generated.csv", noisy)
    _write_sequences_csv(out_dir / "acl_generated.csv", real_test_seqs)
    _write_sequences_csv(out_dir / "acl_repaired.csv", real_test_seqs)

    gen_cfg = {
        "sequence_length": seq_len,
        "train_ratio": 0.70,
        "validation_ratio": 0.15,
        "epochs": 2,
        "hidden_dim": 4,
        "batch_size": 16,
        "seed": 42,
    }
    report1 = evaluate_generation_outputs(
        dataset_csv=dataset_csv,
        output_dir=out_dir,
        dataset_id="ds1",
        dataset_filename="source.csv",
        generation_config=gen_cfg,
    )
    report2 = evaluate_generation_outputs(
        dataset_csv=dataset_csv,
        output_dir=out_dir,
        dataset_id="ds1",
        dataset_filename="source.csv",
        generation_config=gen_cfg,
    )

    # Strict JSON safety with allow_nan=False
    serialized = json.dumps(report1, allow_nan=False)
    assert serialized

    base_w1 = report1["candidate_summaries"]["baseline_repaired"]["return_mean_w1"]
    acl_w1 = report1["candidate_summaries"]["acl_repaired"]["return_mean_w1"]
    assert acl_w1 < 1e-9
    assert base_w1 > acl_w1

    # Projections present & strictly deterministic under fixed seed
    assert report1["projections"]["pca"]["status"] == "ok"
    assert report1["projections"]["tsne"]["status"] == "ok"
    assert report1["projections"]["pca"]["points"] == report2["projections"]["pca"]["points"]
    assert report1["projections"]["tsne"]["points"] == report2["projections"]["tsne"]["points"]

    # Within-run comparison should reflect improvements without fabricating unavailable fields
    comp = report1["baseline_vs_acl_comparison"]["repaired_comparison"]
    assert comp["summary_counts"]["improved"] >= 3


def test_evaluator_detects_mode_collapse_and_worsened_acl_candidly(tmp_path: Path) -> None:
    dataset_csv = tmp_path / "source.csv"
    raw = _write_synthetic_ohlcv_csv(dataset_csv, rows=120, seed=11)

    out_dir = tmp_path / "out_collapse"
    out_dir.mkdir()
    seq_len = 8
    real_test_seqs = _window_sequences(raw[int(len(raw) * 0.85) :], seq_len)

    # Identical baseline vs constant mode-collapsed ACL candidate
    collapsed = np.repeat(real_test_seqs[:1], len(real_test_seqs), axis=0)
    _write_sequences_csv(out_dir / "baseline_generated.csv", real_test_seqs)
    _write_sequences_csv(out_dir / "repaired_generated.csv", real_test_seqs)
    _write_sequences_csv(out_dir / "acl_generated.csv", collapsed)
    _write_sequences_csv(out_dir / "acl_repaired.csv", collapsed)

    report = evaluate_generation_outputs(
        dataset_csv=dataset_csv,
        output_dir=out_dir,
        dataset_id="ds1",
        dataset_filename="source.csv",
        generation_config={"sequence_length": seq_len, "seed": 42},
    )

    diag = report["diversity_and_mode_collapse"]["collapse_diagnosis"]["acl_repaired"]
    assert diag["risk"] == "high"
    assert report["candidate_summaries"]["acl_repaired"]["exact_unique_sequences"] == 1

    # ACL is worse than baseline here — verify worsened count > 0 (candid negative result)
    comp = report["baseline_vs_acl_comparison"]["repaired_comparison"]
    assert comp["summary_counts"]["worsened"] >= 1


def test_evaluator_handles_short_sequences_and_invalid_rows_safely(tmp_path: Path) -> None:
    dataset_csv = tmp_path / "short.csv"
    raw = _write_synthetic_ohlcv_csv(dataset_csv, rows=60, seed=5)

    out_dir = tmp_path / "out_short"
    out_dir.mkdir()
    seq_len = 3
    real_test_seqs = _window_sequences(raw[int(len(raw) * 0.85) :], seq_len)

    corrupted = real_test_seqs.copy()
    corrupted[0, 1, 3] = -5.0  # Invalid non-positive close price in 1 sequence
    _write_sequences_csv(out_dir / "baseline_generated.csv", corrupted)
    _write_sequences_csv(out_dir / "repaired_generated.csv", real_test_seqs)

    report = evaluate_generation_outputs(
        dataset_csv=dataset_csv,
        output_dir=out_dir,
        dataset_id="ds_short",
        dataset_filename="short.csv",
        eval_config=EvaluationConfig(sequence_length=seq_len, seed=42),
    )

    json.dumps(report, allow_nan=False)
    assert report["candidates"]["baseline_raw"]["excluded_invalid_sequences"] == 1
    assert report["candidates"]["baseline_raw"]["valid_return_sequences"] == len(corrupted) - 1
    assert report["predictive_utility"]["status"] == "ok"  # seq_len=3 => 2 transition steps => context_steps=1

    # seq_len=2 gives only 1 transition step -> predictive utility & ACF unavailable cleanly
    seq_len_2_dir = tmp_path / "out_len2"
    seq_len_2_dir.mkdir()
    seqs2 = _window_sequences(raw[int(len(raw) * 0.85) :], 2)
    _write_sequences_csv(seq_len_2_dir / "baseline_generated.csv", seqs2)
    _write_sequences_csv(seq_len_2_dir / "repaired_generated.csv", seqs2)

    report_len2 = evaluate_generation_outputs(
        dataset_csv=dataset_csv,
        output_dir=seq_len_2_dir,
        dataset_id="ds_short",
        dataset_filename="short.csv",
        eval_config=EvaluationConfig(sequence_length=2, seed=42),
    )
    json.dumps(report_len2, allow_nan=False)
    assert report_len2["predictive_utility"]["status"] == "unavailable"
    assert len(report_len2["unavailable_metrics"]) >= 1


def test_cross_job_comparison_flags_incompatibilities(tmp_path: Path) -> None:
    ds1 = tmp_path / "ds1.csv"
    ds2 = tmp_path / "ds2.csv"
    raw1 = _write_synthetic_ohlcv_csv(ds1, rows=100, seed=1)
    raw2 = _write_synthetic_ohlcv_csv(ds2, rows=100, seed=2)

    out1 = tmp_path / "o1"
    out2 = tmp_path / "o2"
    out1.mkdir()
    out2.mkdir()
    s1 = _window_sequences(raw1[int(len(raw1) * 0.85) :], 8)
    s2 = _window_sequences(raw2[int(len(raw2) * 0.85) :], 6)
    _write_sequences_csv(out1 / "repaired_generated.csv", s1)
    _write_sequences_csv(out2 / "repaired_generated.csv", s2)

    e1 = evaluate_generation_outputs(
        dataset_csv=ds1,
        output_dir=out1,
        dataset_id="ds1",
        dataset_filename="ds1.csv",
        generation_config={"sequence_length": 8, "train_ratio": 0.70, "validation_ratio": 0.15, "epochs": 2, "seed": 42},
    )
    e2 = evaluate_generation_outputs(
        dataset_csv=ds2,
        output_dir=out2,
        dataset_id="ds2",
        dataset_filename="ds2.csv",
        generation_config={"sequence_length": 6, "train_ratio": 0.70, "validation_ratio": 0.15, "epochs": 4, "seed": 7},
    )

    same_comp = compare_generation_runs(
        e1, e1, baseline_job_meta={"id": "j1", "job_type": "baseline"}, candidate_job_meta={"id": "j1", "job_type": "baseline"}
    )
    assert same_comp["compatibility"]["strictly_comparable"] is True
    assert same_comp["compatibility"]["compatible_for_direct_comparison"] is True

    diff_comp = compare_generation_runs(
        e1, e2, baseline_job_meta={"id": "j1", "job_type": "baseline"}, candidate_job_meta={"id": "j2", "job_type": "acl"}
    )
    assert diff_comp["compatibility"]["strictly_comparable"] is False
    assert diff_comp["compatibility"]["compatible_for_direct_comparison"] is False
    assert len(diff_comp["compatibility"]["warnings"]) >= 3


def test_acf1_and_near_duplicate_exact_extraction_and_comparison_parity(tmp_path: Path) -> None:
    """Verify ACF1Diagnostics.value and near_duplicate_thresholds['0.01'] extract accurately."""
    dataset_csv = tmp_path / "source.csv"
    raw = _write_synthetic_ohlcv_csv(dataset_csv, rows=120, seed=19)

    out_dir = tmp_path / "out_exact"
    out_dir.mkdir()
    seq_len = 8
    real_test_seqs = _window_sequences(raw[int(len(raw) * 0.85) :], seq_len)

    # Shifted diverse baseline vs near-duplicate cluster ACL candidate
    rng = np.random.default_rng(77)
    shifted = real_test_seqs.copy()
    shifted[:, :, :4] = shifted[:, :, :4] * np.exp(0.03 * rng.standard_normal(shifted[:, :, :4].shape))
    # Near-duplicates clustered well within standardized RMS << 0.01 (jitter 1e-5 around seq 0)
    clustered = np.repeat(real_test_seqs[:1], len(real_test_seqs), axis=0)
    clustered[:, :, :4] = clustered[:, :, :4] * np.exp(1e-5 * rng.standard_normal(clustered[:, :, :4].shape))

    _write_sequences_csv(out_dir / "baseline_generated.csv", shifted)
    _write_sequences_csv(out_dir / "repaired_generated.csv", shifted)
    _write_sequences_csv(out_dir / "acl_generated.csv", clustered)
    _write_sequences_csv(out_dir / "acl_repaired.csv", clustered)

    report = evaluate_generation_outputs(
        dataset_csv=dataset_csv,
        output_dir=out_dir,
        dataset_id="ds_exact",
        dataset_filename="source.csv",
        generation_config={"sequence_length": seq_len, "seed": 42},
    )

    for key in ("baseline_repaired", "acl_repaired"):
        expected_acf = report["temporal_behavior"]["sequence_lag1_acf"][key]["value"]
        assert expected_acf is not None
        assert report["candidate_summaries"][key]["sequence_acf1_mean"] == pytest.approx(expected_acf)

        expected_dup = report["diversity_and_mode_collapse"]["metrics"][key]["near_duplicate_thresholds"]["0.01"][
            "near_neighbor_sequence_rate"
        ]
        assert expected_dup is not None
        assert report["candidate_summaries"][key]["near_duplicate_rate_001"] == pytest.approx(expected_dup)

    # Verify clustered candidate has high near-duplicate rate and high collapse risk
    assert report["candidate_summaries"]["acl_repaired"]["near_duplicate_rate_001"] == pytest.approx(1.0)
    assert report["diversity_and_mode_collapse"]["collapse_diagnosis"]["acl_repaired"]["risk"] == "high"
    assert report["candidate_summaries"]["baseline_repaired"]["near_duplicate_rate_001"] == pytest.approx(0.0)

    # Verify comparison rows are no longer "unavailable"
    repaired_comp = report["baseline_vs_acl_comparison"]["repaired_comparison"]
    rows_by_metric = {row["metric"]: row for row in repaired_comp["rows"]}
    assert rows_by_metric["sequence_acf1_mean"]["outcome"] != "unavailable"
    assert rows_by_metric["near_duplicate_rate_001"]["outcome"] == "worsened"
    assert repaired_comp["real_test_acf1_reference"] == pytest.approx(
        report["temporal_behavior"]["sequence_lag1_acf"]["real_test"]["value"]
    )

    cross = compare_generation_runs(
        report,
        report,
        baseline_job_meta={"id": "j_base", "job_type": "baseline"},
        candidate_job_meta={"id": "j_acl", "job_type": "acl_tsg"},
        baseline_candidate_key="baseline_repaired",
        candidate_candidate_key="acl_repaired",
    )
    cross_rows = {row["metric"]: row for row in cross["comparison_table"]}
    assert cross_rows["sequence_acf1_mean"]["outcome"] != "unavailable"
    assert cross_rows["near_duplicate_rate_001"]["outcome"] == "worsened"
    assert cross["real_test_acf1_reference"] == pytest.approx(
        report["temporal_behavior"]["sequence_lag1_acf"]["real_test"]["value"]
    )


def test_missing_or_invalid_acf1_and_near_duplicate_never_become_zero() -> None:
    """Missing, None, or invalid diagnostic keys must surface as None/unavailable, never 0.0."""
    eval_stub = {
        "marginal_fidelity": {
            "return_distribution_vs_real_test": {
                "cand": {"summary": {"mean_wasserstein_1": 0.123, "mean_ks_statistic": 0.456}, "features": {"close_log_return": {"wasserstein_1": 0.05, "ks_statistic": 0.25}}}
            },
            "level_distribution_vs_real_test": {},
        },
        "temporal_behavior": {
            "sequence_lag1_acf": {
                "cand": {"value": None, "undefined_reason": "degenerate variance"},
            },
            "rolling_volatility": {"distance_vs_real_test": {"cand": {"wasserstein_1": 0.02}}},
        },
        "cross_feature_correlation": {
            "returns": {"differences_vs_real_test": {"cand": {"mean_abs_off_diagonal_difference": 0.33}}},
            "levels": {"differences_vs_real_test": {}},
        },
        "diversity_and_mode_collapse": {
            "metrics": {
                "cand": {
                    "sequence_count": 50,
                    "exact_unique_sequences": 50,
                    "pairwise_rms_distance": {"mean": 0.75},
                    "flattened_sequence_covariance_effective_rank": {"status": "DEFINED", "value": 4.2},
                    "near_duplicate_thresholds": {},  # intentionally missing "0.01"
                }
            },
            "collapse_diagnosis": {"cand": {"risk": "low"}},
        },
        "predictive_utility": {
            "candidates": {
                "cand": {"mean_feature_rmse": 0.09, "features": {"close_log_return": {"rmse": 0.015}}}
            }
        },
        "constraint_compliance": {
            "cand": {
                "builtin_ohlcv": {"total_violations": 0},
                "user_hard_rules": {"total_violations": 0},
                "user_soft_rules": {"total_violations": 0},
            }
        },
    }

    summary = extract_candidate_summary(eval_stub, "cand")
    assert summary["sequence_acf1_mean"] is None
    assert summary["near_duplicate_rate_001"] is None
    # Confirm unrelated metrics were unaffected
    assert summary["return_mean_w1"] == pytest.approx(0.123)
    assert summary["volatility_w1"] == pytest.approx(0.02)
    assert summary["return_corr_mae"] == pytest.approx(0.33)
    assert summary["effective_covariance_rank"] == pytest.approx(4.2)
    assert summary["pairwise_rms_distance"] == pytest.approx(0.75)
    assert summary["tstr_close_rmse"] == pytest.approx(0.015)
    assert summary["builtin_violations"] == 0

    # Boolean / non-finite values must also return None rather than True/0
    eval_stub["temporal_behavior"]["sequence_lag1_acf"]["cand"] = {"value": float("nan")}
    eval_stub["diversity_and_mode_collapse"]["metrics"]["cand"]["near_duplicate_thresholds"] = {
        "0.01": {"near_neighbor_sequence_rate": None}
    }
    summary2 = extract_candidate_summary(eval_stub, "cand")
    assert summary2["sequence_acf1_mean"] is None
    assert summary2["near_duplicate_rate_001"] is None


def test_assess_mode_collapse_reacts_to_high_low_and_missing_diagnostics() -> None:
    real_ref = {
        "sequence_count": 100,
        "pairwise_rms_distance": {"mean": 1.0},
        "flattened_sequence_covariance_effective_rank": {"status": "DEFINED", "value": 8.0},
    }

    low_dup = {
        "sequence_count": 100,
        "exact_unique_sequences": 100,
        "pairwise_rms_distance": {"mean": 0.95},
        "flattened_sequence_covariance_effective_rank": {"status": "DEFINED", "value": 7.5},
        "near_duplicate_thresholds": {"0.01": {"near_neighbor_sequence_rate": 0.0}},
    }
    assert _assess_mode_collapse("healthy", low_dup, real_ref)["risk"] == "low"

    elevated_dup = {
        "sequence_count": 100,
        "exact_unique_sequences": 90,
        "pairwise_rms_distance": {"mean": 0.90},
        "flattened_sequence_covariance_effective_rank": {"status": "DEFINED", "value": 7.0},
        "near_duplicate_thresholds": {"0.01": {"near_neighbor_sequence_rate": 0.20}},
    }
    assert _assess_mode_collapse("moderate", elevated_dup, real_ref)["risk"] == "elevated"

    high_dup = {
        "sequence_count": 100,
        "exact_unique_sequences": 100,
        "pairwise_rms_distance": {"mean": 0.90},
        "flattened_sequence_covariance_effective_rank": {"status": "DEFINED", "value": 7.0},
        "near_duplicate_thresholds": {"0.01": {"near_neighbor_sequence_rate": 0.75}},
    }
    res_high = _assess_mode_collapse("collapsed", high_dup, real_ref)
    assert res_high["risk"] == "high"
    assert any("75.0%" in msg for msg in res_high["reasons"])

    # Completely missing diagnostic fields -> explicit "unavailable", never "low" or fake 0 duplication
    missing_diag = {"sequence_count": 100}
    res_missing = _assess_mode_collapse("missing", missing_diag, real_ref)
    assert res_missing["risk"] == "unavailable"
    assert any("missing or unavailable" in msg.lower() for msg in res_missing["reasons"])

    # Partial missing near-duplicate field preserves unavailable notice without assuming 0%
    partial_missing = {
        "sequence_count": 100,
        "exact_unique_sequences": 100,
        "pairwise_rms_distance": {"mean": 0.95},
        "flattened_sequence_covariance_effective_rank": {"status": "DEFINED", "value": 7.5},
        "near_duplicate_thresholds": {},
    }
    res_partial = _assess_mode_collapse("partial", partial_missing, real_ref)
    assert res_partial["risk"] == "low"
    assert any("unavailable" in msg.lower() for msg in res_partial["reasons"])
