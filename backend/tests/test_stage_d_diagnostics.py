"""Stage D unit and integration tests for collapse classification and diagnostic reporting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from acl_tsg.pipeline import ACLTSGConfig
from backend.app.evaluator import _assess_mode_collapse, evaluate_generation_outputs


def _write_ohlcv(path: Path, rows: int = 120, seed: int = 33) -> np.ndarray:
    rng = np.random.default_rng(seed)
    close = np.empty(rows, dtype=np.float64)
    close[0] = 100.0
    for i in range(1, rows):
        close[i] = close[i - 1] * np.exp(0.0005 + 0.015 * rng.standard_normal())
    open_p = close.copy()
    open_p[1:] = close[:-1] * np.exp(0.003 * rng.standard_normal(rows - 1))
    high = np.maximum(open_p, close) * (1.0 + np.abs(0.006 * rng.standard_normal(rows)) + 0.001)
    low = np.minimum(open_p, close) * np.maximum(0.5, 1.0 - np.abs(0.006 * rng.standard_normal(rows)) - 0.001)
    vol = 1_000_000.0 * np.exp(0.2 * rng.standard_normal(rows))
    data = np.column_stack([open_p, high, low, close, vol])
    pd.DataFrame(data, columns=["Open", "High", "Low", "Close", "Volume"]).to_csv(path, index=False)
    return data


def _write_seqs(path: Path, seqs: np.ndarray) -> None:
    n, t, _ = seqs.shape
    df = pd.DataFrame(seqs.reshape(-1, 5), columns=["open", "high", "low", "close", "volume"])
    df.insert(0, "time_step", np.tile(np.arange(t), n))
    df.insert(0, "sequence_id", np.repeat(np.arange(n), t))
    df.to_csv(path, index=False)


def test_collapse_type_distinguishes_amplitude_vs_low_rank_vs_constant() -> None:
    real_ref = {
        "sequence_count": 200,
        "pairwise_rms_distance": {"mean": 1.0},
        "flattened_sequence_covariance_effective_rank": {"status": "DEFINED", "value": 19.0, "total_variance": 18.0},
    }

    amp_collapsed = {
        "sequence_count": 200,
        "exact_unique_sequences": 200,
        "pairwise_rms_distance": {"mean": 0.003},
        "flattened_sequence_covariance_effective_rank": {
            "status": "DEFINED",
            "value": 1.42,
            "total_variance": 0.0002,
            "eigenvalues": [0.00018, 0.00002],
        },
        "near_duplicate_thresholds": {"0.01": {"near_neighbor_sequence_rate": 1.0}},
    }
    res_amp = _assess_mode_collapse("ep1_amp", amp_collapsed, real_ref)
    assert res_amp["risk"] == "high"
    assert res_amp["collapse_type"] == "amplitude_collapse"
    assert res_amp["top1_eigenvalue_share"] == pytest.approx(0.9)

    struct_low_rank = {
        "sequence_count": 200,
        "exact_unique_sequences": 200,
        "pairwise_rms_distance": {"mean": 1.10},
        "flattened_sequence_covariance_effective_rank": {
            "status": "DEFINED",
            "value": 4.10,
            "total_variance": 8.5,
            "eigenvalues": [4.0, 2.0, 1.5, 1.0],
        },
        "near_duplicate_thresholds": {"0.01": {"near_neighbor_sequence_rate": 0.0}},
    }
    res_struct = _assess_mode_collapse("ep5_struct", struct_low_rank, real_ref)
    assert res_struct["risk"] == "elevated"
    assert res_struct["collapse_type"] == "low_rank_structural"

    const_collapsed = {
        "sequence_count": 200,
        "exact_unique_sequences": 1,
        "pairwise_rms_distance": {"mean": 0.0},
        "flattened_sequence_covariance_effective_rank": {"status": "UNDEFINED", "value": None, "total_variance": 0.0},
        "near_duplicate_thresholds": {"0.01": {"near_neighbor_sequence_rate": 1.0}},
    }
    res_const = _assess_mode_collapse("const", const_collapsed, real_ref)
    assert res_const["risk"] == "high"
    assert res_const["collapse_type"] == "severe_constant_collapse"


def test_stage_d_evaluator_fields_and_low_epoch_diagnostic_note(tmp_path: Path) -> None:
    ds_csv = tmp_path / "ds.csv"
    raw = _write_ohlcv(ds_csv, rows=120, seed=55)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    test_rows = raw[int(len(raw) * 0.85) :]
    test_seqs = np.stack([test_rows[i : i + 8] for i in range(len(test_rows) - 8 + 1)], axis=0)
    _write_seqs(out_dir / "baseline_generated.csv", test_seqs)
    _write_seqs(out_dir / "repaired_generated.csv", test_seqs)

    ev = evaluate_generation_outputs(
        dataset_csv=ds_csv,
        output_dir=out_dir,
        dataset_id="ds_d",
        dataset_filename="ds.csv",
        generation_config={"sequence_length": 8, "epochs": 1, "hidden_dim": 4, "seed": 42},
    )
    meta = ev["candidates"]["baseline_repaired"]
    assert meta["inverse_volume_zero_or_negative_count"] == 0

    summary = ev["candidate_summaries"]["baseline_repaired"]
    assert summary["close_level_w1"] is not None
    assert summary["close_level_w1"] == pytest.approx(0.0, abs=1e-9)
    assert summary["total_variance"] is not None
    assert summary["collapse_type"] is not None

    notes = " ".join(ev.get("diagnostic_notes", []))
    assert "epochs=1 < 5" in notes
    assert "close_level_w1" in notes


def test_stage_d_job_warning_and_core_workflows_preserved(tmp_path: Path) -> None:
    import time
    from fastapi.testclient import TestClient
    from backend.app.db import ACLTSGDatabase
    from backend.app.main import create_app

    app = create_app(
        db_path=tmp_path / "d4.db",
        upload_dir=tmp_path / "uploads",
        experiments_dir=tmp_path / "experiments",
    )
    app.state.db = ACLTSGDatabase(tmp_path / "d4.db", base_dir=tmp_path)
    app.state.db.init_db()
    app.state.job_manager.db = app.state.db

    with TestClient(app) as client:
        ds = client.post("/api/datasets/load-sample").json()
        scan = client.post("/api/conflicts/scan")
        assert scan.status_code == 200
        assert scan.json()["can_train"] is True

        job_res = client.post(
            "/api/jobs",
            json={
                "dataset_id": ds["id"],
                "epochs": 1,
                "sequence_length": 8,
                "hidden_dim": 4,
                "batch_size": 32,
                "seed": 42,
                "strict_rule_enforcement": False,
            },
        )
        assert job_res.status_code == 202
        job_id = job_res.json()["id"]

        detail = None
        for _ in range(120):
            polled = client.get(f"/api/jobs/{job_id}").json()
            if polled["status"] in {"completed", "failed", "cancelled"}:
                detail = polled
                break
            time.sleep(0.25)
        assert detail is not None and detail["status"] == "completed"
        assert any("epochs=1 < 5" in w for w in detail["report"]["warnings"])

        ev_res = client.get(f"/api/jobs/{job_id}/evaluation")
        assert ev_res.status_code == 200
        ev = ev_res.json()
        assert ev["candidate_summaries"]["baseline_repaired"]["collapse_type"] == "amplitude_collapse"
        assert ev["candidate_summaries"]["baseline_repaired"]["close_level_w1"] is not None
        assert any("epochs=1 < 5" in n for n in ev["diagnostic_notes"])


def test_timegan_research_defaults_remain_preserved() -> None:
    cfg = ACLTSGConfig(csv_path="dummy.csv", output_dir="dummy_out")
    assert cfg.epochs == 1
    assert cfg.hidden_dim == 4
    assert cfg.num_layers == 2
