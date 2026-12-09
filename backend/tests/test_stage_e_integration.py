"""Stage E6 integration and statistical helper tests."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import main as main_mod
from backend.app.main import create_app


REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_stage_e_runner():
    script_path = REPO_ROOT / "timegan" / "scripts" / "run_stage_e_validation.py"
    spec = importlib.util.spec_from_file_location("run_stage_e_validation", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stage_e_research_endpoint_missing_never_fabricates_zeros(tmp_path: Path, monkeypatch) -> None:
    fake_timegan = tmp_path / "timegan"
    (fake_timegan / "results").mkdir(parents=True)
    monkeypatch.setattr(main_mod, "TIMEGAN_DIR", fake_timegan)

    app = create_app(
        db_path=tmp_path / "test.db",
        upload_dir=tmp_path / "uploads",
        experiments_dir=tmp_path / "experiments",
    )
    with TestClient(app) as client:
        resp = client.get("/api/research/stage-e")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is False
        assert data["readonly"] is True
        assert data["summary"] is None

        phases_resp = client.get("/api/research/phases")
        assert phases_resp.status_code == 200
        assert all(p["phase"] != "Stage E" for p in phases_resp.json()["phases"])


def test_stage_e_research_endpoint_surfaces_summary_and_preserves_history(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "test.db",
        upload_dir=tmp_path / "uploads",
        experiments_dir=tmp_path / "experiments",
    )
    se_file = REPO_ROOT / "timegan" / "results" / "stage_e_validation" / "stage_e_summary.json"
    with TestClient(app) as client:
        phases_resp = client.get("/api/research/phases")
        assert phases_resp.status_code == 200
        phases_data = phases_resp.json()
        assert phases_data["readonly"] is True
        phase_names = [p["phase"] for p in phases_data["phases"]]
        assert "Phase 2" in phase_names
        assert "Phase 4.7" in phase_names

        resp = client.get("/api/research/stage-e")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["readonly"] is True
        if se_file.is_file():
            assert "Stage E" in phase_names
            assert payload["available"] is True
            summary = payload["summary"]
            assert summary["schema_version"] == "stage_e.v1"
            assert len(summary["e2_multiseed"]["runs"]) == 5
        else:
            assert payload["available"] is False


def test_stage_e_multiseed_statistics_handles_ties_differences_and_missing_values() -> None:
    mod = _load_stage_e_runner()

    def _run(seed: int, base_soft: int, acl_soft: int, base_rank: float, acl_rank: float, missing_corr: bool = False):
        return {
            "run_id": f"seed_{seed}",
            "config": {"seed": seed},
            "efficiency": {
                "baseline_training_seconds": 35.0,
                "acl_candidate_training_seconds": 38.0,
                "total_pipeline_seconds": 80.0,
                "evaluation_seconds": 15.0,
                "peak_traced_python_mb": 140.0,
            },
            "baseline_metrics": {
                "raw_builtin_violations": 100,
                "repaired_builtin_violations": 0,
                "soft_rule_violations": base_soft,
                "return_mean_w1": 0.02,
                "close_log_return_w1": 0.007,
                "close_level_w1": 755.0,
                "return_correlation_mae": None if missing_corr else 0.50,
                "rolling_volatility_w1": 0.0014,
                "sequence_acf1_abs_error": 0.75,
                "effective_covariance_rank": base_rank,
                "total_variance": 23.0,
                "top1_eigenvalue_share": 0.45,
                "mean_pairwise_rms_distance": 1.08,
                "near_duplicate_rate_001": 0.0,
                "tstr_close_rmse": 0.022,
                "tstr_mean_rmse": 0.130,
            },
            "acl_metrics": {
                "raw_builtin_violations": 95,
                "repaired_builtin_violations": 0,
                "soft_rule_violations": acl_soft,
                "return_mean_w1": 0.02,
                "close_log_return_w1": 0.007,
                "close_level_w1": 755.0,
                "return_correlation_mae": 0.50,
                "rolling_volatility_w1": 0.0014,
                "sequence_acf1_abs_error": 0.75,
                "effective_covariance_rank": acl_rank,
                "total_variance": 23.0,
                "top1_eigenvalue_share": 0.45,
                "mean_pairwise_rms_distance": 1.08,
                "near_duplicate_rate_001": 0.0,
                "tstr_close_rmse": 0.022,
                "tstr_mean_rmse": 0.130,
            },
        }

    runs = [
        _run(17, 20, 20, 3.80, 3.80, missing_corr=True),
        _run(42, 100, 96, 4.10, 4.12),
        _run(73, 15, 13, 3.90, 3.89),
        _run(101, 140, 135, 5.20, 5.21),
        _run(202, 95, 91, 2.97, 2.96),
    ]
    res = mod.compute_multiseed_statistics(runs)
    m = res["metrics"]
    assert m["repaired_builtin_violations"]["paired_difference"]["paired_t_p_exploratory"] is None
    assert m["return_correlation_mae"]["status"] == "unavailable"
    assert m["soft_rule_violations"]["paired_difference"]["n_improved"] == 4
    assert m["soft_rule_violations"]["paired_difference"]["n_equal"] == 1
    assert abs(m["soft_rule_violations"]["paired_difference"]["mean"] - (-3.0)) < 1e-9
    assert res["efficiency"]["baseline_training_seconds"]["mean"] == 35.0


def test_stage_e_frontend_wiring_present() -> None:
    html = (REPO_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    js = (REPO_ROOT / "frontend" / "script.js").read_text(encoding="utf-8")
    assert 'id="analytics-stage-e-card"' in html
    assert "/api/research/stage-e" in js
    assert "reproduceStageEConfig" in js
    assert "renderStageEValidation" in js
