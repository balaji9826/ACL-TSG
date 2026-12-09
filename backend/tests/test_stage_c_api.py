"""Integration tests for Stage C FastAPI evaluation, comparison & reproducibility routes."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.db import ACLTSGDatabase
from backend.app.main import create_app


def _wait_for_job(client: TestClient, job_id: str, timeout: float = 90.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200, res.text
        payload = res.json()
        if payload["status"] in {"completed", "failed", "cancelled"}:
            return payload
        time.sleep(0.25)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout}s.")


def test_stage_c_end_to_end_evaluation_compare_and_path_privacy(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "test.db",
        upload_dir=tmp_path / "uploads",
        experiments_dir=tmp_path / "experiments",
    )
    app.state.db = ACLTSGDatabase(tmp_path / "test.db", base_dir=tmp_path)
    app.state.db.init_db()
    app.state.job_manager.db = app.state.db
    with TestClient(app) as client:
        # 1. Verify historical research phases expose no local OS absolute paths.
        phases_res = client.get("/api/research/phases")
        assert phases_res.status_code == 200
        phases = phases_res.json()["phases"]
        for item in phases:
            assert not re.match(r"^[A-Za-z]:\\", item["artifact_path"]), item["artifact_path"]
            assert item["artifact_path"].startswith("timegan/")

        # 2. Load sample dataset and run Baseline + ACL tuned job ([0.0, 0.1]).
        ds_res = client.post("/api/datasets/load-sample")
        assert ds_res.status_code in (200, 201), ds_res.text
        dataset = ds_res.json()
        dataset_id = dataset["id"]
        assert dataset["sha256"]

        acl_job_req = {
            "dataset_id": dataset_id,
            "epochs": 1,
            "sequence_length": 8,
            "hidden_dim": 4,
            "num_layers": 2,
            "batch_size": 32,
            "seed": 42,
            "logical_loss_weights": [0.0, 0.1],
        }
        job_acl_res = client.post("/api/jobs", json=acl_job_req)
        assert job_acl_res.status_code == 202, job_acl_res.text
        acl_job_id = job_acl_res.json()["id"]
        acl_detail = _wait_for_job(client, acl_job_id)
        assert acl_detail["status"] == "completed", acl_detail
        assert "evaluation" in acl_detail["available_artifacts"]

        # 3. Verify evaluation endpoint & downloadable evaluation artifact
        eval_res = client.get(f"/api/jobs/{acl_job_id}/evaluation")
        assert eval_res.status_code == 200, eval_res.text
        eval_data = eval_res.json()
        assert eval_data["reproducibility"]["dataset_id"] == dataset_id
        assert eval_data["reproducibility"]["dataset_sha256"] == dataset["sha256"]
        assert "scikit_learn" in eval_data["reproducibility"]["software_versions"]
        assert eval_data["projections"]["pca"]["status"] == "ok"
        assert eval_data["projections"]["tsne"]["status"] == "ok"
        assert eval_data["baseline_vs_acl_comparison"]["available"] is True
        assert "repaired_comparison" in eval_data["baseline_vs_acl_comparison"]

        dl_res = client.get(f"/api/jobs/{acl_job_id}/artifacts/evaluation")
        assert dl_res.status_code == 200
        dl_json = json.loads(dl_res.text)
        assert dl_json["reproducibility"]["seed"] == 42

        # 4. Run a second baseline-only job with different sequence_length to test cross-job compare & incompatibility detection
        base_job_req = {
            "dataset_id": dataset_id,
            "epochs": 1,
            "sequence_length": 6,
            "hidden_dim": 4,
            "num_layers": 2,
            "batch_size": 32,
            "seed": 17,
            "logical_loss_weights": [],
        }
        job_base_res = client.post("/api/jobs", json=base_job_req)
        assert job_base_res.status_code == 202
        base_job_id = job_base_res.json()["id"]
        base_detail = _wait_for_job(client, base_job_id)
        assert base_detail["status"] == "completed"

        cmp_res = client.get(f"/api/compare?baseline_job_id={base_job_id}&candidate_job_id={acl_job_id}")
        assert cmp_res.status_code == 200, cmp_res.text
        cmp_data = cmp_res.json()
        assert cmp_data["compatibility"]["compatible_for_direct_comparison"] is False
        assert any("sequence_length" in w for w in cmp_data["compatibility"]["warnings"])
        assert len(cmp_data["comparison_table"]) >= 10

        exp_cmp_res = client.get(f"/api/compare/export?baseline_job_id={base_job_id}&candidate_job_id={acl_job_id}")
        assert exp_cmp_res.status_code == 200
        assert "attachment" in exp_cmp_res.headers.get("content-disposition", "").lower()

        # 5. Verify experiment history stores compact reproducibility metadata without large scatter payloads or OS paths
        exps_res = client.get("/api/experiments")
        assert exps_res.status_code == 200
        demo_exps = [e for e in exps_res.json()["experiments"] if e["category"] == "demonstration_run"]
        assert len(demo_exps) >= 2
        latest = demo_exps[0]
        assert not re.match(r"^[A-Za-z]:\\", latest["artifact_dir"])
        sm = latest["summary_metrics"]
        assert sm["dataset_sha256"] == dataset["sha256"]
        assert "generation_config" in sm
        assert "software_versions" in sm
        assert "projections" not in sm
