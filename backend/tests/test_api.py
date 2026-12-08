from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.db import ACLTSGDatabase, SCHEMA_VERSION
from backend.app.main import create_app


class ACLTSGApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.db_path = self.tmp_path / "acl_tsg_test.db"
        self.upload_dir = self.tmp_path / "uploads"
        self.results_dir = self.tmp_path / "results"
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_lifespan_health_status_and_stale_job_recovery(self) -> None:
        db = ACLTSGDatabase(self.db_path)
        db.init_db()
        sample_csv = self.tmp_path / "seed.csv"
        sample_csv.write_text("Open,High,Low,Close,Volume\n10,12,9,11,100\n", encoding="utf-8")
        dataset = db.create_dataset(
            filename="seed.csv",
            stored_path=sample_csv,
            file_size_bytes=sample_csv.stat().st_size,
            sha256="abc123",
            row_count=1,
            column_count=5,
            ohlcv_compatible=True,
            missing_values=0,
            missing_percentage=0.0,
            columns=["Open", "High", "Low", "Close", "Volume"],
            column_stats=[],
            preview=[],
            quality={"completeness": 100.0, "consistency": 100.0, "validity": 100.0, "uniqueness": 100.0, "overall": 100.0},
        )
        stale_job = db.create_generation_job(dataset_id=dataset["id"], config={"epochs": 10})
        db.update_generation_job(stale_job["id"], status="running", started=True, progress_pct=25.0)

        app = create_app(db_path=self.db_path, upload_dir=self.upload_dir)
        with TestClient(app) as client:
            health_resp = client.get("/api/health")
            self.assertEqual(health_resp.status_code, 200)
            health = health_resp.json()
            self.assertEqual(health["status"], "healthy")
            self.assertEqual(health["database"], "connected")
            self.assertEqual(health["schema_version"], SCHEMA_VERSION)
            self.assertEqual(health["counts"]["datasets"], 1)
            self.assertEqual(health["counts"]["generation_jobs"], 1)

            status_resp = client.get("/api/status")
            self.assertEqual(status_resp.status_code, 200)
            status_body = status_resp.json()
            self.assertTrue(status_body["generation_implemented"])

            job_resp = client.get(f"/api/jobs/{stale_job['id']}")
            self.assertEqual(job_resp.status_code, 200)
            self.assertEqual(job_resp.json()["status"], "failed")

    def test_dataset_upload_validation_sample_and_metadata(self) -> None:
        app = create_app(db_path=self.db_path, upload_dir=self.upload_dir)
        with TestClient(app) as client:
            # Valid CSV upload including a missing cell to confirm null-safe preview serialization
            csv_bytes = (
                "Date,Open,High,Low,Close,Volume\n"
                "2024-01-01,100.0,105.0,99.0,104.0,1000\n"
                "2024-01-02,104.0,106.0,101.0,,1200\n"
            ).encode("utf-8")
            up_resp = client.post(
                "/api/datasets/upload",
                files={"file": ("prices.csv", csv_bytes, "text/csv")},
            )
            self.assertEqual(up_resp.status_code, 200)
            up_data = up_resp.json()
            self.assertEqual(up_data["status"], "success")
            self.assertEqual(up_data["rows"], 2)
            self.assertEqual(up_data["columns_count"], 6)
            self.assertTrue(up_data["ohlcv_compatible"])
            self.assertTrue(up_data["has_timestamp"])
            self.assertEqual(up_data["missing_values"], 1)
            self.assertIsNone(up_data["preview"][1]["Close"])
            self.assertTrue(Path(up_data["stored_path"]).exists())

            # Empty and invalid extension errors
            bad_ext = client.post(
                "/api/datasets/upload",
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )
            self.assertEqual(bad_ext.status_code, 400)

            empty_csv = client.post(
                "/api/datasets/upload",
                files={"file": ("empty.csv", b"", "text/csv")},
            )
            self.assertEqual(empty_csv.status_code, 400)

            # Sample dataset registration (idempotent)
            sample1 = client.post("/api/datasets/load-sample")
            self.assertEqual(sample1.status_code, 200)
            s1 = sample1.json()
            self.assertEqual(s1["source_type"], "sample")
            self.assertTrue(s1["ohlcv_compatible"])
            self.assertGreater(s1["row_count"], 100)

            sample2 = client.post("/api/datasets/load-sample")
            self.assertEqual(sample2.status_code, 200)
            self.assertEqual(sample2.json()["id"], s1["id"])

            # List & get metadata
            list_resp = client.get("/api/datasets")
            self.assertEqual(list_resp.status_code, 200)
            self.assertEqual(list_resp.json()["total"], 2)

            detail_resp = client.get(f"/api/datasets/{up_data['id']}")
            self.assertEqual(detail_resp.status_code, 200)
            self.assertEqual(detail_resp.json()["filename"], "prices.csv")

            missing_resp = client.get("/api/datasets/does-not-exist")
            self.assertEqual(missing_resp.status_code, 404)

    def test_rules_conflict_scan_and_verify(self) -> None:
        app = create_app(db_path=self.db_path, upload_dir=self.upload_dir)
        with TestClient(app) as client:
            # Unsupported operator is stored so the conflict checker can flag UNKNOWN (not silently feasible)
            bad_op = client.post(
                "/api/rules",
                json={
                    "id": "bad_op",
                    "name": "Bad Op",
                    "feature": "close",
                    "operator": "approx",
                    "threshold": 10.0,
                },
            )
            self.assertEqual(bad_op.status_code, 200)
            unknown_scan = client.post("/api/conflicts/scan", json={"price_floor": 1e-12})
            self.assertEqual(unknown_scan.status_code, 200)
            self.assertEqual(unknown_scan.json()["status"], "unknown")
            self.assertFalse(unknown_scan.json()["can_train"])
            self.assertIn("bad_op", unknown_scan.json()["unknown_rule_ids"])
            self.assertEqual(client.delete("/api/rules/bad_op").status_code, 200)

            # Semantic rule error: between with scalar threshold -> 400
            bad_between = client.post(
                "/api/rules",
                json={
                    "id": "bad_between",
                    "name": "Bad Between",
                    "feature": "close",
                    "operator": "between",
                    "threshold": 10.0,
                },
            )
            self.assertEqual(bad_between.status_code, 400)

            # Add two mutually exclusive hard rules to confirm UNSAT detection
            r1 = client.post(
                "/api/rules",
                json={
                    "id": "close_min",
                    "name": "Close >= 20",
                    "feature": "close",
                    "operator": "ge",
                    "threshold": 20.0,
                    "kind": "hard",
                    "priority": 100,
                    "weight": 1.0,
                    "enabled": True,
                },
            )
            self.assertEqual(r1.status_code, 200)

            r2 = client.post(
                "/api/rules",
                json={
                    "id": "close_max",
                    "name": "Close <= 10",
                    "feature": "close",
                    "operator": "le",
                    "threshold": 10.0,
                    "kind": "hard",
                    "priority": 90,
                    "weight": 1.0,
                    "enabled": True,
                },
            )
            self.assertEqual(r2.status_code, 200)

            scan_resp = client.post("/api/conflicts/scan", json={"price_floor": 1e-12})
            self.assertEqual(scan_resp.status_code, 200)
            scan = scan_resp.json()
            self.assertEqual(scan["status"], "unsat")
            self.assertFalse(scan["can_train"])
            self.assertGreaterEqual(len(scan["hard_conflicts"]), 1)

            scans_list = client.get("/api/conflicts/scans")
            self.assertEqual(scans_list.status_code, 200)
            self.assertEqual(scans_list.json()["total"], 2)

            scan_detail = client.get(f"/api/conflicts/scans/{scan['id']}")
            self.assertEqual(scan_detail.status_code, 200)
            self.assertEqual(scan_detail.json()["id"], scan["id"])

            self.assertEqual(client.get("/api/conflicts/scans/missing-scan").status_code, 404)

            # Verify resolving conflict by updating close_max threshold <= 30
            verify_ok = client.post(
                "/api/conflicts/verify",
                json={
                    "changed_rule": {
                        "id": "close_max",
                        "name": "Close <= 30",
                        "feature": "close",
                        "operator": "le",
                        "threshold": 30.0,
                        "kind": "hard",
                        "priority": 90,
                        "weight": 1.0,
                        "enabled": True,
                    },
                    "price_floor": 1e-12,
                    "apply": True,
                },
            )
            self.assertEqual(verify_ok.status_code, 200)
            vdata = verify_ok.json()
            self.assertTrue(vdata["verified"])
            self.assertTrue(vdata["applied"])
            self.assertEqual(vdata["status"], "sat")
            self.assertTrue(vdata["can_train"])

            # Delete one rule, confirm 404 when deleted again
            del_ok = client.delete("/api/rules/close_min")
            self.assertEqual(del_ok.status_code, 200)
            self.assertEqual(client.delete("/api/rules/close_min").status_code, 404)

    def test_generation_jobs_and_experiment_history_retrieval(self) -> None:
        db = ACLTSGDatabase(self.db_path)
        db.init_db()

        seed_csv = self.tmp_path / "seed.csv"
        seed_csv.write_text("Open,High,Low,Close,Volume\n10,12,9,11,100\n", encoding="utf-8")
        dataset = db.create_dataset(
            filename="seed.csv",
            stored_path=seed_csv,
            file_size_bytes=seed_csv.stat().st_size,
            sha256="seedsha",
            row_count=1,
            column_count=5,
            ohlcv_compatible=True,
            missing_values=0,
            missing_percentage=0.0,
            columns=["Open", "High", "Low", "Close", "Volume"],
            column_stats=[],
            preview=[],
            quality={"completeness": 100.0, "consistency": 100.0, "validity": 100.0, "uniqueness": 100.0, "overall": 100.0},
        )

        # Create job and artifacts on disk
        job_dir = self.results_dir / "job_1"
        job_dir.mkdir(parents=True, exist_ok=True)
        artifact_files = {
            "baseline": job_dir / "baseline.csv",
            "repaired": job_dir / "repaired.csv",
            "report": job_dir / "report.json",
            "config": job_dir / "config.json",
            "scaler": job_dir / "scaler.json",
        }
        for p in artifact_files.values():
            p.write_text(json.dumps({"ok": True}) if p.suffix == ".json" else "a,b\n1,2\n", encoding="utf-8")

        job = db.create_generation_job(
            dataset_id=dataset["id"],
            config={"epochs": 10, "recovery_input_skip": False},
            output_dir=job_dir,
        )
        db.update_generation_job(job["id"], status="completed", progress_pct=100.0, started=True, completed=True)
        db.record_generation_result(
            job_id=job["id"],
            baseline_csv_path=artifact_files["baseline"],
            repaired_csv_path=artifact_files["repaired"],
            report_json_path=artifact_files["report"],
            config_json_path=artifact_files["config"],
            scaler_json_path=artifact_files["scaler"],
            generated_sequences=4,
            sequence_length=24,
            generated_timepoints=96,
            baseline_violations=3,
            repaired_violations=0,
            changed_rows=2,
            changed_values=2,
            training_seconds=1.25,
            execution_seconds=1.40,
            summary={"note": "seeded test result"},
        )
        exp = db.record_experiment_history(
            name="Test Demo Run",
            category="demonstration_run",
            model_name="TimeGAN",
            status="completed",
            is_demonstration=True,
            summary_metrics={"repaired_violations": 0},
            artifact_dir=job_dir,
            job_id=job["id"],
            dataset_id=dataset["id"],
            notes="Seeded demonstration run",
        )

        app = create_app(db_path=self.db_path, upload_dir=self.upload_dir)
        with TestClient(app) as client:
            jobs_resp = client.get("/api/jobs")
            self.assertEqual(jobs_resp.status_code, 200)
            self.assertEqual(jobs_resp.json()["total"], 1)

            job_detail = client.get(f"/api/jobs/{job['id']}")
            self.assertEqual(job_detail.status_code, 200)
            jdata = job_detail.json()
            self.assertEqual(jdata["status"], "completed")
            self.assertIsNotNone(jdata["result"])
            self.assertEqual(jdata["result"]["repaired_violations"], 0)

            self.assertEqual(client.get("/api/jobs/nonexistent").status_code, 404)

            exp_list = client.get("/api/experiments?category=demonstration_run")
            self.assertEqual(exp_list.status_code, 200)
            self.assertEqual(exp_list.json()["total"], 1)

            exp_detail = client.get(f"/api/experiments/{exp['id']}")
            self.assertEqual(exp_detail.status_code, 200)
            edata = exp_detail.json()
            self.assertEqual(edata["name"], "Test Demo Run")
            self.assertTrue(edata["artifact_dir_exists"])

            self.assertEqual(client.get("/api/experiments/nonexistent").status_code, 404)

    def test_historical_research_and_offline_frontend_assets(self) -> None:
        app = create_app(db_path=self.db_path, upload_dir=self.upload_dir)
        with TestClient(app) as client:
            research_resp = client.get("/api/research/phases")
            self.assertEqual(research_resp.status_code, 200)
            research = research_resp.json()
            self.assertTrue(research["readonly"])
            self.assertGreaterEqual(research["total"], 7)

            html_resp = client.get("/")
            self.assertEqual(html_resp.status_code, 200)
            html = html_resp.text
            self.assertIn("vendor/chart.umd.min.js", html)
            self.assertNotIn("https://cdn.jsdelivr.net", html)
            self.assertNotIn("https://fonts.googleapis.com", html)
            self.assertNotIn("https://fonts.gstatic.com", html)

            css_resp = client.get("/style.css")
            self.assertEqual(css_resp.status_code, 200)
            self.assertGreater(len(css_resp.text), 500)

            js_resp = client.get("/script.js")
            self.assertEqual(js_resp.status_code, 200)
            self.assertIn("refreshAllData", js_resp.text)

            chart_resp = client.get("/vendor/chart.umd.min.js")
            self.assertEqual(chart_resp.status_code, 200)
            self.assertGreater(len(chart_resp.content), 100000)


if __name__ == "__main__":
    unittest.main()
