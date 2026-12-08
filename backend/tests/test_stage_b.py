from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import pandas as pd

from backend.app.db import ACLTSGDatabase, DatabaseConflictError
from backend.app.main import create_app


class StageBWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.base_dir = Path(self._tmpdir.name).resolve()
        self.db_path = self.base_dir / "storage" / "acl_tsg.db"
        self.upload_dir = self.base_dir / "storage" / "uploads"
        self.experiments_dir = self.base_dir / "storage" / "experiments"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.experiments_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _sample_csv_bytes(self, rows: int = 72) -> bytes:
        lines = ["Date,Open,High,Low,Close,Volume"]
        for i in range(rows):
            month = f"{(i // 28) + 1:02d}"
            day = (i % 28) + 1
            base = 100.0 + i * 0.5
            lines.append(f"2024-{month}-{day:02d},{base},{base + 2.0},{base - 1.0},{base + 1.0},{1000 + i * 10}")
        return ("\n".join(lines) + "\n").encode("utf-8")

    def test_b1_b2_conflict_verify_and_rule_edit_tolerance(self) -> None:
        app = create_app(
            db_path=self.db_path,
            upload_dir=self.upload_dir,
            experiments_dir=self.experiments_dir,
        )
        with TestClient(app) as client:
            # Create two contradicting hard rules on close
            r1 = client.post(
                "/api/rules",
                json={
                    "id": "close_min",
                    "name": "Close >= 200",
                    "feature": "close",
                    "operator": "ge",
                    "threshold": 200.0,
                    "kind": "hard",
                    "priority": 90,
                    "weight": 1.0,
                    "tolerance": 0.25,
                    "enabled": True,
                },
            )
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.json()["tolerance"], 0.25)

            r2 = client.post(
                "/api/rules",
                json={
                    "id": "close_max",
                    "name": "Close <= 100",
                    "feature": "close",
                    "operator": "le",
                    "threshold": 100.0,
                    "kind": "hard",
                    "priority": 50,
                    "weight": 1.0,
                    "tolerance": 0.0,
                    "enabled": True,
                },
            )
            self.assertEqual(r2.status_code, 200)

            scan = client.post("/api/conflicts/scan", json={"price_floor": 1e-12}).json()
            self.assertEqual(scan["status"], "unsat")
            self.assertFalse(scan["can_train"])
            self.assertEqual(len(scan["hard_conflicts"]), 1)

            # Preview changing close_max -> <= 300 without applying
            preview_resp = client.post(
                "/api/conflicts/verify",
                json={
                    "changed_rule": {
                        "id": "close_max",
                        "name": "Close <= 300",
                        "feature": "close",
                        "operator": "le",
                        "threshold": 300.0,
                        "kind": "hard",
                        "priority": 50,
                        "weight": 1.0,
                        "tolerance": 0.5,
                        "enabled": True,
                    },
                    "price_floor": 1e-12,
                    "apply": False,
                },
            )
            self.assertEqual(preview_resp.status_code, 200)
            pv = preview_resp.json()
            self.assertTrue(pv["verified"])
            self.assertFalse(pv["applied"])
            self.assertEqual(pv["status"], "sat")
            self.assertTrue(pv["can_train"])
            self.assertEqual(pv["hard_conflicts"], [])

            # Rule in DB remains threshold 100 because apply=False
            rules_before = {r["id"]: r for r in client.get("/api/rules").json()["rules"]}
            self.assertEqual(rules_before["close_max"]["threshold"], 100.0)

            # Apply fix
            apply_resp = client.post(
                "/api/conflicts/verify",
                json={
                    "changed_rule": {
                        "id": "close_max",
                        "name": "Close <= 300",
                        "feature": "close",
                        "operator": "le",
                        "threshold": 300.0,
                        "kind": "hard",
                        "priority": 50,
                        "weight": 1.0,
                        "tolerance": 0.5,
                        "enabled": True,
                    },
                    "price_floor": 1e-12,
                    "apply": True,
                },
            )
            self.assertEqual(apply_resp.status_code, 200)
            self.assertTrue(apply_resp.json()["applied"])
            self.assertTrue(apply_resp.json()["can_train"])

            rules_after = {r["id"]: r for r in client.get("/api/rules").json()["rules"]}
            self.assertEqual(rules_after["close_max"]["threshold"], 300.0)
            self.assertEqual(rules_after["close_max"]["tolerance"], 0.5)
            # Applying also recorded a refreshed conflict scan
            scans = client.get("/api/conflicts/scans").json()["scans"]
            self.assertEqual(scans[0]["status"], "sat")

    def test_b4_dataset_dependencies_and_safe_deletion(self) -> None:
        app = create_app(
            db_path=self.db_path,
            upload_dir=self.upload_dir,
            experiments_dir=self.experiments_dir,
        )
        sibling_file = self.upload_dir / "keep_me.csv"
        sibling_file.write_text("Open,High,Low,Close,Volume\n10,12,9,11,100\n", encoding="utf-8")

        with TestClient(app) as client:
            up1 = client.post(
                "/api/datasets/upload",
                files={"file": ("deletable.csv", self._sample_csv_bytes(20), "text/csv")},
            )
            self.assertEqual(up1.status_code, 200)
            ds1 = up1.json()
            ds1_path = Path(ds1["stored_path"])
            self.assertTrue(ds1_path.is_file())

            deps1 = client.get(f"/api/datasets/{ds1['id']}/dependencies").json()
            self.assertTrue(deps1["can_delete"])

            del1 = client.delete(f"/api/datasets/{ds1['id']}")
            self.assertEqual(del1.status_code, 200)
            self.assertTrue(del1.json()["deleted"])
            self.assertTrue(del1.json()["deleted_file"])
            self.assertFalse(ds1_path.exists())
            self.assertTrue(sibling_file.is_file())

            # Dataset referenced by a job CANNOT be deleted (409 Conflict)
            up2 = client.post(
                "/api/datasets/upload",
                files={"file": ("referenced.csv", self._sample_csv_bytes(20), "text/csv")},
            )
            ds2 = up2.json()
            app.state.db.create_generation_job(dataset_id=ds2["id"], config={"epochs": 1})

            deps2 = client.get(f"/api/datasets/{ds2['id']}/dependencies").json()
            self.assertFalse(deps2["can_delete"])
            self.assertEqual(len(deps2["job_ids"]), 1)

            blocked_del = client.delete(f"/api/datasets/{ds2['id']}")
            self.assertEqual(blocked_del.status_code, 409)
            self.assertTrue(Path(ds2["stored_path"]).is_file())

            # Missing dataset deletion returns 404
            self.assertEqual(client.delete("/api/datasets/missing_id").status_code, 404)

    def test_b5_cooperative_queued_and_running_job_cancellation(self) -> None:
        app = create_app(
            db_path=self.db_path,
            upload_dir=self.upload_dir,
            experiments_dir=self.experiments_dir,
            max_active_jobs=2,
        )
        entered_training = threading.Event()
        release_checkpoint = threading.Event()

        def fake_slow_pipeline(config):
            print("Start Embedding Network Training")
            entered_training.set()
            release_checkpoint.wait(timeout=5.0)
            print("Epoch 1 of 2 | loss 0.1")
            raise AssertionError("Should have cancelled cleanly at checkpoint before finishing")

        with TestClient(app) as client:
            up = client.post(
                "/api/datasets/upload",
                files={"file": ("cancel_ds.csv", self._sample_csv_bytes(72), "text/csv")},
            )
            self.assertEqual(up.status_code, 200)
            ds_id = up.json()["id"]

            with patch("backend.app.job_runner.run_acl_tsg", side_effect=fake_slow_pipeline):
                j1 = client.post(
                    "/api/jobs",
                    json={"dataset_id": ds_id, "epochs": 2, "sequence_length": 8, "hidden_dim": 4, "batch_size": 8},
                ).json()
                self.assertTrue(entered_training.wait(timeout=5.0))

                # Submit second job while first holds the single worker -> queued!
                j2 = client.post(
                    "/api/jobs",
                    json={"dataset_id": ds_id, "epochs": 1, "sequence_length": 8, "hidden_dim": 4, "batch_size": 8},
                ).json()
                self.assertEqual(j2["status"], "queued")

                # Cancel queued job j2 immediately
                c2 = client.post(f"/api/jobs/{j2['id']}/cancel")
                self.assertEqual(c2.status_code, 200)
                self.assertEqual(c2.json()["status"], "cancelled")

                # Request cooperative cancel on running job j1
                c1 = client.post(f"/api/jobs/{j1['id']}/cancel")
                self.assertEqual(c1.status_code, 200)
                self.assertTrue(c1.json()["cancellation_requested"])
                release_checkpoint.set()

                j1_final = None
                for _ in range(50):
                    polled = client.get(f"/api/jobs/{j1['id']}").json()
                    if polled["status"] in {"cancelled", "completed", "failed"}:
                        j1_final = polled
                        break
                    time.sleep(0.05)

            self.assertIsNotNone(j1_final)
            self.assertEqual(j1_final["status"], "cancelled")
            self.assertIsNone(j1_final["result"])

            j2_final = client.get(f"/api/jobs/{j2['id']}").json()
            self.assertEqual(j2_final["status"], "cancelled")

            # Terminal job cannot be cancelled again (409)
            self.assertEqual(client.post(f"/api/jobs/{j1['id']}/cancel").status_code, 409)

            # Database race guard refuses recording a result onto a cancelled job
            dummy_dir = self.experiments_dir / "race_guard"
            dummy_dir.mkdir(parents=True, exist_ok=True)
            for name in ("b.csv", "r.csv", "rep.json", "cfg.json", "scl.json"):
                (dummy_dir / name).write_text("{}" if name.endswith(".json") else "open\n1\n", encoding="utf-8")
            with self.assertRaises(DatabaseConflictError):
                app.state.db.record_generation_result(
                    job_id=j1["id"],
                    baseline_csv_path=dummy_dir / "b.csv",
                    repaired_csv_path=dummy_dir / "r.csv",
                    report_json_path=dummy_dir / "rep.json",
                    config_json_path=dummy_dir / "cfg.json",
                    scaler_json_path=dummy_dir / "scl.json",
                    generated_sequences=1,
                    sequence_length=8,
                    generated_timepoints=8,
                    baseline_violations=0,
                    repaired_violations=0,
                    changed_rows=0,
                    changed_values=0,
                    training_seconds=0.1,
                    execution_seconds=0.1,
                    summary={},
                )

    def test_b6_b7_extra_artifacts_and_bounded_preview_api_and_frontend_assets(self) -> None:
        app = create_app(
            db_path=self.db_path,
            upload_dir=self.upload_dir,
            experiments_dir=self.experiments_dir,
        )
        db = ACLTSGDatabase(self.db_path, base_dir=self.base_dir)
        db.init_db()
        app.state.db = db
        app.state.job_manager.db = db

        seed_csv = self.upload_dir / "seed_b6.csv"
        seed_csv.write_bytes(self._sample_csv_bytes(10))
        ds = db.create_dataset(
            filename="seed_b6.csv",
            stored_path=seed_csv,
            file_size_bytes=seed_csv.stat().st_size,
            sha256="b6sha",
            row_count=10,
            column_count=6,
            ohlcv_compatible=True,
            missing_values=0,
            missing_percentage=0.0,
            columns=["Date", "Open", "High", "Low", "Close", "Volume"],
            column_stats=[],
            preview=[],
            quality={"completeness": 100.0},
        )

        job_dir = self.experiments_dir / "job_b6" / "output"
        job_dir.mkdir(parents=True, exist_ok=True)
        # 3 sequences x 10 steps = 30 rows
        rows = []
        for seq in range(3):
            for step in range(10):
                p = 100.0 + seq * 10 + step
                rows.append({
                    "sequence_id": seq,
                    "time_step": step,
                    "open": p,
                    "high": p + 2.0,
                    "low": p - 1.0,
                    "close": p + 1.0,
                    "volume": 1000 + step * 50,
                })
        df = pd.DataFrame(rows)
        base_csv = job_dir / "baseline_generated.csv"
        rep_csv = job_dir / "repaired_generated.csv"
        acl_csv = job_dir / "acl_generated.csv"
        acl_rep_csv = job_dir / "acl_repaired.csv"
        for p in (base_csv, rep_csv, acl_csv, acl_rep_csv):
            df.to_csv(p, index=False)

        report_json = job_dir / "comparison_report.json"
        config_json = job_dir / "configuration.json"
        scaler_json = job_dir / "scaler_information.json"
        sel_json = job_dir / "logical_loss_selection.json"
        hist_json = job_dir / "logical_loss_history.json"
        report_json.write_text(json.dumps({"ok": True}), encoding="utf-8")
        config_json.write_text(json.dumps({"epochs": 1}), encoding="utf-8")
        scaler_json.write_text(json.dumps({"mean": [0.0]}), encoding="utf-8")
        sel_json.write_text(json.dumps({"selected_weight": 0.1}), encoding="utf-8")
        hist_json.write_text(json.dumps({"candidate_joint_history": {"weight_0.1": []}}), encoding="utf-8")

        job = db.create_generation_job(dataset_id=ds["id"], config={"epochs": 1}, output_dir=job_dir)
        db.update_generation_job(job["id"], status="completed", progress_pct=100.0, started=True, completed=True)
        db.record_generation_result(
            job_id=job["id"],
            baseline_csv_path=base_csv,
            repaired_csv_path=rep_csv,
            report_json_path=report_json,
            config_json_path=config_json,
            scaler_json_path=scaler_json,
            acl_csv_path=acl_csv,
            acl_repaired_csv_path=acl_rep_csv,
            generated_sequences=3,
            sequence_length=10,
            generated_timepoints=30,
            baseline_violations=0,
            repaired_violations=0,
            changed_rows=0,
            changed_values=0,
            training_seconds=0.1,
            execution_seconds=0.2,
            summary={"ok": True},
        )

        with TestClient(app) as client:
            detail = client.get(f"/api/jobs/{job['id']}").json()
            for expected_key in (
                "baseline",
                "repaired",
                "acl",
                "acl_repaired",
                "report",
                "config",
                "scaler",
                "logical_loss_selection",
                "logical_loss_history",
            ):
                self.assertIn(expected_key, detail["available_artifacts"])
                dl = client.get(f"/api/jobs/{job['id']}/artifacts/{expected_key}")
                self.assertEqual(dl.status_code, 200)
                self.assertGreater(len(dl.content), 0)

            # Bounded paginated preview
            prev = client.get(
                f"/api/jobs/{job['id']}/preview?artifact=repaired&offset=10&limit=5&sequence_id=1"
            )
            self.assertEqual(prev.status_code, 200)
            pdata = prev.json()
            self.assertEqual(pdata["total_rows"], 30)
            self.assertEqual(len(pdata["rows"]), 5)
            self.assertEqual(pdata["rows"][0]["sequence_id"], 1)
            self.assertEqual(pdata["rows"][0]["time_step"], 0)
            self.assertEqual(pdata["sequence_ids"], [0, 1, 2])
            self.assertEqual(pdata["selected_sequence_id"], 1)
            self.assertEqual(len(pdata["chart_series"]), 10)
            self.assertEqual(pdata["available_preview_artifacts"], ["baseline", "repaired", "acl", "acl_repaired"])

            # Invalid preview artifact rejected cleanly
            self.assertEqual(client.get(f"/api/jobs/{job['id']}/preview?artifact=report").status_code, 400)

            # Verify missing extra artifact returns 404 instead of 500
            sel_json.unlink()
            self.assertEqual(
                client.get(f"/api/jobs/{job['id']}/artifacts/logical_loss_selection").status_code,
                404,
            )

            # Frontend markup & JS checks for Stage B controls
            html = client.get("/").text
            css = client.get("/style.css").text
            js = client.get("/script.js").text
            self.assertIn("verify-rules-btn", html)
            self.assertIn("gen-strict-enforcement", html)
            self.assertIn("delete-dataset-btn", html)
            self.assertIn("verifyRecommendationFix", js)
            self.assertIn("openEditRuleModal", js)
            self.assertIn("cancelGenerationJob", js)
            self.assertIn("loadGeneratedPreview", js)
            self.assertIn("Built-in OHLCV Violations", js)
            self.assertIn("quality-bar-label", css)


if __name__ == "__main__":
    unittest.main()
