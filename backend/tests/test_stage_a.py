from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import pandas as pd

from acl_tsg.rules import Rule, RuleKind
from backend.app.db import ACLTSGDatabase, DatabaseError
from backend.app.job_runner import classify_rules_for_generation
from backend.app.main import create_app


class StageACorrectnessAndIntegrityTests(unittest.TestCase):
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

    def _seed_sample_csv_bytes(self, rows: int = 36) -> bytes:
        lines = ["Date,Open,High,Low,Close,Volume"]
        for i in range(rows):
            day = f"2024-01-{(i % 28) + 1:02d}"
            month = "01" if i < 28 else "02"
            date_str = f"2024-{month}-{(i % 28) + 1:02d}"
            base = 100.0 + i * 0.5
            lines.append(f"{date_str},{base},{base + 2.0},{base - 1.0},{base + 1.0},{1000 + i * 10}")
        return ("\n".join(lines) + "\n").encode("utf-8")

    def test_relative_paths_legacy_resolution_and_path_traversal_rejection(self) -> None:
        db = ACLTSGDatabase(self.db_path, base_dir=self.base_dir)
        db.init_db()

        csv_path = self.upload_dir / "sample_rel.csv"
        csv_path.write_text("Open,High,Low,Close,Volume\n10,12,9,11,100\n", encoding="utf-8")

        created = db.create_dataset(
            filename="sample_rel.csv",
            stored_path=csv_path,
            file_size_bytes=csv_path.stat().st_size,
            sha256="sha_rel",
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
        self.assertEqual(created["stored_path"], "storage/uploads/sample_rel.csv")
        self.assertEqual(db.verify_dataset_file(created["id"]), csv_path.resolve())

        with db._connection() as conn:
            raw_row = conn.execute("SELECT stored_path FROM datasets WHERE id = ?", (created["id"],)).fetchone()
            self.assertEqual(raw_row["stored_path"], "storage/uploads/sample_rel.csv")

        job_dir = self.experiments_dir / "job_rel" / "output"
        job_dir.mkdir(parents=True, exist_ok=True)
        artifact_files = {
            "baseline": job_dir / "baseline_generated.csv",
            "repaired": job_dir / "repaired_generated.csv",
            "report": job_dir / "comparison_report.json",
            "config": job_dir / "configuration.json",
            "scaler": job_dir / "scaler_information.json",
        }
        for path in artifact_files.values():
            path.write_text('{"ok": true}' if path.suffix == ".json" else "Open,High,Low,Close,Volume\n10,12,9,11,100\n", encoding="utf-8")

        job = db.create_generation_job(dataset_id=created["id"], config={"epochs": 1}, output_dir=job_dir)
        self.assertEqual(job["output_dir"], "storage/experiments/job_rel/output")

        result = db.record_generation_result(
            job_id=job["id"],
            baseline_csv_path=artifact_files["baseline"],
            repaired_csv_path=artifact_files["repaired"],
            report_json_path=artifact_files["report"],
            config_json_path=artifact_files["config"],
            scaler_json_path=artifact_files["scaler"],
            generated_sequences=1,
            sequence_length=8,
            generated_timepoints=8,
            baseline_violations=1,
            repaired_violations=0,
            changed_rows=1,
            changed_values=1,
            training_seconds=0.1,
            execution_seconds=0.2,
            summary={"ok": True},
        )
        self.assertEqual(result["repaired_csv_path"], "storage/experiments/job_rel/output/repaired_generated.csv")
        self.assertEqual(db.resolve_result_artifact(job["id"], "repaired"), artifact_files["repaired"].resolve())

        exp = db.record_experiment_history(
            name="Rel Exp",
            category="demonstration_run",
            model_name="TimeGAN",
            status="completed",
            is_demonstration=True,
            summary_metrics={"repaired_violations": 0},
            artifact_dir=job_dir,
            job_id=job["id"],
            dataset_id=created["id"],
        )
        self.assertEqual(exp["artifact_dir"], "storage/experiments/job_rel/output")
        self.assertTrue(exp["artifact_dir_exists"])

        # Simulate a legacy Windows absolute path stored from another drive/user root
        with db._connection() as conn:
            conn.execute(
                "UPDATE datasets SET stored_path = ? WHERE id = ?",
                (r"D:\OldMachine\ACL-TSG\storage\uploads\sample_rel.csv", created["id"]),
            )
            conn.execute(
                "UPDATE experiment_history SET artifact_dir = ? WHERE id = ?",
                (r"D:\OldMachine\ACL-TSG\storage\experiments\job_rel\output", exp["id"]),
            )
        self.assertEqual(db.verify_dataset_file(created["id"]), csv_path.resolve())
        self.assertTrue(db.get_experiment_history(exp["id"])["artifact_dir_exists"])

        # Reject path traversal and null bytes
        for unsafe in ("../escape.csv", r"..\..\escape.csv", "storage/uploads/\x00bad.csv"):
            with self.assertRaises(ValueError):
                db.create_dataset(
                    filename="bad.csv",
                    stored_path=unsafe,
                    file_size_bytes=1,
                    sha256="bad",
                    row_count=1,
                    column_count=5,
                    ohlcv_compatible=True,
                    missing_values=0,
                    missing_percentage=0.0,
                    columns=["Open", "High", "Low", "Close", "Volume"],
                    column_stats=[],
                    preview=[],
                    quality={},
                )

    def test_custom_hard_rules_checked_reported_and_strict_mode_blocks(self) -> None:
        app = create_app(
            db_path=self.db_path,
            upload_dir=self.upload_dir,
            experiments_dir=self.experiments_dir,
        )
        # Ensure DB uses our temporary base_dir for relative paths cleanly
        app.state.db = ACLTSGDatabase(self.db_path, base_dir=self.base_dir)
        app.state.db.init_db()
        app.state.job_manager.db = app.state.db

        def fake_run_acl_tsg(config):
            out = Path(config.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            # Baseline has 1 built-in OHLC violation (Low > High on row 0) and 2 rows failing Close >= 500
            baseline_df = pd.DataFrame(
                [
                    {"Open": 100.0, "High": 95.0, "Low": 98.0, "Close": 99.0, "Volume": 1000.0},
                    {"Open": 110.0, "High": 115.0, "Low": 105.0, "Close": 112.0, "Volume": 1200.0},
                ]
            )
            # Repaired fixes built-in OHLCV (Low <= Open/Close <= High), but rows still have Close < 500
            repaired_df = pd.DataFrame(
                [
                    {"Open": 100.0, "High": 100.0, "Low": 95.0, "Close": 99.0, "Volume": 1000.0},
                    {"Open": 110.0, "High": 115.0, "Low": 105.0, "Close": 112.0, "Volume": 1200.0},
                ]
            )
            baseline_df.to_csv(out / "baseline_generated.csv", index=False)
            repaired_df.to_csv(out / "repaired_generated.csv", index=False)
            (out / "configuration.json").write_text(json.dumps({"epochs": config.epochs}), encoding="utf-8")
            (out / "scaler_information.json").write_text(json.dumps({"features": ["Open", "High", "Low", "Close", "Volume"]}), encoding="utf-8")
            report = {
                "generated_sequences": 1,
                "sequence_length": 2,
                "generated_timepoints": 2,
                "training_time_seconds": 0.05,
                "execution_time_seconds": 0.08,
                "rule_counts_baseline": {"total_rule_violations": 1},
                "rule_counts_repaired": {"total_rule_violations": 0},
                "repair_impact": {"changed_rows": 1, "changed_values": 2},
                "logical_training": {"enabled": False, "selected_weight": 0.0},
            }
            (out / "comparison_report.json").write_text(json.dumps(report), encoding="utf-8")
            return report

        with TestClient(app) as client:
            up_resp = client.post(
                "/api/datasets/upload",
                files={"file": ("train.csv", self._seed_sample_csv_bytes(), "text/csv")},
            )
            self.assertEqual(up_resp.status_code, 200)
            dataset_id = up_resp.json()["id"]

            # Create 1 custom hard rule (Close >= 500) + 1 soft rule (Volume >= 1100)
            r1 = client.post(
                "/api/rules",
                json={
                    "id": "hard_close_min",
                    "name": "Close >= 500",
                    "feature": "close",
                    "operator": "ge",
                    "threshold": 500.0,
                    "kind": "hard",
                    "priority": 90,
                    "weight": 1.0,
                    "enabled": True,
                },
            )
            self.assertEqual(r1.status_code, 200)
            r2 = client.post(
                "/api/rules",
                json={
                    "id": "soft_vol_min",
                    "name": "Volume >= 1100",
                    "feature": "volume",
                    "operator": "ge",
                    "threshold": 1100.0,
                    "kind": "soft",
                    "priority": 50,
                    "weight": 1.0,
                    "enabled": True,
                },
            )
            self.assertEqual(r2.status_code, 200)

            # Strict enforcement rejects job because custom hard rule is checked post-generation only
            strict_resp = client.post(
                "/api/jobs",
                json={
                    "dataset_id": dataset_id,
                    "epochs": 1,
                    "sequence_length": 4,
                    "hidden_dim": 4,
                    "batch_size": 4,
                    "strict_rule_enforcement": True,
                },
            )
            self.assertEqual(strict_resp.status_code, 400)
            self.assertIn("hard_close_min", strict_resp.json()["detail"])

            # Non-strict mode runs generation and checks/reports hard vs soft vs built-in honestly
            with patch("backend.app.job_runner.run_acl_tsg", side_effect=fake_run_acl_tsg):
                job_resp = client.post(
                    "/api/jobs",
                    json={
                        "dataset_id": dataset_id,
                        "epochs": 1,
                        "sequence_length": 4,
                        "hidden_dim": 4,
                        "batch_size": 4,
                        "strict_rule_enforcement": False,
                    },
                )
                self.assertEqual(job_resp.status_code, 202)
                job_id = job_resp.json()["id"]
                self.assertEqual(job_resp.json()["config"]["custom_hard_rule_ids_checked"], ["hard_close_min"])
                self.assertFalse(job_resp.json()["config"]["custom_hard_rules_enforced"])

                detail = None
                for _ in range(40):
                    polled = client.get(f"/api/jobs/{job_id}").json()
                    if polled["status"] in {"completed", "failed"}:
                        detail = polled
                        break
                    time.sleep(0.05)

            self.assertIsNotNone(detail)
            self.assertEqual(detail["status"], "completed")
            # Built-in (1 -> 0) + User Hard (2 -> 2) => baseline_violations=3, repaired_violations=2 (NOT 0!)
            self.assertEqual(detail["result"]["baseline_violations"], 3)
            self.assertEqual(detail["result"]["repaired_violations"], 2)

            breakdown = detail["report"]["constraint_breakdown"]
            self.assertEqual(breakdown["builtin_ohlcv"]["before_repair_violations"], 1)
            self.assertEqual(breakdown["builtin_ohlcv"]["after_repair_violations"], 0)
            self.assertEqual(breakdown["user_hard_rules"]["checked_count"], 1)
            self.assertEqual(breakdown["user_hard_rules"]["enforced_count"], 0)
            self.assertEqual(breakdown["user_hard_rules"]["enforcement_status"], "checked_post_generation_not_enforced")
            self.assertEqual(breakdown["user_hard_rules"]["before_repair_violations"], 2)
            self.assertEqual(breakdown["user_hard_rules"]["after_repair_violations"], 2)
            self.assertEqual(breakdown["user_hard_rules"]["failing_after_ids"], ["hard_close_min"])
            self.assertEqual(breakdown["user_soft_rules"]["before_repair_violations"], 1)
            self.assertEqual(breakdown["user_soft_rules"]["after_repair_violations"], 1)
            self.assertEqual(breakdown["unsupported_rules"], [])
            self.assertGreaterEqual(len(breakdown["warnings"]), 1)

            # Unsupported rule classification and rejection
            unsupported_rule = Rule(
                id="bad_feature_rule",
                name="VWAP >= 10",
                feature="vwap",
                operator="ge",
                threshold=10.0,
                kind=RuleKind.HARD,
            )
            _, _, _, unsupported_meta = classify_rules_for_generation([unsupported_rule])
            self.assertEqual(len(unsupported_meta), 1)
            self.assertEqual(unsupported_meta[0]["id"], "bad_feature_rule")

            client.post(
                "/api/rules",
                json={
                    "id": "bad_feature_rule",
                    "name": "VWAP >= 10",
                    "feature": "vwap",
                    "operator": "ge",
                    "threshold": 10.0,
                    "kind": "hard",
                    "priority": 80,
                    "weight": 1.0,
                    "enabled": True,
                },
            )
            blocked_unsupported = client.post(
                "/api/jobs",
                json={
                    "dataset_id": dataset_id,
                    "epochs": 1,
                    "sequence_length": 4,
                    "hidden_dim": 4,
                    "batch_size": 4,
                },
            )
            self.assertEqual(blocked_unsupported.status_code, 400)

    def test_sanitized_errors_missing_artifacts_and_non_blocking_csv_upload(self) -> None:
        app = create_app(
            db_path=self.db_path,
            upload_dir=self.upload_dir,
            experiments_dir=self.experiments_dir,
        )

        # Missing dataset artifact returns 404 without leaking host filesystem paths
        with TestClient(app, raise_server_exceptions=False) as client:
            csv_bytes = self._seed_sample_csv_bytes(rows=10)
            up_resp = client.post(
                "/api/datasets/upload",
                files={"file": ("gone.csv", csv_bytes, "text/csv")},
            )
            self.assertEqual(up_resp.status_code, 200)
            ds = up_resp.json()
            Path(ds["stored_path"]).unlink(missing_ok=True)

            bad_job = client.post(
                "/api/jobs",
                json={
                    "dataset_id": ds["id"],
                    "epochs": 1,
                    "sequence_length": 4,
                    "hidden_dim": 4,
                    "batch_size": 4,
                },
            )
            self.assertEqual(bad_job.status_code, 404)
            detail_msg = bad_job.json()["detail"]
            self.assertNotIn(str(self.base_dir), detail_msg)

            # Corrupt CSV returns 400 cleanly
            corrupt = client.post(
                "/api/datasets/upload",
                files={"file": ("corrupt.csv", b"\xff\xfe\x00\x00invalid", "text/csv")},
            )
            self.assertEqual(corrupt.status_code, 400)
            self.assertNotIn(str(self.base_dir), corrupt.json()["detail"])

            # Forced DatabaseError returns 500 without exposing db_path or sqlite details
            with patch.object(app.state.db, "list_datasets", side_effect=DatabaseError(f"failed on {self.db_path}")):
                err_resp = client.get("/api/datasets")
                self.assertEqual(err_resp.status_code, 500)
                self.assertEqual(err_resp.json()["detail"], "Database operation failed.")
                self.assertNotIn(str(self.db_path), err_resp.text)

        # Verify POST /api/datasets/upload does not block event loop during synchronous pd.read_csv
        real_read_csv = pd.read_csv

        def slow_read_csv(*args, **kwargs):
            time.sleep(0.25)
            return real_read_csv(*args, **kwargs)

        async def _verify_non_blocking() -> tuple[float, int, int]:
            app_async = create_app(
                db_path=self.db_path,
                upload_dir=self.upload_dir,
                experiments_dir=self.experiments_dir,
            )

            async def call_asgi(
                method: str,
                path: str,
                *,
                headers: list[tuple[bytes, bytes]] | None = None,
                body: bytes = b"",
            ) -> tuple[int, bytes]:
                scope = {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": method,
                    "scheme": "http",
                    "path": path,
                    "raw_path": path.encode("ascii"),
                    "query_string": b"",
                    "headers": headers or [],
                    "client": ("127.0.0.1", 50000),
                    "server": ("testserver", 80),
                }
                delivered = False

                async def receive() -> dict[str, object]:
                    nonlocal delivered
                    if not delivered:
                        delivered = True
                        return {"type": "http.request", "body": body, "more_body": False}
                    return {"type": "http.disconnect"}

                status_code = 500
                chunks: list[bytes] = []

                async def send(message: dict[str, object]) -> None:
                    nonlocal status_code
                    if message["type"] == "http.response.start":
                        status_code = int(message["status"])  # type: ignore[arg-type]
                    elif message["type"] == "http.response.body":
                        chunks.append(bytes(message.get("body", b"")))  # type: ignore[arg-type]

                await app_async(scope, receive, send)
                return status_code, b"".join(chunks)

            boundary = "----StageABoundary7MA4YWxkTrZu0gW"
            csv_payload = self._seed_sample_csv_bytes(10)
            multipart_body = (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; filename="async_check.csv"\r\n'
                "Content-Type: text/csv\r\n\r\n"
            ).encode("utf-8") + csv_payload + f"\r\n--{boundary}--\r\n".encode("utf-8")
            upload_headers = [
                (b"content-type", f"multipart/form-data; boundary={boundary}".encode("ascii")),
                (b"content-length", str(len(multipart_body)).encode("ascii")),
            ]

            async with app_async.router.lifespan_context(app_async):
                with patch("backend.app.main.pd.read_csv", side_effect=slow_read_csv):
                    upload_task = asyncio.create_task(
                        call_asgi("POST", "/api/datasets/upload", headers=upload_headers, body=multipart_body)
                    )
                    await asyncio.sleep(0.03)
                    t0 = time.perf_counter()
                    health_code, _ = await call_asgi("GET", "/api/health")
                    health_elapsed = time.perf_counter() - t0
                    upload_code, _ = await upload_task
                    return health_elapsed, health_code, upload_code

        health_elapsed, health_code, upload_code = asyncio.run(_verify_non_blocking())
        self.assertEqual(health_code, 200)
        self.assertEqual(upload_code, 200)
        self.assertLess(health_elapsed, 0.15)


if __name__ == "__main__":
    unittest.main()
