"""End-to-end API tests for live ACL-TSG background generation jobs and artifact downloads."""

from __future__ import annotations

import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.app.db import ACLTSGDatabase, SCHEMA_VERSION
from backend.app.main import create_app


def _make_ohlcv_csv_bytes(*, rows: int = 80, reverse_dates: bool = True) -> bytes:
    steps = np.arange(rows, dtype=np.float64)
    close = 80.0 + steps * 0.3 + np.sin(steps / 3.0) * 0.4
    dates = pd.date_range("2025-01-01", periods=rows, freq="D").strftime("%Y-%m-%d").tolist()
    if reverse_dates:
        dates = list(reversed(dates))
        close = close[::-1]
    frame = pd.DataFrame(
        {
            "Date": dates,
            "Open": close + 0.1,
            "High": close + 1.5,
            "Low": close - 1.5,
            "Close": close,
            "Volume": 1000.0 + steps * 5.0,
        }
    )
    return frame.to_csv(index=False).encode("utf-8")


class LiveGenerationJobTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.db_path = self.tmp_path / "acl_tsg_jobs.db"
        self.upload_dir = self.tmp_path / "uploads"
        self.experiments_dir = self.tmp_path / "experiments"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_v1_database_migrates_safely_to_v2(self) -> None:
        conn = sqlite3.connect(str(self.db_path))
        conn.executescript(
            """
            CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL, description TEXT NOT NULL);
            CREATE TABLE datasets (
                id TEXT PRIMARY KEY, filename TEXT NOT NULL, stored_path TEXT NOT NULL UNIQUE,
                source_type TEXT NOT NULL DEFAULT 'upload', file_size_bytes INTEGER NOT NULL,
                sha256 TEXT NOT NULL, row_count INTEGER NOT NULL, column_count INTEGER NOT NULL,
                ohlcv_compatible INTEGER NOT NULL, missing_values INTEGER NOT NULL DEFAULT 0,
                missing_percentage REAL NOT NULL DEFAULT 0.0, has_timestamp INTEGER NOT NULL DEFAULT 0,
                timestamp_column TEXT, created_at TEXT NOT NULL
            );
            CREATE TABLE dataset_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id TEXT NOT NULL UNIQUE,
                columns_json TEXT NOT NULL, column_stats_json TEXT NOT NULL, preview_json TEXT NOT NULL,
                quality_json TEXT NOT NULL, ohlcv_mapping_json TEXT, updated_at TEXT NOT NULL
            );
            INSERT INTO schema_migrations VALUES (1, '2026-12-03T00:00:00Z', 'v1');
            """
        )
        conn.commit()
        conn.close()

        db = ACLTSGDatabase(self.db_path)
        version = db.init_db()
        self.assertEqual(version, SCHEMA_VERSION)

    def test_end_to_end_upload_generate_poll_inspect_and_download_csv(self) -> None:
        app = create_app(
            db_path=self.db_path,
            upload_dir=self.upload_dir,
            experiments_dir=self.experiments_dir,
        )
        with TestClient(app) as client:
            # 1. Upload valid CSV with Date column in descending order
            csv_bytes = _make_ohlcv_csv_bytes(rows=80, reverse_dates=True)
            up = client.post(
                "/api/datasets/upload",
                files={"file": ("dated_ohlcv.csv", csv_bytes, "text/csv")},
            )
            self.assertEqual(up.status_code, 200, up.text)
            ds = up.json()
            self.assertEqual(ds["row_count"], 80)
            self.assertTrue(ds["has_timestamp"])
            self.assertEqual(ds["timestamp_column"], "Date")
            self.assertTrue(ds["validation"]["generation_ready"])
            self.assertEqual(
                ds["validation"]["row_order_policy"],
                "sorted_by_timestamp_ascending",
            )

            # 2. Reject invalid recovery_input_skip=True
            bad_skip = client.post(
                "/api/jobs",
                json={
                    "dataset_id": ds["id"],
                    "epochs": 1,
                    "sequence_length": 8,
                    "hidden_dim": 8,
                    "recovery_input_skip": True,
                },
            )
            self.assertEqual(bad_skip.status_code, 400)

            # 3. Start real CPU generation job with demonstration defaults
            submit = client.post(
                "/api/jobs",
                json={
                    "dataset_id": ds["id"],
                    "epochs": 1,
                    "sequence_length": 8,
                    "hidden_dim": 8,
                    "batch_size": 128,
                    "seed": 42,
                    "recovery_input_skip": False,
                    "device": "cpu",
                },
            )
            self.assertEqual(submit.status_code, 202, submit.text)
            submitted = submit.json()
            job_id = submitted["id"]
            self.assertEqual(submitted["run_kind"], "demonstration")
            self.assertIn(submitted["status"], {"queued", "running", "completed"})

            # 4. Poll until pipeline finishes
            detail = None
            for _ in range(120):
                resp = client.get(f"/api/jobs/{job_id}")
                self.assertEqual(resp.status_code, 200)
                detail = resp.json()
                if detail["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.1)

            self.assertIsNotNone(detail)
            self.assertEqual(detail["status"], "completed", detail.get("error_message"))
            self.assertEqual(detail["progress_pct"], 100.0)
            self.assertIsNotNone(detail["result"])
            self.assertGreater(detail["result"]["generated_sequences"], 0)
            self.assertEqual(detail["result"]["repaired_violations"], 0)
            self.assertIn("baseline", detail["available_artifacts"])
            self.assertIn("repaired", detail["available_artifacts"])
            self.assertIn("report", detail["available_artifacts"])

            # 5. Download generated CSVs via FastAPI
            dl_rep = client.get(f"/api/jobs/{job_id}/artifacts/repaired")
            self.assertEqual(dl_rep.status_code, 200)
            self.assertIn("sequence_id,time_step,open,high,low,close,volume", dl_rep.text)

            dl_base = client.get(f"/api/jobs/{job_id}/artifacts/baseline")
            self.assertEqual(dl_base.status_code, 200)
            self.assertIn("sequence_id,time_step,open,high,low,close,volume", dl_base.text)

            # 6. Demonstration experiment recorded separately from historical Phase 2-4.7 reports
            exps = client.get("/api/experiments?category=demonstration_run").json()
            self.assertEqual(exps["total"], 1)
            self.assertEqual(exps["experiments"][0]["job_id"], job_id)
            self.assertTrue(exps["experiments"][0]["is_demonstration"])

            research = client.get("/api/research/phases").json()
            self.assertTrue(research["readonly"])

    def test_validation_blocks_small_dataset_conflicting_rules_and_concurrent_jobs(self) -> None:
        app = create_app(
            db_path=self.db_path,
            upload_dir=self.upload_dir,
            experiments_dir=self.experiments_dir,
            max_active_jobs=1,
        )
        with TestClient(app) as client:
            # Too few rows (20 < ~54 required for seq_len=8 with 70/15/15 split)
            small = client.post(
                "/api/datasets/upload",
                files={"file": ("small.csv", _make_ohlcv_csv_bytes(rows=20, reverse_dates=False), "text/csv")},
            )
            self.assertEqual(small.status_code, 200)
            small_job = client.post(
                "/api/jobs",
                json={"dataset_id": small.json()["id"], "sequence_length": 8, "epochs": 1, "hidden_dim": 8},
            )
            self.assertEqual(small_job.status_code, 400)

            # Upload full 80-row dataset, then add conflicting hard rules -> blocked before queuing
            ok_ds = client.post(
                "/api/datasets/upload",
                files={"file": ("ok.csv", _make_ohlcv_csv_bytes(rows=80, reverse_dates=False), "text/csv")},
            ).json()

            client.post("/api/rules", json={"id": "r_ge", "name": "Close>=50", "feature": "close", "operator": "ge", "threshold": 50.0, "kind": "hard", "priority": 90})
            client.post("/api/rules", json={"id": "r_le", "name": "Close<=10", "feature": "close", "operator": "le", "threshold": 10.0, "kind": "hard", "priority": 80})

            blocked_by_rules = client.post(
                "/api/jobs",
                json={"dataset_id": ok_ds["id"], "sequence_length": 8, "epochs": 1, "hidden_dim": 8, "batch_size": 16},
            )
            self.assertEqual(blocked_by_rules.status_code, 400)
            self.assertEqual(client.get("/api/jobs").json()["total"], 0)

            # Clean conflicting rule, then test concurrency lock (409 when active job running)
            client.delete("/api/rules/r_le")
            client.delete("/api/rules/r_ge")

            started_event = threading.Event()
            release_event = threading.Event()

            def _slow_runner(config):
                started_event.set()
                release_event.wait(timeout=5.0)
                raise RuntimeError("Simulated controlled cancellation")

            with patch("backend.app.job_runner.run_acl_tsg", side_effect=_slow_runner):
                first = client.post(
                    "/api/jobs",
                    json={"dataset_id": ok_ds["id"], "sequence_length": 8, "epochs": 1, "hidden_dim": 8, "batch_size": 128},
                )
                self.assertEqual(first.status_code, 202)
                self.assertTrue(started_event.wait(timeout=3.0))

                second = client.post(
                    "/api/jobs",
                    json={"dataset_id": ok_ds["id"], "sequence_length": 8, "epochs": 1, "hidden_dim": 8, "batch_size": 128},
                )
                self.assertEqual(second.status_code, 409)
                release_event.set()

                # First job transitions cleanly to failed without fake generation_results
                for _ in range(50):
                    j1 = client.get(f"/api/jobs/{first.json()['id']}").json()
                    if j1["status"] == "failed":
                        break
                    time.sleep(0.05)
                self.assertEqual(j1["status"], "failed")
                self.assertIsNone(j1["result"])
                self.assertEqual(j1["available_artifacts"], [])


if __name__ == "__main__":
    unittest.main()
