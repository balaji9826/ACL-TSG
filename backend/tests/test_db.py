"""Unit tests for ACL-TSG SQLite persistence (`backend/app/db.py`)."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile
import unittest

from backend.app.db import (
    ACLTSGDatabase,
    DatabaseArtifactMissingError,
    DatabaseError,
    DatabaseNotFoundError,
    SCHEMA_VERSION,
)


class SQLitePersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db_path = self.root / "storage" / "acl_tsg.db"
        self.db = ACLTSGDatabase(self.db_path)
        self.db.init_db()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_init_db_creates_tables_indexes_and_schema_version(self) -> None:
        self.assertTrue(self.db_path.is_file())
        self.assertEqual(self.db.get_schema_version(), SCHEMA_VERSION)
        tables = set(self.db.list_tables())
        expected = {
            "schema_migrations",
            "datasets",
            "dataset_metadata",
            "rules",
            "conflict_scans",
            "generation_jobs",
            "generation_results",
            "experiment_history",
        }
        self.assertTrue(expected.issubset(tables))
        # Idempotent re-initialization preserves version
        self.assertEqual(self.db.init_db(), SCHEMA_VERSION)

        conn = sqlite3.connect(str(self.db_path))
        try:
            indexes = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_%'"
                ).fetchall()
            }
        finally:
            conn.close()
        self.assertEqual(
            indexes,
            {
                "idx_datasets_created_at",
                "idx_rules_enabled_kind_priority",
                "idx_conflict_scans_created_at",
                "idx_generation_jobs_status_created",
                "idx_generation_jobs_dataset_id",
                "idx_experiment_history_category_created",
            },
        )

    def test_dataset_and_metadata_roundtrip_and_missing_file_handling(self) -> None:
        csv_file = self.root / "sample.csv"
        csv_file.write_text("Open,High,Low,Close,Volume\n10,12,9,11,100\n", encoding="utf-8")

        created = self.db.create_dataset(
            filename="sample.csv",
            stored_path=csv_file,
            source_type="upload",
            file_size_bytes=csv_file.stat().st_size,
            sha256="abc123",
            row_count=1,
            column_count=5,
            ohlcv_compatible=True,
            missing_values=0,
            missing_percentage=0.0,
            has_timestamp=False,
            timestamp_column=None,
            columns=["Open", "High", "Low", "Close", "Volume"],
            column_stats=[{"name": "Open", "dtype": "float64", "non_null": 1}],
            preview=[{"Open": 10, "High": 12, "Low": 9, "Close": 11, "Volume": 100}],
            quality={"completeness": 100.0},
            ohlcv_mapping={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"},
        )
        self.assertTrue(created["file_exists"])
        self.assertTrue(created["ohlcv_compatible"])
        self.assertEqual(created["columns"], ["Open", "High", "Low", "Close", "Volume"])
        self.assertEqual(len(self.db.list_datasets()), 1)
        self.assertEqual(self.db.verify_dataset_file(created["id"]), csv_file.resolve())

        csv_file.unlink()
        refetched = self.db.get_dataset(created["id"])
        self.assertFalse(refetched["file_exists"])
        with self.assertRaises(DatabaseArtifactMissingError):
            self.db.verify_dataset_file(created["id"])

    def test_rules_crud_and_parameterized_sql_injection_safety(self) -> None:
        malicious_name = "test'); DROP TABLE rules;--"
        saved = self.db.upsert_rule(
            rule_id="r_close_min",
            name=malicious_name,
            feature="close",
            operator="ge",
            threshold=10.5,
            kind="hard",
            priority=20,
            weight=1.0,
            tolerance=0.0,
            enabled=True,
            description="Parameterized SQL guard test",
        )
        self.assertEqual(saved["name"], malicious_name)
        self.assertEqual(saved["threshold"], 10.5)

        self.db.upsert_rule(
            rule_id="r_open_band",
            name="Open Band",
            feature="open",
            operator="between",
            threshold=[5.0, 15.0],
            kind="soft",
            priority=40,
            weight=2.0,
            tolerance=0.1,
            enabled=False,
        )
        self.assertEqual(len(self.db.list_rules()), 2)
        self.assertEqual(len(self.db.list_rules(enabled_only=True)), 1)
        self.assertTrue(self.db.delete_rule("r_open_band"))
        with self.assertRaises(DatabaseNotFoundError):
            self.db.get_rule("r_open_band")

    def test_conflict_scan_jobs_results_and_experiment_history_constraints(self) -> None:
        # Foreign key prevents creating job for nonexistent dataset
        with self.assertRaises(DatabaseNotFoundError):
            self.db.create_generation_job(dataset_id="missing_ds", config={"epochs": 1})

        csv_file = self.root / "stock.csv"
        csv_file.write_text("Open,High,Low,Close,Volume\n10,12,9,11,100\n", encoding="utf-8")
        ds = self.db.create_dataset(
            filename="stock.csv",
            stored_path=csv_file,
            file_size_bytes=csv_file.stat().st_size,
            sha256="deadbeef",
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

        scan = self.db.record_conflict_scan(
            status="sat",
            can_train=True,
            hard_conflicts=[],
            soft_tradeoffs=[],
            unknown_rule_ids=[],
            recommendations=[],
            rules_snapshot=[],
        )
        job = self.db.create_generation_job(
            dataset_id=ds["id"],
            conflict_scan_id=scan["id"],
            config={"epochs": 1, "sequence_length": 8, "hidden_dim": 8, "recovery_input_skip": False},
        )
        self.assertEqual(job["run_kind"], "demonstration")
        self.assertTrue(self.db.has_active_job())

        out_dir = self.root / "exp_1"
        out_dir.mkdir()
        files = {}
        for name in ("baseline.csv", "repaired.csv", "report.json", "config.json", "scaler.json"):
            p = out_dir / name
            p.write_text("ok", encoding="utf-8")
            files[name] = p

        self.db.update_generation_job(
            job["id"],
            status="completed",
            progress_pct=100.0,
            progress_message="Completed",
            output_dir=out_dir,
            log_append="Training finished",
            started=True,
            completed=True,
        )
        self.assertFalse(self.db.has_active_job())

        res = self.db.record_generation_result(
            job_id=job["id"],
            baseline_csv_path=files["baseline.csv"],
            repaired_csv_path=files["repaired.csv"],
            report_json_path=files["report.json"],
            config_json_path=files["config.json"],
            scaler_json_path=files["scaler.json"],
            generated_sequences=10,
            sequence_length=8,
            generated_timepoints=80,
            baseline_violations=5,
            repaired_violations=0,
            changed_rows=3,
            changed_values=6,
            training_seconds=0.5,
            execution_seconds=0.7,
            summary={"baseline_violations": 5, "repaired_violations": 0},
        )
        self.assertEqual(res["repaired_violations"], 0)
        self.assertEqual(
            self.db.resolve_result_artifact(job["id"], "repaired"),
            files["repaired.csv"].resolve(),
        )

        files["repaired.csv"].unlink()
        with self.assertRaises(DatabaseArtifactMissingError):
            self.db.resolve_result_artifact(job["id"], "repaired")

        exp = self.db.record_experiment_history(
            job_id=job["id"],
            dataset_id=ds["id"],
            name="Demo Run #1",
            category="demonstration_run",
            model_name="TimeGAN + OHLCV Repair (Demo)",
            status="completed",
            is_demonstration=True,
            summary_metrics={"repaired_violations": 0},
            artifact_dir=out_dir,
        )
        self.assertTrue(exp["is_demonstration"])
        self.assertEqual(len(self.db.list_experiment_history(category="demonstration_run")), 1)

    def test_mark_stale_active_jobs_failed_and_check_constraint(self) -> None:
        csv_file = self.root / "stock2.csv"
        csv_file.write_text("Open,High,Low,Close,Volume\n10,12,9,11,100\n", encoding="utf-8")
        ds = self.db.create_dataset(
            filename="stock2.csv",
            stored_path=csv_file,
            file_size_bytes=csv_file.stat().st_size,
            sha256="beef",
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
        job = self.db.create_generation_job(dataset_id=ds["id"], config={"epochs": 1})
        changed = self.db.mark_stale_active_jobs_failed()
        self.assertEqual(changed, 1)
        self.assertEqual(self.db.get_generation_job(job["id"])["status"], "failed")

        with self.assertRaises(DatabaseError):
            self.db.upsert_rule(
                rule_id="bad_kind",
                name="Bad",
                feature="close",
                operator="ge",
                threshold=1.0,
                kind="invalid_kind",
            )


if __name__ == "__main__":
    unittest.main()
