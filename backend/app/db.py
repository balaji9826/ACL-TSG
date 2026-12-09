"""SQLite persistence layer for the ACL-TSG web application.

Uses Python's built-in ``sqlite3`` module with parameterized queries,
foreign-key enforcement, schema versioning, and disk-path references for large
CSV/JSON generation artifacts. Never stores secrets or environment credentials.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator, Mapping, Sequence
from uuid import uuid4


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = REPO_ROOT / "storage" / "acl_tsg.db"
SCHEMA_VERSION = 2


class DatabaseError(RuntimeError):
    """Base exception for SQLite persistence errors."""


class DatabaseNotFoundError(DatabaseError):
    """Raised when a requested database record does not exist."""


class DatabaseArtifactMissingError(DatabaseError):
    """Raised when a file path referenced in SQLite is missing on disk."""


class DatabaseConflictError(DatabaseError):
    """Raised when a concurrency or uniqueness rule prevents the operation."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _json_loads(raw: str | None, default: Any = None) -> Any:
    if raw is None or raw == "":
        return default
    return json.loads(raw)


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    stored_path TEXT NOT NULL UNIQUE,
    source_type TEXT NOT NULL DEFAULT 'upload' CHECK (source_type IN ('upload', 'sample')),
    file_size_bytes INTEGER NOT NULL CHECK (file_size_bytes >= 0),
    sha256 TEXT NOT NULL,
    row_count INTEGER NOT NULL CHECK (row_count >= 0),
    column_count INTEGER NOT NULL CHECK (column_count >= 0),
    ohlcv_compatible INTEGER NOT NULL CHECK (ohlcv_compatible IN (0, 1)),
    missing_values INTEGER NOT NULL DEFAULT 0 CHECK (missing_values >= 0),
    missing_percentage REAL NOT NULL DEFAULT 0.0,
    has_timestamp INTEGER NOT NULL DEFAULT 0 CHECK (has_timestamp IN (0, 1)),
    timestamp_column TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_metadata (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id TEXT NOT NULL UNIQUE REFERENCES datasets(id) ON DELETE CASCADE,
    columns_json TEXT NOT NULL,
    column_stats_json TEXT NOT NULL,
    preview_json TEXT NOT NULL,
    quality_json TEXT NOT NULL,
    ohlcv_mapping_json TEXT,
    validation_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rules (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    feature TEXT NOT NULL,
    operator TEXT NOT NULL,
    threshold_json TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('hard', 'soft')),
    priority INTEGER NOT NULL DEFAULT 50 CHECK (priority >= 0 AND priority <= 100),
    weight REAL NOT NULL DEFAULT 1.0 CHECK (weight >= 0.0),
    tolerance REAL NOT NULL DEFAULT 0.0 CHECK (tolerance >= 0.0),
    enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conflict_scans (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('sat', 'unsat', 'unknown')),
    can_train INTEGER NOT NULL CHECK (can_train IN (0, 1)),
    hard_conflicts_json TEXT NOT NULL,
    soft_tradeoffs_json TEXT NOT NULL,
    unknown_rule_ids_json TEXT NOT NULL,
    recommendations_json TEXT NOT NULL,
    rules_snapshot_json TEXT NOT NULL,
    price_floor REAL NOT NULL DEFAULT 1e-12,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS generation_jobs (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE RESTRICT,
    conflict_scan_id TEXT REFERENCES conflict_scans(id) ON DELETE SET NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    run_kind TEXT NOT NULL DEFAULT 'demonstration' CHECK (run_kind IN ('demonstration')),
    config_json TEXT NOT NULL,
    progress_pct REAL NOT NULL DEFAULT 0.0 CHECK (progress_pct >= 0.0 AND progress_pct <= 100.0),
    progress_message TEXT NOT NULL DEFAULT 'Queued',
    output_dir TEXT,
    log_text TEXT NOT NULL DEFAULT '',
    error_message TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS generation_results (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL UNIQUE REFERENCES generation_jobs(id) ON DELETE CASCADE,
    baseline_csv_path TEXT NOT NULL,
    repaired_csv_path TEXT NOT NULL,
    report_json_path TEXT NOT NULL,
    config_json_path TEXT NOT NULL,
    scaler_json_path TEXT NOT NULL,
    acl_csv_path TEXT,
    acl_repaired_csv_path TEXT,
    generated_sequences INTEGER NOT NULL CHECK (generated_sequences >= 0),
    sequence_length INTEGER NOT NULL CHECK (sequence_length >= 1),
    generated_timepoints INTEGER NOT NULL CHECK (generated_timepoints >= 0),
    baseline_violations INTEGER NOT NULL CHECK (baseline_violations >= 0),
    repaired_violations INTEGER NOT NULL CHECK (repaired_violations >= 0),
    changed_rows INTEGER NOT NULL CHECK (changed_rows >= 0),
    changed_values INTEGER NOT NULL CHECK (changed_values >= 0),
    training_seconds REAL NOT NULL CHECK (training_seconds >= 0.0),
    execution_seconds REAL NOT NULL CHECK (execution_seconds >= 0.0),
    summary_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiment_history (
    id TEXT PRIMARY KEY,
    job_id TEXT REFERENCES generation_jobs(id) ON DELETE SET NULL,
    dataset_id TEXT REFERENCES datasets(id) ON DELETE SET NULL,
    name TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('demonstration_run', 'historical_reference')),
    model_name TEXT NOT NULL,
    status TEXT NOT NULL,
    is_demonstration INTEGER NOT NULL DEFAULT 1 CHECK (is_demonstration IN (0, 1)),
    summary_metrics_json TEXT NOT NULL,
    artifact_dir TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_datasets_created_at
    ON datasets(created_at DESC);

CREATE INDEX IF NOT EXISTS idx_rules_enabled_kind_priority
    ON rules(enabled, kind, priority);

CREATE INDEX IF NOT EXISTS idx_conflict_scans_created_at
    ON conflict_scans(created_at DESC);

CREATE INDEX IF NOT EXISTS idx_generation_jobs_status_created
    ON generation_jobs(status, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_generation_jobs_dataset_id
    ON generation_jobs(dataset_id);

CREATE INDEX IF NOT EXISTS idx_experiment_history_category_created
    ON experiment_history(category, created_at DESC);
"""


class ACLTSGDatabase:
    """Thread-safe parameterized SQLite persistence manager for ACL-TSG."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        base_dir: str | Path | None = None,
    ) -> None:
        self.base_dir = (Path(base_dir) if base_dir is not None else REPO_ROOT).expanduser().resolve()
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path = self.db_path.expanduser().resolve()

    def _validate_raw_path_text(self, raw_value: str) -> None:
        if not raw_value or "\x00" in raw_value:
            raise ValueError("Artifact path is empty or contains invalid characters.")
        normalized = raw_value.replace("\\", "/")
        parts = Path(normalized).parts
        if ".." in parts:
            raise ValueError("Unsafe path traversal ('..') is not permitted.")

    def _to_stored_path(self, raw_path: str | Path) -> str:
        """Convert an input path to a safe POSIX path relative to ``base_dir`` when inside it."""
        raw_str = str(raw_path)
        self._validate_raw_path_text(raw_str)
        candidate = Path(raw_str).expanduser()
        resolved = (
            (self.base_dir / candidate).resolve()
            if not candidate.is_absolute()
            else candidate.resolve()
        )
        try:
            rel = resolved.relative_to(self.base_dir)
            return rel.as_posix()
        except ValueError:
            return str(resolved)

    def _resolve_stored_path(self, stored_value: str | Path) -> Path:
        """Resolve a stored relative or legacy absolute path safely without allowing traversal."""
        raw_str = str(stored_value)
        self._validate_raw_path_text(raw_str)
        normalized = raw_str.replace("\\", "/")
        candidate = Path(normalized)
        if not candidate.is_absolute():
            resolved = (self.base_dir / candidate).resolve()
            try:
                resolved.relative_to(self.base_dir)
            except ValueError as exc:
                raise ValueError("Relative artifact path escapes the configured base directory.") from exc
            return resolved

        resolved = candidate.expanduser().resolve()
        if resolved.exists():
            return resolved

        # Legacy Windows/POSIX absolute paths saved before Stage A remain portable if moved.
        lower = normalized.lower()
        for anchor in ("/storage/", "/timegan/"):
            idx = lower.find(anchor)
            if idx != -1:
                suffix = normalized[idx + 1 :]
                fallback = (self.base_dir / suffix).resolve()
                try:
                    fallback.relative_to(self.base_dir)
                except ValueError:
                    continue
                if fallback.exists():
                    return fallback
        return resolved

    def _to_display_path(self, stored_value: str | Path) -> str:
        resolved = self._resolve_stored_path(stored_value)
        try:
            return resolved.relative_to(self.base_dir).as_posix()
        except ValueError:
            return str(resolved)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=10.0,
                isolation_level=None,
                check_same_thread=False,
            )
        except OSError as exc:
            raise DatabaseError(f"Could not prepare database directory {self.db_path.parent}: {exc}") from exc
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not connect to SQLite database {self.db_path}: {exc}") from exc

        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            conn.execute("BEGIN;")
            yield conn
            conn.commit()
        except DatabaseError:
            conn.rollback()
            raise
        except sqlite3.Error as exc:
            conn.rollback()
            raise DatabaseError(f"SQLite operation failed on {self.db_path}: {exc}") from exc
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> int:
        """Create tables/indexes idempotently and record the schema version."""
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=10.0,
                isolation_level=None,
                check_same_thread=False,
            )
        except (OSError, sqlite3.Error) as exc:
            raise DatabaseError(f"Failed to initialize SQLite database {self.db_path}: {exc}") from exc

        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            conn.executescript(_SCHEMA_SQL)
            meta_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(dataset_metadata)").fetchall()
            }
            if "validation_json" not in meta_cols:
                conn.execute(
                    "ALTER TABLE dataset_metadata ADD COLUMN validation_json TEXT NOT NULL DEFAULT '{}'"
                )
            migrations = [
                (1, "Initial ACL-TSG SQLite schema"),
                (2, "Add validation_json column to dataset_metadata"),
            ]
            for version, desc in migrations:
                existing = conn.execute(
                    "SELECT version FROM schema_migrations WHERE version = ?",
                    (version,),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        "INSERT INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                        (version, _utc_now_iso(), desc),
                    )
            return self.get_schema_version(conn=conn)
        except sqlite3.Error as exc:
            raise DatabaseError(f"Schema initialization failed on {self.db_path}: {exc}") from exc
        finally:
            conn.close()

    def get_schema_version(self, *, conn: sqlite3.Connection | None = None) -> int:
        if conn is not None:
            row = conn.execute("SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations").fetchone()
            return int(row["v"]) if row is not None else 0
        with self._connection() as managed:
            row = managed.execute("SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations").fetchone()
            return int(row["v"]) if row is not None else 0

    def list_tables(self) -> list[str]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            return [str(row["name"]) for row in rows]

    def get_table_counts(self) -> dict[str, int]:
        tables = (
            "datasets",
            "rules",
            "conflict_scans",
            "generation_jobs",
            "experiment_history",
        )
        with self._connection() as conn:
            return {
                table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                for table in tables
            }

    # ------------------------------------------------------------------
    # Datasets & Metadata
    # ------------------------------------------------------------------

    def create_dataset(
        self,
        *,
        filename: str,
        stored_path: str | Path,
        source_type: str = "upload",
        file_size_bytes: int,
        sha256: str,
        row_count: int,
        column_count: int,
        ohlcv_compatible: bool,
        missing_values: int,
        missing_percentage: float,
        has_timestamp: bool = False,
        timestamp_column: str | None = None,
        columns: Sequence[str],
        column_stats: Sequence[Mapping[str, Any]],
        preview: Sequence[Mapping[str, Any]],
        quality: Mapping[str, Any],
        ohlcv_mapping: Mapping[str, str] | None = None,
        validation: Mapping[str, Any] | None = None,
        dataset_id: str | None = None,
    ) -> dict[str, Any]:
        resolved_path = self._to_stored_path(stored_path)
        record_id = dataset_id or uuid4().hex
        now = _utc_now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO datasets (
                    id, filename, stored_path, source_type, file_size_bytes, sha256,
                    row_count, column_count, ohlcv_compatible, missing_values,
                    missing_percentage, has_timestamp, timestamp_column, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    filename,
                    resolved_path,
                    source_type,
                    int(file_size_bytes),
                    sha256,
                    int(row_count),
                    int(column_count),
                    1 if ohlcv_compatible else 0,
                    int(missing_values),
                    float(missing_percentage),
                    1 if has_timestamp else 0,
                    timestamp_column,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO dataset_metadata (
                    dataset_id, columns_json, column_stats_json, preview_json,
                    quality_json, ohlcv_mapping_json, validation_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    _json_dumps(list(columns)),
                    _json_dumps(list(column_stats)),
                    _json_dumps(list(preview)),
                    _json_dumps(dict(quality)),
                    _json_dumps(dict(ohlcv_mapping)) if ohlcv_mapping is not None else None,
                    _json_dumps(dict(validation)) if validation is not None else "{}",
                    now,
                ),
            )
        return self.get_dataset(record_id)

    def _hydrate_dataset(self, row: sqlite3.Row) -> dict[str, Any]:
        resolved_path = self._resolve_stored_path(row["stored_path"])
        return {
            "id": row["id"],
            "filename": row["filename"],
            "stored_path": self._to_display_path(resolved_path),
            "file_exists": resolved_path.is_file(),
            "source_type": row["source_type"],
            "file_size_bytes": int(row["file_size_bytes"]),
            "sha256": row["sha256"],
            "row_count": int(row["row_count"]),
            "column_count": int(row["column_count"]),
            "ohlcv_compatible": bool(row["ohlcv_compatible"]),
            "missing_values": int(row["missing_values"]),
            "missing_percentage": float(row["missing_percentage"]),
            "has_timestamp": bool(row["has_timestamp"]),
            "timestamp_column": row["timestamp_column"],
            "created_at": row["created_at"],
            "columns": _json_loads(row["columns_json"], []),
            "column_stats": _json_loads(row["column_stats_json"], []),
            "preview": _json_loads(row["preview_json"], []),
            "quality": _json_loads(row["quality_json"], {}),
            "ohlcv_mapping": _json_loads(row["ohlcv_mapping_json"], None),
            "validation": _json_loads(row["validation_json"], {}),
            "metadata_updated_at": row["updated_at"],
        }

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT d.*, m.columns_json, m.column_stats_json, m.preview_json,
                       m.quality_json, m.ohlcv_mapping_json, m.validation_json, m.updated_at
                FROM datasets d
                JOIN dataset_metadata m ON m.dataset_id = d.id
                WHERE d.id = ?
                """,
                (dataset_id,),
            ).fetchone()
            if row is None:
                raise DatabaseNotFoundError(f"Dataset not found: {dataset_id}")
            return self._hydrate_dataset(row)

    def get_dataset_by_path(self, stored_path: str | Path) -> dict[str, Any] | None:
        preferred = self._to_stored_path(stored_path)
        legacy_abs = str(Path(stored_path).expanduser().resolve())
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT d.*, m.columns_json, m.column_stats_json, m.preview_json,
                       m.quality_json, m.ohlcv_mapping_json, m.validation_json, m.updated_at
                FROM datasets d
                JOIN dataset_metadata m ON m.dataset_id = d.id
                WHERE d.stored_path IN (?, ?)
                """,
                (preferred, legacy_abs),
            ).fetchone()
            return self._hydrate_dataset(row) if row is not None else None

    def list_datasets(self, *, limit: int = 100) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT d.*, m.columns_json, m.column_stats_json, m.preview_json,
                       m.quality_json, m.ohlcv_mapping_json, m.validation_json, m.updated_at
                FROM datasets d
                JOIN dataset_metadata m ON m.dataset_id = d.id
                ORDER BY d.created_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [self._hydrate_dataset(row) for row in rows]

    def verify_dataset_file(self, dataset_id: str) -> Path:
        with self._connection() as conn:
            row = conn.execute("SELECT stored_path FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            if row is None:
                raise DatabaseNotFoundError(f"Dataset not found: {dataset_id}")
            path = self._resolve_stored_path(row["stored_path"])
        if not path.is_file():
            raise DatabaseArtifactMissingError(
                f"Dataset file for {dataset_id} is missing on disk."
            )
        return path

    def get_dataset_dependencies(self, dataset_id: str) -> dict[str, Any]:
        with self._connection() as conn:
            ds_row = conn.execute("SELECT id, filename FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            if ds_row is None:
                raise DatabaseNotFoundError(f"Dataset not found: {dataset_id}")
            job_rows = conn.execute(
                "SELECT id, status FROM generation_jobs WHERE dataset_id = ? ORDER BY created_at DESC",
                (dataset_id,),
            ).fetchall()
            exp_rows = conn.execute(
                "SELECT id FROM experiment_history WHERE dataset_id = ? ORDER BY created_at DESC",
                (dataset_id,),
            ).fetchall()
        job_ids = [str(row["id"]) for row in job_rows]
        active_job_ids = [str(row["id"]) for row in job_rows if row["status"] in ("queued", "running")]
        experiment_ids = [str(row["id"]) for row in exp_rows]
        return {
            "dataset_id": dataset_id,
            "filename": str(ds_row["filename"]),
            "job_ids": job_ids,
            "active_job_ids": active_job_ids,
            "experiment_ids": experiment_ids,
            "can_delete": len(job_ids) == 0 and len(experiment_ids) == 0,
        }

    def delete_dataset(
        self,
        dataset_id: str,
        *,
        allowed_upload_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        deleted_file = False
        file_to_unlink: Path | None = None
        allowed_dir_resolved = (
            Path(allowed_upload_dir).expanduser().resolve() if allowed_upload_dir is not None else None
        )

        with self._connection() as conn:
            ds_row = conn.execute(
                "SELECT id, filename, stored_path, source_type FROM datasets WHERE id = ?",
                (dataset_id,),
            ).fetchone()
            if ds_row is None:
                raise DatabaseNotFoundError(f"Dataset not found: {dataset_id}")

            job_count = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM generation_jobs WHERE dataset_id = ?",
                    (dataset_id,),
                ).fetchone()["cnt"]
            )
            exp_count = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM experiment_history WHERE dataset_id = ?",
                    (dataset_id,),
                ).fetchone()["cnt"]
            )
            if job_count > 0 or exp_count > 0:
                raise DatabaseConflictError(
                    f"Dataset '{ds_row['filename']}' cannot be deleted because it is referenced by "
                    f"{job_count} generation job(s) and {exp_count} experiment record(s)."
                )

            shared_refs = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM datasets WHERE stored_path = ? AND id != ?",
                    (ds_row["stored_path"], dataset_id),
                ).fetchone()["cnt"]
            )
            conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))

            if ds_row["source_type"] == "upload" and shared_refs == 0:
                try:
                    candidate = self._resolve_stored_path(ds_row["stored_path"])
                    if candidate.is_file():
                        if allowed_dir_resolved is None:
                            file_to_unlink = candidate
                        else:
                            try:
                                candidate.resolve().relative_to(allowed_dir_resolved)
                                file_to_unlink = candidate
                            except ValueError:
                                file_to_unlink = None
                except ValueError:
                    file_to_unlink = None

        if file_to_unlink is not None:
            try:
                file_to_unlink.unlink(missing_ok=True)
                deleted_file = True
            except OSError:
                deleted_file = False

        return {
            "deleted": True,
            "dataset_id": dataset_id,
            "filename": str(ds_row["filename"]),
            "deleted_file": deleted_file,
        }

    # ------------------------------------------------------------------
    # Rules & Configurations
    # ------------------------------------------------------------------

    def upsert_rule(
        self,
        *,
        rule_id: str,
        name: str,
        feature: str,
        operator: str,
        threshold: float | Sequence[float],
        kind: str = "soft",
        priority: int = 50,
        weight: float = 1.0,
        tolerance: float = 0.0,
        enabled: bool = True,
        description: str = "",
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        threshold_payload = list(threshold) if isinstance(threshold, (tuple, list)) else float(threshold)
        with self._connection() as conn:
            existing = conn.execute("SELECT created_at FROM rules WHERE id = ?", (rule_id,)).fetchone()
            created_at = existing["created_at"] if existing is not None else now
            conn.execute(
                """
                INSERT INTO rules (
                    id, name, feature, operator, threshold_json, kind,
                    priority, weight, tolerance, enabled, description, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    feature = excluded.feature,
                    operator = excluded.operator,
                    threshold_json = excluded.threshold_json,
                    kind = excluded.kind,
                    priority = excluded.priority,
                    weight = excluded.weight,
                    tolerance = excluded.tolerance,
                    enabled = excluded.enabled,
                    description = excluded.description,
                    updated_at = excluded.updated_at
                """,
                (
                    rule_id,
                    name,
                    feature,
                    operator,
                    _json_dumps(threshold_payload),
                    kind,
                    int(priority),
                    float(weight),
                    float(tolerance),
                    1 if enabled else 0,
                    description,
                    created_at,
                    now,
                ),
            )
        return self.get_rule(rule_id)

    def _hydrate_rule(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "feature": row["feature"],
            "operator": row["operator"],
            "threshold": _json_loads(row["threshold_json"]),
            "kind": row["kind"],
            "priority": int(row["priority"]),
            "weight": float(row["weight"]),
            "tolerance": float(row["tolerance"]),
            "enabled": bool(row["enabled"]),
            "description": row["description"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_rule(self, rule_id: str) -> dict[str, Any]:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM rules WHERE id = ?", (rule_id,)).fetchone()
            if row is None:
                raise DatabaseNotFoundError(f"Rule not found: {rule_id}")
            return self._hydrate_rule(row)

    def list_rules(self, *, enabled_only: bool = False) -> list[dict[str, Any]]:
        query = "SELECT * FROM rules"
        params: tuple[Any, ...] = ()
        if enabled_only:
            query += " WHERE enabled = ?"
            params = (1,)
        query += " ORDER BY priority ASC, id ASC"
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._hydrate_rule(row) for row in rows]

    def delete_rule(self, rule_id: str) -> bool:
        with self._connection() as conn:
            cur = conn.execute("DELETE FROM rules WHERE id = ?", (rule_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Conflict Scans
    # ------------------------------------------------------------------

    def record_conflict_scan(
        self,
        *,
        status: str,
        can_train: bool,
        hard_conflicts: Sequence[Mapping[str, Any]],
        soft_tradeoffs: Sequence[Mapping[str, Any]],
        unknown_rule_ids: Sequence[str],
        recommendations: Sequence[Mapping[str, Any]],
        rules_snapshot: Sequence[Mapping[str, Any]],
        price_floor: float = 1e-12,
        scan_id: str | None = None,
    ) -> dict[str, Any]:
        record_id = scan_id or uuid4().hex
        now = _utc_now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO conflict_scans (
                    id, status, can_train, hard_conflicts_json, soft_tradeoffs_json,
                    unknown_rule_ids_json, recommendations_json, rules_snapshot_json,
                    price_floor, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    status,
                    1 if can_train else 0,
                    _json_dumps(list(hard_conflicts)),
                    _json_dumps(list(soft_tradeoffs)),
                    _json_dumps(list(unknown_rule_ids)),
                    _json_dumps(list(recommendations)),
                    _json_dumps(list(rules_snapshot)),
                    float(price_floor),
                    now,
                ),
            )
        return self.get_conflict_scan(record_id)

    def _hydrate_conflict_scan(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "status": row["status"],
            "can_train": bool(row["can_train"]),
            "hard_conflicts": _json_loads(row["hard_conflicts_json"], []),
            "soft_tradeoffs": _json_loads(row["soft_tradeoffs_json"], []),
            "unknown_rule_ids": _json_loads(row["unknown_rule_ids_json"], []),
            "recommendations": _json_loads(row["recommendations_json"], []),
            "rules_snapshot": _json_loads(row["rules_snapshot_json"], []),
            "price_floor": float(row["price_floor"]),
            "created_at": row["created_at"],
        }

    def get_conflict_scan(self, scan_id: str) -> dict[str, Any]:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM conflict_scans WHERE id = ?", (scan_id,)).fetchone()
            if row is None:
                raise DatabaseNotFoundError(f"Conflict scan not found: {scan_id}")
            return self._hydrate_conflict_scan(row)

    def list_conflict_scans(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM conflict_scans ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [self._hydrate_conflict_scan(row) for row in rows]

    # ------------------------------------------------------------------
    # Generation Jobs & Results
    # ------------------------------------------------------------------

    ARTIFACT_COLUMN_MAP: dict[str, str] = {
        "baseline": "baseline_csv_path",
        "repaired": "repaired_csv_path",
        "report": "report_json_path",
        "config": "config_json_path",
        "scaler": "scaler_json_path",
        "acl": "acl_csv_path",
        "acl_repaired": "acl_repaired_csv_path",
    }

    def create_generation_job(
        self,
        *,
        dataset_id: str,
        config: Mapping[str, Any],
        conflict_scan_id: str | None = None,
        output_dir: str | Path | None = None,
        job_id: str | None = None,
        max_active_jobs: int | None = None,
    ) -> dict[str, Any]:
        self.verify_dataset_file(dataset_id)
        record_id = job_id or f"job_{uuid4().hex[:12]}"
        now = _utc_now_iso()
        resolved_output = self._to_stored_path(output_dir) if output_dir else None
        with self._connection() as conn:
            if max_active_jobs is not None:
                active_count = int(
                    conn.execute(
                        "SELECT COUNT(*) AS cnt FROM generation_jobs WHERE status IN ('queued', 'running')"
                    ).fetchone()["cnt"]
                )
                if active_count >= max_active_jobs:
                    raise DatabaseConflictError(
                        f"Active generation job limit reached ({active_count}/{max_active_jobs}). "
                        "Wait for the current job to finish before starting another."
                    )
            conn.execute(
                """
                INSERT INTO generation_jobs (
                    id, dataset_id, conflict_scan_id, status, run_kind, config_json,
                    progress_pct, progress_message, output_dir, log_text, error_message,
                    created_at, started_at, completed_at
                ) VALUES (?, ?, ?, 'queued', 'demonstration', ?, 0.0, 'Queued', ?, '', NULL, ?, NULL, NULL)
                """,
                (
                    record_id,
                    dataset_id,
                    conflict_scan_id,
                    _json_dumps(dict(config)),
                    resolved_output,
                    now,
                ),
            )
        return self.get_generation_job(record_id)

    def update_generation_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress_pct: float | None = None,
        progress_message: str | None = None,
        output_dir: str | Path | None = None,
        log_append: str | None = None,
        error_message: str | None = None,
        started: bool = False,
        completed: bool = False,
    ) -> dict[str, Any]:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM generation_jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise DatabaseNotFoundError(f"Generation job not found: {job_id}")
            new_status = status if status is not None else row["status"]
            new_pct = float(progress_pct) if progress_pct is not None else float(row["progress_pct"])
            new_msg = progress_message if progress_message is not None else row["progress_message"]
            new_out = (
                self._to_stored_path(output_dir)
                if output_dir is not None
                else row["output_dir"]
            )
            new_log = row["log_text"]
            if log_append:
                new_log = f"{new_log}\n{log_append}".lstrip("\n")
            new_err = error_message if error_message is not None else row["error_message"]
            new_started = _utc_now_iso() if started and row["started_at"] is None else row["started_at"]
            new_completed = _utc_now_iso() if completed else row["completed_at"]
            conn.execute(
                """
                UPDATE generation_jobs
                SET status = ?, progress_pct = ?, progress_message = ?, output_dir = ?,
                    log_text = ?, error_message = ?, started_at = ?, completed_at = ?
                WHERE id = ?
                """,
                (
                    new_status,
                    new_pct,
                    new_msg,
                    new_out,
                    new_log,
                    new_err,
                    new_started,
                    new_completed,
                    job_id,
                ),
            )
        return self.get_generation_job(job_id)

    def _hydrate_job(self, row: sqlite3.Row) -> dict[str, Any]:
        raw_out = row["output_dir"]
        display_out: str | None = None
        if raw_out:
            try:
                display_out = self._to_display_path(raw_out)
            except ValueError:
                display_out = str(raw_out)
        return {
            "id": row["id"],
            "dataset_id": row["dataset_id"],
            "conflict_scan_id": row["conflict_scan_id"],
            "status": row["status"],
            "run_kind": row["run_kind"],
            "config": _json_loads(row["config_json"], {}),
            "progress_pct": float(row["progress_pct"]),
            "progress_message": row["progress_message"],
            "output_dir": display_out,
            "log_text": row["log_text"],
            "error_message": row["error_message"],
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "completed_at": row["completed_at"],
        }

    def get_generation_job(self, job_id: str) -> dict[str, Any]:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM generation_jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise DatabaseNotFoundError(f"Generation job not found: {job_id}")
            return self._hydrate_job(row)

    def list_generation_jobs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM generation_jobs ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [self._hydrate_job(row) for row in rows]

    def has_active_job(self) -> bool:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM generation_jobs WHERE status IN ('queued', 'running') LIMIT 1"
            ).fetchone()
            return row is not None

    def mark_stale_active_jobs_failed(self, reason: str = "Server restarted before job completed.") -> int:
        now = _utc_now_iso()
        with self._connection() as conn:
            cur = conn.execute(
                """
                UPDATE generation_jobs
                SET status = 'failed',
                    progress_message = 'Failed (interrupted)',
                    error_message = ?,
                    completed_at = ?
                WHERE status IN ('queued', 'running')
                """,
                (reason, now),
            )
            return int(cur.rowcount)

    def cancel_job_if_queued(
        self,
        job_id: str,
        *,
        reason: str = "Cancelled by user before execution started.",
    ) -> dict[str, Any] | None:
        now = _utc_now_iso()
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM generation_jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise DatabaseNotFoundError(f"Generation job not found: {job_id}")
            if row["status"] != "queued":
                return None
            new_log = f"{row['log_text']}\n[runner] {reason}".lstrip("\n")
            conn.execute(
                """
                UPDATE generation_jobs
                SET status = 'cancelled',
                    progress_message = 'Cancelled before execution',
                    error_message = ?,
                    log_text = ?,
                    completed_at = ?
                WHERE id = ? AND status = 'queued'
                """,
                (reason, new_log, now, job_id),
            )
        return self.get_generation_job(job_id)

    def mark_job_cancelled(
        self,
        job_id: str,
        *,
        progress_message: str = "Cancelled at checkpoint",
        error_message: str | None = "Cancelled by user.",
        log_append: str | None = None,
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM generation_jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise DatabaseNotFoundError(f"Generation job not found: {job_id}")
            if row["status"] in ("completed", "failed"):
                raise DatabaseConflictError(f"Cannot cancel job in terminal state '{row['status']}'.")
            if row["status"] == "cancelled":
                return self._hydrate_job(row)
            new_log = row["log_text"]
            if log_append:
                new_log = f"{new_log}\n{log_append}".lstrip("\n")
            conn.execute(
                """
                UPDATE generation_jobs
                SET status = 'cancelled',
                    progress_message = ?,
                    error_message = ?,
                    log_text = ?,
                    completed_at = COALESCE(completed_at, ?)
                WHERE id = ? AND status IN ('queued', 'running')
                """,
                (progress_message, error_message, new_log, now, job_id),
            )
        return self.get_generation_job(job_id)

    def record_generation_result(
        self,
        *,
        job_id: str,
        baseline_csv_path: str | Path,
        repaired_csv_path: str | Path,
        report_json_path: str | Path,
        config_json_path: str | Path,
        scaler_json_path: str | Path,
        acl_csv_path: str | Path | None = None,
        acl_repaired_csv_path: str | Path | None = None,
        generated_sequences: int,
        sequence_length: int,
        generated_timepoints: int,
        baseline_violations: int,
        repaired_violations: int,
        changed_rows: int,
        changed_values: int,
        training_seconds: float,
        execution_seconds: float,
        summary: Mapping[str, Any],
        result_id: str | None = None,
    ) -> dict[str, Any]:
        required_inputs = {
            "baseline_csv_path": baseline_csv_path,
            "repaired_csv_path": repaired_csv_path,
            "report_json_path": report_json_path,
            "config_json_path": config_json_path,
            "scaler_json_path": scaler_json_path,
        }
        required_stored: dict[str, str] = {}
        for label, raw_value in required_inputs.items():
            stored = self._to_stored_path(raw_value)
            resolved = self._resolve_stored_path(stored)
            if not resolved.is_file():
                raise DatabaseArtifactMissingError(f"Required artifact '{label}' was not found on disk.")
            required_stored[label] = stored

        optional_inputs = {
            "acl_csv_path": acl_csv_path,
            "acl_repaired_csv_path": acl_repaired_csv_path,
        }
        optional_stored: dict[str, str | None] = {}
        for label, raw_value in optional_inputs.items():
            if not raw_value:
                optional_stored[label] = None
                continue
            stored = self._to_stored_path(raw_value)
            resolved = self._resolve_stored_path(stored)
            if not resolved.is_file():
                raise DatabaseArtifactMissingError(f"Optional artifact '{label}' was not found on disk.")
            optional_stored[label] = stored

        record_id = result_id or f"res_{uuid4().hex[:12]}"
        now = _utc_now_iso()
        with self._connection() as conn:
            job_row = conn.execute(
                "SELECT status FROM generation_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if job_row is None:
                raise DatabaseNotFoundError(f"Generation job not found: {job_id}")
            if job_row["status"] == "cancelled":
                raise DatabaseConflictError(f"Cannot record generation result for cancelled job {job_id}.")
            conn.execute(
                """
                INSERT INTO generation_results (
                    id, job_id, baseline_csv_path, repaired_csv_path, report_json_path,
                    config_json_path, scaler_json_path, acl_csv_path, acl_repaired_csv_path,
                    generated_sequences, sequence_length, generated_timepoints,
                    baseline_violations, repaired_violations, changed_rows, changed_values,
                    training_seconds, execution_seconds, summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    job_id,
                    required_stored["baseline_csv_path"],
                    required_stored["repaired_csv_path"],
                    required_stored["report_json_path"],
                    required_stored["config_json_path"],
                    required_stored["scaler_json_path"],
                    optional_stored["acl_csv_path"],
                    optional_stored["acl_repaired_csv_path"],
                    int(generated_sequences),
                    int(sequence_length),
                    int(generated_timepoints),
                    int(baseline_violations),
                    int(repaired_violations),
                    int(changed_rows),
                    int(changed_values),
                    float(training_seconds),
                    float(execution_seconds),
                    _json_dumps(dict(summary)),
                    now,
                ),
            )
        return self.get_generation_result_by_job(job_id)

    def _safe_display_optional_path(self, raw_value: str | None) -> str | None:
        if not raw_value:
            return None
        try:
            return self._to_display_path(raw_value)
        except ValueError:
            return str(raw_value)

    def _hydrate_result(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "job_id": row["job_id"],
            "baseline_csv_path": self._safe_display_optional_path(row["baseline_csv_path"]),
            "repaired_csv_path": self._safe_display_optional_path(row["repaired_csv_path"]),
            "report_json_path": self._safe_display_optional_path(row["report_json_path"]),
            "config_json_path": self._safe_display_optional_path(row["config_json_path"]),
            "scaler_json_path": self._safe_display_optional_path(row["scaler_json_path"]),
            "acl_csv_path": self._safe_display_optional_path(row["acl_csv_path"]),
            "acl_repaired_csv_path": self._safe_display_optional_path(row["acl_repaired_csv_path"]),
            "generated_sequences": int(row["generated_sequences"]),
            "sequence_length": int(row["sequence_length"]),
            "generated_timepoints": int(row["generated_timepoints"]),
            "baseline_violations": int(row["baseline_violations"]),
            "repaired_violations": int(row["repaired_violations"]),
            "changed_rows": int(row["changed_rows"]),
            "changed_values": int(row["changed_values"]),
            "training_seconds": float(row["training_seconds"]),
            "execution_seconds": float(row["execution_seconds"]),
            "summary": _json_loads(row["summary_json"], {}),
            "created_at": row["created_at"],
        }

    def get_generation_result_by_job(self, job_id: str) -> dict[str, Any]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM generation_results WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise DatabaseNotFoundError(f"Generation result not found for job: {job_id}")
            return self._hydrate_result(row)

    OUTPUT_DIR_EXTRA_ARTIFACTS: dict[str, str] = {
        "logical_loss_selection": "logical_loss_selection.json",
        "logical_loss_history": "logical_loss_history.json",
        "evaluation": "evaluation_report.json",
    }

    def resolve_result_artifact(self, job_id: str, artifact_key: str) -> Path:
        column = self.ARTIFACT_COLUMN_MAP.get(artifact_key)
        extra_filename = self.OUTPUT_DIR_EXTRA_ARTIFACTS.get(artifact_key)
        if column is None and extra_filename is None:
            raise ValueError(f"Unsupported artifact key: {artifact_key!r}")
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM generation_results WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise DatabaseNotFoundError(f"Generation result not found for job: {job_id}")
        if column is not None:
            raw_path = row[column]
            if not raw_path:
                raise DatabaseArtifactMissingError(f"Artifact {artifact_key!r} is not present for job {job_id}.")
            path = self._resolve_stored_path(str(raw_path))
        else:
            report_path = self._resolve_stored_path(str(row["report_json_path"]))
            output_dir = report_path.parent
            path = (output_dir / str(extra_filename)).resolve()
            try:
                path.relative_to(output_dir.resolve())
            except ValueError as exc:
                raise ValueError("Resolved extra artifact escapes job output directory.") from exc
        if not path.is_file():
            raise DatabaseArtifactMissingError(f"Artifact {artifact_key!r} is missing on disk for job {job_id}.")
        return path

    def available_result_artifacts(self, job_id: str) -> list[str]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM generation_results WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                return []
        available: list[str] = []
        for key, column in self.ARTIFACT_COLUMN_MAP.items():
            raw_path = row[column]
            if not raw_path:
                continue
            try:
                resolved = self._resolve_stored_path(str(raw_path))
            except ValueError:
                continue
            if resolved.is_file():
                available.append(key)
        try:
            report_path = self._resolve_stored_path(str(row["report_json_path"]))
            output_dir = report_path.parent.resolve()
            for key, filename in self.OUTPUT_DIR_EXTRA_ARTIFACTS.items():
                candidate = (output_dir / filename).resolve()
                if candidate.is_file():
                    available.append(key)
        except ValueError:
            pass
        return available

    def read_result_report(self, job_id: str) -> dict[str, Any] | None:
        try:
            report_path = self.resolve_result_artifact(job_id, "report")
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) else None
        except (DatabaseNotFoundError, DatabaseArtifactMissingError, ValueError, OSError, json.JSONDecodeError):
            return None

    # ------------------------------------------------------------------
    # Experiment History
    # ------------------------------------------------------------------

    def record_experiment_history(
        self,
        *,
        name: str,
        category: str,
        model_name: str,
        status: str,
        is_demonstration: bool,
        summary_metrics: Mapping[str, Any],
        artifact_dir: str | Path,
        job_id: str | None = None,
        dataset_id: str | None = None,
        notes: str = "",
        experiment_id: str | None = None,
    ) -> dict[str, Any]:
        record_id = experiment_id or f"exp_{uuid4().hex[:12]}"
        now = _utc_now_iso()
        resolved_dir = self._to_stored_path(artifact_dir)
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO experiment_history (
                    id, job_id, dataset_id, name, category, model_name, status,
                    is_demonstration, summary_metrics_json, artifact_dir, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    job_id,
                    dataset_id,
                    name,
                    category,
                    model_name,
                    status,
                    1 if is_demonstration else 0,
                    _json_dumps(dict(summary_metrics)),
                    resolved_dir,
                    notes,
                    now,
                ),
            )
        return self.get_experiment_history(record_id)

    def _hydrate_experiment(self, row: sqlite3.Row) -> dict[str, Any]:
        raw_dir = str(row["artifact_dir"])
        try:
            resolved_dir = self._resolve_stored_path(raw_dir)
            dir_exists = resolved_dir.is_dir()
            display_dir = self._to_display_path(raw_dir)
        except ValueError:
            dir_exists = False
            display_dir = raw_dir
        return {
            "id": row["id"],
            "job_id": row["job_id"],
            "dataset_id": row["dataset_id"],
            "name": row["name"],
            "category": row["category"],
            "model_name": row["model_name"],
            "status": row["status"],
            "is_demonstration": bool(row["is_demonstration"]),
            "summary_metrics": _json_loads(row["summary_metrics_json"], {}),
            "artifact_dir": display_dir,
            "artifact_dir_exists": dir_exists,
            "notes": row["notes"],
            "created_at": row["created_at"],
        }

    def get_experiment_history(self, experiment_id: str) -> dict[str, Any]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM experiment_history WHERE id = ?",
                (experiment_id,),
            ).fetchone()
            if row is None:
                raise DatabaseNotFoundError(f"Experiment history record not found: {experiment_id}")
            return self._hydrate_experiment(row)

    def list_experiment_history(
        self,
        *,
        category: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM experiment_history"
        params: list[Any] = []
        if category is not None:
            query += " WHERE category = ?"
            params.append(category)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(int(limit))
        with self._connection() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
            return [self._hydrate_experiment(row) for row in rows]
