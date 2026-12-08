# ACL-TSG — Stage A Completion Report (P0 Correctness & Integrity)

## Scope & Guardrails Preserved

Stage A resolves P0 correctness, data integrity, and security findings without altering the TimeGAN model architecture, training objectives, or historical research artifacts:

- Original TimeGAN baseline and default `recovery_input_skip=False` remain preserved.
- `timegan/acl_tsg/` model, training, projection, and logical loss code were not altered (`pytest` inside `timegan/` remains 86 passed, 3 subtests passed).
- Existing SQLite records in `storage/acl_tsg.db` were preserved and verified read-only.
- Dashboard layout and Dashboard charts (including **Stored Records Summary**) were left unchanged.

---

## Implemented Changes

### 1. Custom Hard-Rule Honesty & Lifecycle (`backend/app/schemas.py`, `backend/app/job_runner.py`, `frontend/script.js`)
- Added `strict_rule_enforcement: bool = False` to `GenerationJobRequest` in `backend/app/schemas.py`.
- Added `classify_rules_for_generation()` in `backend/app/job_runner.py` to separate enabled rules into:
  - `soft_rules` (`RuleKind.SOFT` on `OHLCV_FIELDS` with operators `ge`, `le`, `between`), passed to `ACLTSGConfig.rules`.
  - `custom_hard_rules` (`RuleKind.HARD` on `OHLCV_FIELDS`), marked explicitly as `"checked_post_generation_not_enforced"` (`supported_for_training=False`, `supported_for_repair=False`) instead of being silently dropped.
  - `unsupported_rules` (features outside `OHLCV_FIELDS` or unsupported operators), rejected pre-flight with HTTP `400` in `submit_job()`.
- When `strict_rule_enforcement=True` and active custom hard rules are present, `submit_job()` returns HTTP `400` explaining that custom hard rules are not enforced by TimeGAN training loss or OHLCV projection repair.
- When `strict_rule_enforcement=False`, `custom_hard_rules` are logged in job execution logs, evaluated against generated CSV outputs via `evaluate_rules_on_csv()` (`acl_tsg.rules.evaluate_rule` and `violation_summary`), and surfaced in Generator UI (`frontend/script.js`) with explicit warning banners and `(check-only)` status badges.

### 2. Separated Constraint Violation Breakdown (`backend/app/job_runner.py`, `frontend/script.js`)
- Updated `_execute_job()` in `backend/app/job_runner.py` to compute and store `report["constraint_breakdown"]` and `report["warnings"]` (written to each new job's `comparison_report.json` and `generation_results.summary_json`):
  - `builtin_ohlcv`: `before_repair_violations`, `after_repair_violations` (`enforced_by: "ohlcv_projection_repair"`).
  - `user_hard_rules`: `before_repair_violations`, `after_repair_violations`, `failing_before_ids`, `failing_after_ids`, `acl_before_repair_violations`, `acl_after_repair_violations`, plus rule limitation metadata.
  - `user_soft_rules`: `before_repair_violations`, `after_repair_violations`, `used_in_logical_training`.
  - `unsupported_rules`: explicitly reported list.
- Updated `generation_results.baseline_violations` and `repaired_violations` (and corresponding fields in `experiment_history.summary_metrics`) to aggregate `builtin_ohlcv + user_hard_rules` so post-repair hard violations are never reported as `0` when checked custom hard constraints fail.
- Updated `renderSelectedJobDetail()` in `frontend/script.js` to display the 4-category breakdown and constraint enforcement notices inside the Generator view.

### 3. Non-Blocking CSV Upload (`backend/app/main.py`)
- Extracted synchronous `pd.read_csv`, `analyze_ohlcv_dataframe`, SHA-256 hashing, and SQLite persistence in `POST /api/datasets/upload` into `_process_uploaded_dataset_sync()`.
- Executed chunk file writes and `_process_uploaded_dataset_sync()` inside `fastapi.concurrency.run_in_threadpool` so CSV parsing/validation does not block the asyncio event loop.
- Switched `/api/health` counts from full list hydration to `ACLTSGDatabase.get_table_counts()` (`SELECT COUNT(*)`).

### 4. Portable Project-Relative Artifact Paths (`backend/app/db.py`, `backend/app/main.py`)
- Updated `ACLTSGDatabase.__init__(..., base_dir=None)` (defaulting to repository root) and added `_validate_raw_path_text()`, `_to_stored_path()`, `_resolve_stored_path()`, `_to_display_path()`, `available_result_artifacts()`, and `read_result_report()` across datasets, generation jobs, generation results, and experiment history.
- Paths inside `base_dir` are stored and hydrated as portable POSIX paths relative to `base_dir` (e.g., `storage/uploads/...`, `storage/experiments/...`).
- Legacy absolute Windows/POSIX paths already persisted in `storage/acl_tsg.db` continue resolving cleanly, including fallback matching for `/storage/` and `/timegan/`.
- Path traversal segments (`..`), base-directory escapes, and null bytes (`\x00`) raise `ValueError` (HTTP `400`).
- Updated `GET /api/jobs/{job_id}` in `backend/app/main.py` to resolve artifact existence and `comparison_report.json` through `db.available_result_artifacts(job_id)` and `db.read_result_report(job_id)`.

### 5. Sanitized Exception & Error Handling (`backend/app/main.py`, `backend/app/db.py`, `backend/app/job_runner.py`)
- Added server-side logging via `logging.getLogger("acl_tsg.api")` and `logging.getLogger("acl_tsg.job_runner")`.
- Updated HTTP exception handlers (`DatabaseNotFoundError`, `DatabaseArtifactMissingError`, `DatabaseConflictError`, `DatabaseError`, `ValueError`, and catch-all `Exception`), `upload_dataset`, `DatabaseArtifactMissingError` messages in `db.py`, and `_sanitize_job_error()` in `job_runner.py` so OS filesystem paths, `db_path`, SQLite internals, and Python tracebacks are not returned to HTTP clients.

---

## Modified & Added Files

- Modified: [backend/app/db.py](file:///C:/Users/balaj/ACL-TSG/backend/app/db.py)
- Modified: [backend/app/schemas.py](file:///C:/Users/balaj/ACL-TSG/backend/app/schemas.py)
- Modified: [backend/app/job_runner.py](file:///C:/Users/balaj/ACL-TSG/backend/app/job_runner.py)
- Modified: [backend/app/main.py](file:///C:/Users/balaj/ACL-TSG/backend/app/main.py)
- Modified: [frontend/script.js](file:///C:/Users/balaj/ACL-TSG/frontend/script.js)
- Added: [backend/tests/test_stage_a.py](file:///C:/Users/balaj/ACL-TSG/backend/tests/test_stage_a.py)
- Added: [ACL-TSG_STAGE_A_REPORT.md](file:///C:/Users/balaj/ACL-TSG/ACL-TSG_STAGE_A_REPORT.md)

---

## Verification Results

All checks were executed using `C:\Users\balaj\ACL-TSG\.venv-project\Scripts\python.exe` and `node` after edits were applied:

1. **Backend Test Suite** (`pytest -v backend/tests`):
   - **23 passed, 1 warning** (`test_api.py`, `test_csv_validation.py`, `test_db.py`, `test_generation_jobs.py`, and new Stage A tests in `test_stage_a.py`).
   - Covers: custom hard-rule tracking and non-zero failure reporting, `strict_rule_enforcement=True` blocking, built-in vs user-hard vs user-soft breakdown, unsupported rule rejection, concurrent non-blocking CSV upload via ASGI while `/api/health` completes under `<0.15s`, portable POSIX relative paths, legacy Windows absolute path compatibility, path traversal (`..` / `\x00`) rejection, missing artifact `404` handling without leaking host paths, and sanitized `400`/`500` responses.
2. **TimeGAN Core Test Suite** (`pytest -v` in `timegan/`):
   - **86 passed, 3 subtests passed** (`0` failures).
3. **Frontend JavaScript Syntax Check** (`node --check frontend/script.js`):
   - **Exit code 0**.
4. **Live `storage/acl_tsg.db` Read-Only Compatibility Check**:
   - Verified existing table counts (`datasets=1, rules=0, conflict_scans=3, generation_jobs=2, experiment_history=2`) and confirmed all existing datasets, generation job artifacts (`job_eebfd537bb27`, `job_332e491d4cd8`), and experiment directories (`exp_82003c577988`, `exp_670ba7ff9fa0`) resolve cleanly.

---

## Recommended Next Step

Stage A is complete and ready for your review. No Git commit or push was performed. Once approved, we can proceed to review or Stage B.
