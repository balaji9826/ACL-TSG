# ACL-TSG – Priority 3 Implementation Report (Live Model Generation & CSV Integration)

**Scope:** Priority 3 (CSV OHLCV/Timestamp Validation & Preprocessing, Bounded Live ACL-TSG Generation Jobs, Result Persistence, Artifact Downloads, and End-to-End Frontend Integration).
**Status:** Complete and verified. No further training, model optimization, or additional phases were started.

---

## 1. Pipeline Inspection Findings

Inspection of [timegan/acl_tsg/pipeline.py](../../timegan/acl_tsg/pipeline.py) and [timegan/data_loading.py](../../timegan/data_loading.py) established four critical integration requirements before editing any backend/frontend code:

1. **Numeric CSV staging requirement:** `acl_tsg.pipeline.run_acl_tsg` calls `data_loading.load_dataset(config.csv_path)`, which converts *every* column in `csv_path` with `pd.to_numeric(..., errors="raise")`. Passing an uploaded CSV that retains string `Date`/`Timestamp` or non-OHLCV columns directly would fail inside `load_dataset`. To preserve original uploaded CSVs (including date columns) and avoid altering `data_loading.py` or `timegan/data/stock_data.csv`, custom uploads are validated in [backend/app/csv_processor.py](../../backend/app/csv_processor.py) and staged at `storage/experiments/<job_id>/input/prepared_ohlcv.csv` (`Open,High,Low,Close,Volume`), while `stock_data.csv` sample runs read `timegan/data/stock_data.csv` directly.
2. **Non-existing output directory requirement:** `run_acl_tsg` raises `FileExistsError` if `config.output_dir` already exists and creates it after training (`mkdir(exist_ok=False)`). Each job therefore sets `output_dir` to `storage/experiments/<job_id>/output` (uncreated before `run_acl_tsg`).
3. **Rule handling & split invariants:** `ACLTSGConfig` accepts only `RuleKind.SOFT` in `config.rules` while evaluating built-in hard OHLCV rules via `evaluate_ohlcv`/`repair_ohlcv`. Prior to queuing any job, [backend/app/job_runner.py](../../backend/app/job_runner.py) runs `detect_conflicts` over **all** enabled rules (`hard` + `soft`), blocks training if `can_train` is `False`, validates train/val/test split sizes against `sequence_length` and prevents singleton final batches (`len(train_windows) % batch_size == 1`), and passes enabled soft rules to `ACLTSGConfig`.
4. **Scientific defaults preserved:** `TimeGAN` uses `recovery_input_skip=False` and `recovery_output_activation="linear"` in `pipeline.py`. Demonstration runs lock `recovery_input_skip=False` and reject `recovery_input_skip=true` with HTTP `400`.

---

## 2. Files Created and Modified

### Created
- [backend/app/csv_processor.py](../../backend/app/csv_processor.py) — Strict OHLCV header and numeric type validation, optional `Date`/`Timestamp` parsing, unambiguous chronological ordering logic, missing/duplicate/OHLCV domain violation diagnostics, split/batch pre-flight checks, and per-job canonical CSV staging.
- [backend/app/job_runner.py](../../backend/app/job_runner.py) — `JobExecutionManager` using a single-worker `ThreadPoolExecutor(max_workers=1)`, thread lock, real stdout stage capture (`_StageCaptureStream`), SQLite job/result/experiment recording, and baseline preservation (`recovery_input_skip=False`).
- [backend/tests/test_csv_validation.py](../../backend/tests/test_csv_validation.py) — 7 unit tests covering valid/invalid OHLCV CSVs, missing columns, non-numeric/boolean values, reversed `Date` sorting, `Timestamp` preservation, duplicate timestamps, and blockers.
- [backend/tests/test_generation_jobs.py](../../backend/tests/test_generation_jobs.py) — 3 integration tests covering DB `v1 -> v2` migration, full upload -> generate -> poll -> inspect -> CSV download E2E flow, dataset/rule blocking, `409 Conflict` concurrency enforcement, and failure handling without fabricated results.
- [PRIORITY_3_IMPLEMENTATION_REPORT.md](./PRIORITY_3_IMPLEMENTATION_REPORT.md) — This report.

### Modified
- [backend/app/db.py](../../backend/app/db.py) — Migrated `SCHEMA_VERSION` from `1` to `2` adding `validation_json TEXT NOT NULL DEFAULT '{}'` to `dataset_metadata` (idempotent `ALTER TABLE` migration verified against existing `storage/acl_tsg.db`), added `DatabaseConflictError`, and added atomic `max_active_jobs` check in `create_generation_job`.
- [backend/app/schemas.py](../../backend/app/schemas.py) — Added `validation` field to `DatasetRecord`, `GenerationJobRequest` (defaults: `epochs=1`, `sequence_length=8`, `hidden_dim=8`, `batch_size=128`, `seed=42`, `recovery_input_skip=False`, `device="cpu"`), and `report` / `available_artifacts` fields on `GenerationJobDetailResponse`.
- [backend/app/main.py](../../backend/app/main.py) — Integrated `csv_processor.analyze_ohlcv_dataframe` and `JobExecutionManager` into `create_app`, mapped `DatabaseConflictError` to HTTP `409`, set `generation_implemented=True` in `/api/status`, and exposed `POST /api/jobs` (`202`) and `GET /api/jobs/{job_id}/artifacts/{artifact_key}`.
- [frontend/index.html](../../frontend/index.html), [frontend/script.js](../../frontend/script.js), [frontend/style.css](../../frontend/style.css) — Added Dataset Validation & Timestamp diagnostics panel, interactive Generator form with CPU demonstration defaults, real status/stage/log polling, selected job results + explicit `"Not available"` markers for uncomputed fidelity metrics + download links, and strict visual separation between live SQLite demonstration runs and read-only Phase 2–4.7 reports.
- [backend/tests/test_api.py](../../backend/tests/test_api.py) — Updated assertions for `SCHEMA_VERSION` (`2`) and `generation_implemented=True`.

---

## 3. API Endpoints & CSV Validation Behavior

### New / Updated Endpoints
| Method & Route | Request / Response Model | Status Codes | Behavior |
|---|---|---|---|
| `GET /api/status` | `ServiceStatusResponse` | `200` | Reports `generation_implemented: true` |
| `POST /api/datasets/upload` | `DatasetUploadResponse` | `200`, `400`, `413` | Runs strict OHLCV numeric + optional timestamp validation and stores `validation` diagnostics in SQLite |
| `POST /api/jobs` | `GenerationJobRequest` -> `GenerationJobRecord` | `202`, `400`, `404`, `409` | Validates dataset readiness & SQLite conflict scan, enforces `max_active_jobs=1` (`409` when busy), queues background job |
| `GET /api/jobs` | `GenerationJobListResponse` | `200` | Lists generation jobs newest-first |
| `GET /api/jobs/{job_id}` | `GenerationJobDetailResponse` | `200`, `404` | Returns status, logs, SQLite `result`, `comparison_report.json` payload, and existing `available_artifacts` |
| `GET /api/jobs/{job_id}/artifacts/{artifact_key}` | File download | `200`, `400`, `404` | Streams existing generated artifacts (`baseline`, `repaired`, `report`, `config`, `scaler`, `acl`, `acl_repaired`) |

### CSV Validation & Row Ordering Rules (`backend/app/csv_processor.py`)
- **Required numeric OHLCV columns:** Case-insensitive unique presence of `Open`, `High`, `Low`, `Close`, and `Volume`. Missing columns, duplicate OHLCV headers, non-numeric string entries, and boolean columns raise `ValueError` (HTTP `400`).
- **Optional Date / Timestamp columns:** Case-insensitive detection of `timestamp`, `datetime`, `date`, or `time`. Unparseable values reject upload cleanly (`400`). Valid date/timestamp values are preserved in dataset metadata and preview rows.
- **Chronological ordering policy:** Original row order is preserved when no timestamp column exists (`original_preserved_no_timestamp`), when timestamps have missing cells (`original_preserved_missing_timestamps`), when duplicate timestamps create tie ambiguity (`original_preserved_duplicate_timestamps`), or when timestamps are already monotonically non-decreasing (`original_chronological`). Ascending sort (`sorted_by_timestamp_ascending`) is applied *only* when timestamps are 100% parseable, complete, unique, and out of chronological order—without mutating the uploaded CSV file on disk.
- **Diagnostics & generation blockers:** Detects and persists missing cells, infinite values, non-positive OHLC prices, negative volumes, and OHLC ordering violations (`low > high`, `high < max(open, close)`, `low > min(open, close)`), blocking generation before queuing when finite positivity or split/batch size constraints fail.

---

## 4. Database Changes (`storage/acl_tsg.db`)

- **Schema version:** Upgraded cleanly from `1` to `2` (verified on the workspace `storage/acl_tsg.db`: `STORAGE_DB_VERSION: 2`).
- **Migration:** Added `validation_json TEXT NOT NULL DEFAULT '{}'` to `dataset_metadata` using an idempotent `PRAGMA table_info` check.
- **Concurrency & startup recovery:** `create_generation_job(..., max_active_jobs=1)` atomically rejects overlapping `queued`/`running` jobs inside SQLite transactions (`DatabaseConflictError` -> HTTP `409`), and FastAPI `lifespan` marks any interrupted `queued`/`running` jobs as `failed` on server restart (`mark_stale_active_jobs_failed`).

---

## 5. Generation Configuration & Constraints Preserved

- **Demonstration defaults:** `epochs=1`, `sequence_length=8`, `hidden_dim=8`, `num_layers=2`, `batch_size=128`, `seed=42`, `recovery_input_skip=False`, `device="cpu"`.
- **Progress reporting:** Does not fabricate intermediate percentages (`0.0%` while queued/running with real stdout-derived stage text such as `"Training Embedder"`, `"Training Supervisor"`, `"Joint Training"`, jumping to `100.0%` only upon completion).
- **Metric honesty:** Uncomputed Phase 2 metrics (`Return Wasserstein-1`, `TSTR Predictive RMSE`, `Effective Covariance Rank`) are explicitly displayed as **`Not available`** in the live demonstration panels rather than estimated or copied from historical Phase 2–4.7 runs.
- **Historical research isolation:** All `timegan/results/` reports and `timegan/data/stock_data.csv` remain completely untouched; `demonstration_run` rows in `experiment_history` are separated from `/api/research/phases`.

---

## 6. Verification & End-to-End Demonstration Results

All checks ran **after** the final source edits:

1. **Backend Test Suite** (`.venv\Scripts\python.exe -m pytest backend/tests -v`):
   - **Result:** **`20 passed, 2 warnings in 8.45s`** across `test_api.py` (5), `test_csv_validation.py` (7), `test_db.py` (5), and `test_generation_jobs.py` (3).
2. **Existing TimeGAN & ACL-TSG Suite** (`..\.venv\Scripts\python.exe -m pytest -q` inside `timegan/`):
   - **Result:** **`86 passed, 1 warning, 3 subtests passed in 14.97s`**.
3. **Live 13-Step End-to-End `uvicorn` Verification** (isolated temp DB/storage on localhost):
   - Opened `/` and `/vendor/chart.umd.min.js` -> HTTP `200`.
   - Uploaded 80-row dated CSV `e2e_dated_ohlcv.csv` -> HTTP `200`, `row_count=80`, `generation_ready=True`, `row_order_policy=original_chronological`.
   - Submitted CPU job (`epochs=1`, `sequence_length=8`, `hidden_dim=8`, `recovery_input_skip=False`, `device=cpu`) -> HTTP `202`, unique `job_id=job_b71181cc1318`.
   - Observed real status transitions: `['queued', 'running', 'completed']`.
   - Pipeline output (`run_acl_tsg`): `generated_sequences=5`, `sequence_length=8`, `generated_timepoints=40`, `baseline_violations=0`, `repaired_violations=0`, `changed_rows=0`, `changed_values=0`, `available_artifacts=['baseline', 'repaired', 'report', 'config', 'scaler']`.
   - Downloaded `/api/jobs/job_b71181cc1318/artifacts/repaired` -> HTTP `200` (`4034` bytes, `41` CSV lines including `sequence_id,time_step,open,high,low,close,volume`).
4. **Runtime & Resource Usage (Observed in Live E2E Run):**
   - Pipeline `training_time_seconds`: `0.3613s`
   - Pipeline `execution_time_seconds`: `3.1321s`
   - End-to-end client poll wall time (submit -> completed): `3.422s` on CPU (`torch_num_threads=1`, `max_active_jobs=1`).
   - Exact process RSS peak was not reliably measured via the quick `ctypes` probe and is therefore omitted rather than reporting an unverified value.
5. **Frontend JavaScript & DOM Verification:**
   - `node --check frontend/script.js` -> `0`.
   - Node.js (`v24.15.0`) DOM smoke execution of `frontend/script.js` against the live E2E server payloads confirmed `ds-validation-badge="Generation Ready"`, `job_detail_has_download=true`, `job_detail_has_not_available=true`, `demo-analytics-badge="job_b71181cc1318 · Completed"`, `analytics_has_not_available=true`, `demo-exp-badge="1 runs"`, and `research-exp-badge="8 reports"`.
   - **Browser verification limitation:** `msedge.exe --headless=new --dump-dom` in this environment exited `0` with empty output without connecting to localhost; interactive visual layout and clicking download links inside an interactive Chromium browser window were not run in this automated environment.

---

## 7. Known Bugs & Limitations

- **`acl_tsg.pipeline.ACLTSGConfig` custom rule scope:** As designed in `timegan/acl_tsg/pipeline.py`, only custom `soft` rules affect `OHLCVLogicalLoss`, while custom `hard` rules are enforced during conflict detection (`can_train` gating) and built-in OHLCV hard constraints are repaired deterministically by `repair_ohlcv`.
- **Single concurrent job cap:** `max_active_jobs=1` intentionally blocks overlapping CPU training jobs (`409 Conflict`) to protect CPU and memory on single-machine demonstrations.
- **No mid-run cancellation or interactive browser screenshot verification:** Active PyTorch jobs cannot be aborted mid-epoch without stopping the server (in which case startup recovery marks them `failed`).
