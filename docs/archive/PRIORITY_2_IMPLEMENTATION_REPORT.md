# ACL-TSG – Priority 2 Implementation Report (FastAPI & Frontend Integration)

**Scope:** Priority 2 (FastAPI Backend Integration, Frontend Integration, Offline Asset Bundling, and Verification).
**Status:** Complete and verified. Stopped prior to Priority 3 (live background TimeGAN/ACL-TSG generation & CSV preprocessing changes) pending user approval.

---

## 1. Files Created and Modified

### Created
- [backend/app/schemas.py](../../backend/app/schemas.py) — Pydantic v2 request/response models for health/status, dataset uploads & metadata, rules CRUD, conflict scanning/verification, read-only generation jobs/results, experiment history, and read-only historical research phases.
- [backend/tests/test_api.py](../../backend/tests/test_api.py) — 5 API integration tests using `TestClient` against isolated temporary SQLite databases and upload directories via `create_app(db_path=..., upload_dir=...)`.
- [frontend/vendor/chart.umd.min.js](../../frontend/vendor/chart.umd.min.js) — Local bundled copy of Chart.js 4.4.2 UMD (205,488 bytes) for offline execution.
- [PRIORITY_2_IMPLEMENTATION_REPORT.md](./PRIORITY_2_IMPLEMENTATION_REPORT.md) — This report.

### Modified
- [.gitignore](../../.gitignore) — Added `storage/*.db`, `storage/*.db-wal`, `storage/*.db-shm` (verified via `git check-ignore`).
- [backend/app/main.py](../../backend/app/main.py) — Integrated `ACLTSGDatabase`, lifespan DB initialization + stale active job recovery (`mark_stale_active_jobs_failed`), consistent HTTP error handlers, static frontend serving (`/`), and Priority 2 API endpoints.
- [frontend/index.html](../../frontend/index.html) — Removed external Google Fonts CDN `<link>` tags and Chart.js CDN `<script>` tag; loaded `vendor/chart.umd.min.js`; replaced fabricated KPI/analytics/experiment placeholders with database-backed DOM targets and Priority 2 read-only generator notice.
- [frontend/script.js](../../frontend/script.js) — Fixed missing `populateColumnAnalysis` reference, added `escapeHtml`, configured automatic `API_BASE` (`""` same-origin when served by FastAPI, `"http://127.0.0.1:8000"` on port `5500` or `file:`), and connected Dashboard, Dataset Upload/Sample/Selector, Rules CRUD, Conflict Scan/History, Generator Job History (read-only), Analytics, and Experiments (SQLite demo runs + read-only Phase 2–4.7 reports).
- [frontend/style.css](../../frontend/style.css) — Added missing sidebar/drop-zone/status/banner/modal CSS classes (`.sidebar.collapsed`, `.main-wrapper.expanded`, `.sidebar.mobile-open`, `.drop-zone.dragging`, `.empty-state`, `.error-banner`, `.form-row-2`, `.rule-meta-row`, `.research-json`, `.status*`).

---

## 2. Backend API Endpoints & Schemas (`backend/app/main.py`)

| Method & Route | Schema / Response Model | Status Codes | Behavior |
|---|---|---|---|
| `GET /`, `/style.css`, `/script.js`, `/vendor/chart.umd.min.js` | Static assets | `200` | Serves frontend directly from FastAPI (`FileResponse` + `/vendor` `StaticFiles`) |
| `GET /api/status` | `ServiceStatusResponse` | `200` | Service readiness status (`generation_implemented: false` in Priority 2) |
| `GET /api/health` | `HealthResponse` | `200`, `500` | Verifies SQLite connection, returns `schema_version=1` and table counts (`datasets`, `rules`, `conflict_scans`, `generation_jobs`, `experiment_history`) |
| `POST /api/datasets/upload` | `DatasetUploadResponse` | `200`, `400`, `413` | Validates `.csv`/`.tsv`, rejects empty/invalid files, computes column stats & OHLCV compatibility with `NaN`/`±inf`-safe preview, writes file to disk & persists metadata in SQLite |
| `POST /api/datasets/load-sample` | `DatasetRecord` | `200`, `404` | Registers `timegan/data/stock_data.csv` read-only (`source_type="sample"`, idempotent by path); does not modify source file or run training |
| `GET /api/datasets` | `DatasetListResponse` | `200` | Lists persisted datasets and metadata |
| `GET /api/datasets/{dataset_id}` | `DatasetRecord` | `200`, `404` | Returns full dataset metadata and disk file existence flag |
| `GET /api/rules` | `RuleListResponse` | `200` | Lists saved rules (`?enabled_only=true\|false`) |
| `POST /api/rules` | `RuleRecord` (body `RuleInput`) | `200`, `400`, `422` | Validates via `acl_tsg.rules.Rule` and upserts rule into SQLite (`operator` unsupported strings preserved so conflict checker flags `unknown`) |
| `DELETE /api/rules/{rule_id}` | `RuleDeleteResponse` | `200`, `404` | Deletes rule from SQLite |
| `POST /api/conflicts/scan` | `ConflictScanRecord` (body `ConflictScanRequest`) | `200`, `400` | Runs `acl_tsg.conflicts.detect_conflicts` over enabled SQLite rules and persists scan in `conflict_scans` |
| `GET /api/conflicts/scans` | `ConflictScanListResponse` | `200` | Lists saved conflict scans |
| `GET /api/conflicts/scans/{scan_id}` | `ConflictScanRecord` | `200`, `404` | Retrieves a specific conflict scan |
| `POST /api/conflicts/verify` | `VerifyRuleChangeResponse` (body `VerifyRuleChangeRequest`) | `200`, `400` | Tests a candidate rule edit via `verify_rule_change` before optionally applying it to SQLite |
| `GET /api/jobs` | `GenerationJobListResponse` | `200` | Lists persisted generation jobs (read-only retrieval; Priority 3 adds job submission) |
| `GET /api/jobs/{job_id}` | `GenerationJobDetailResponse` | `200`, `404` | Returns job details and any linked `generation_results` record |
| `GET /api/experiments` | `ExperimentHistoryListResponse` | `200` | Lists SQLite `experiment_history` entries (optional `?category=...`) |
| `GET /api/experiments/{experiment_id}` | `ExperimentHistoryRecord` | `200`, `404` | Retrieves a single persisted experiment record |
| `GET /api/research/phases` | `HistoricalResearchResponse` | `200` | Read-only loader for existing Phase 2, 3.5, 4.1, 4.2, 4.3, 4.5, 4.6, 4.7 summary artifacts under `timegan/results/` |

### Database Startup & Error Handling
- `create_app(db_path=..., upload_dir=...)` initializes `ACLTSGDatabase` during FastAPI `lifespan` startup and marks any interrupted `queued`/`running` jobs as `failed` (`mark_stale_active_jobs_failed`).
- Exception handlers map `DatabaseNotFoundError` and `DatabaseArtifactMissingError` to HTTP `404`, `DatabaseError` to HTTP `500`, and `ValueError` to HTTP `400`.

---

## 3. Frontend Integration & Offline Readiness

- **Connected Panels:** Dashboard KPIs, Dataset Upload & Inspector (including sample dataset loading and dataset switcher), Rule Configuration (list/toggle/add/delete persisted in SQLite), Conflict Detection (`Run Conflict Scan` + saved scan history), Generator Job History table (read-only in Priority 2), Analytics (renders charts/cards only from real persisted completed generation results or displays empty state), Experiments (separates SQLite demonstration runs from read-only Phase 2–4.7 research artifacts), and Settings/Health status indicators.
- **Loading, Empty, and Error States:** Explicit empty states replace fabricated metrics; `#api-error-banner` surfaces backend connectivity errors; button loading feedback and error toasts guard write actions.
- **Offline Assets:** Zero external `http://` or `https://` URLs remain in `frontend/index.html`, `frontend/script.js`, or `frontend/style.css` (automated regex check found `EXTERNAL_URLS: []`). Chart.js 4.4.2 is bundled at [frontend/vendor/chart.umd.min.js](../../frontend/vendor/chart.umd.min.js).

---

## 4. Verification Results

All checks ran after the final source edits, without modifying historical `timegan/results/` outputs or running model training:

1. **Backend Unit & API Test Suite** (`.venv\Scripts\python.exe -m pytest backend/tests -v`):
   - **Result:** `10 passed, 2 warnings in 2.48s` (`5` SQLite tests in [backend/tests/test_db.py](../../backend/tests/test_db.py) + `5` FastAPI integration tests in [backend/tests/test_api.py](../../backend/tests/test_api.py)).
2. **Existing TimeGAN & ACL-TSG Suite** (`..\.venv\Scripts\python.exe -m pytest -q` inside `timegan/`):
   - **Result:** `86 passed, 1 warning, 3 subtests passed in 15.22s`.
3. **Live `uvicorn` HTTP & Static Asset Probe** (`backend.app.main:app` on ephemeral localhost port `55599`):
   - `GET /` -> `200` (`36336` bytes)
   - `GET /style.css` -> `200` (`22832` bytes)
   - `GET /script.js` -> `200` (`47141` bytes)
   - `GET /vendor/chart.umd.min.js` -> `200` (`205488` bytes)
   - `GET /api/health`, `/api/status`, `/api/datasets`, `/api/rules`, `/api/conflicts/scans`, `/api/jobs`, `/api/experiments`, `/api/research/phases` -> all `200 OK`.
4. **JavaScript Syntax & Node DOM Smoke Execution:**
   - `node --check frontend/script.js` -> `0` (syntax clean).
   - Static cross-check of `frontend/index.html` vs `frontend/script.js` -> `EXTERNAL_URLS: []`, `MISSING_JS_DOM_IDS: []`.
   - Node VM smoke run executing `frontend/script.js` against live `TestClient` API payloads: hydrated KPIs (`datasets=1`, `rules=1`, `scans=1`, `phases=8`), navigated all 8 page sections (`dashboard`, `dataset`, `rules`, `conflicts`, `generator`, `analytics`, `experiments`, `settings`), rendered rules & Phase 2–4.7 rows cleanly, and confirmed `#api-error-banner` stays hidden on HTTP 200 and reveals `Backend connection error: offline test` when `fetch` fails. *(Note: `msedge.exe --headless=new --dump-dom` returned exit code `0` with empty stdout in this environment without connecting to the probe server, so visual pixel layout was not inspected in a live Chromium window.)*
5. **`.gitignore` Check:**
   - `git check-ignore -v storage/acl_tsg.db storage/acl_tsg.db-wal` -> ignored by `.gitignore` lines 15–16 (`exit 0`).

---

## 5. Remaining Work (Priority 3 – Pending Approval)

- Update CSV preprocessing/validation so `Open, High, Low, Close, Volume` are required numeric features while optional `Date`/`Timestamp` columns are preserved safely (with unit tests).
- Implement background ACL-TSG/TimeGAN generation execution (`POST /api/jobs` -> `acl_tsg.pipeline.run_acl_tsg`) with CPU-friendly demonstration defaults and `recovery_input_skip=False`.
- Enforce bounded concurrent job execution, SQLite job progress/log/result persistence, output artifact storage under `storage/experiments/<job_id>/`, and live Generator/Analytics updates.

---

## 6. Baseline Preservation Statement

- Core `timegan/timegan.py` defaults remain unchanged (`recovery_input_skip=False`).
- Historical `timegan/results/` Phase 2–4.7 research artifacts were accessed read-only and never modified.
- Held-out test data was never accessed.
