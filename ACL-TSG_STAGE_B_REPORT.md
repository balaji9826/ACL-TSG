# ACL-TSG — Stage B Completion Report (Core Application Workflows)

**Stage:** Stage B (Core Application Workflows: B1–B9)  
**Project:** `C:\Users\balaj\ACL-TSG`  
**Preserved Constraints:** Original TimeGAN baseline architecture untouched (`git diff --name-only timegan` empty), `recovery_input_skip=False` enforced, no adaptive multiplier scheduling added, no analytics fabricated, existing SQLite database (`storage/acl_tsg.db`) and historical research reports untouched, no Git commit/push performed.

---

## Implemented Features (B1 – B9)

### B1 — Conflict Verification UI (`frontend/index.html`, `frontend/script.js`, `backend/app/main.py`, `backend/app/schemas.py`)
- Added **Verify Rules** (`#verify-rules-btn` -> `verifyActiveRules()`) alongside **Run Conflict Scan** on the Conflict Detection page, backed by a dedicated **Rule Verification & Supported Scope** panel (`#conflict-verify-summary`, `#conflict-permission-badge`).
- Displays feasibility status (`SAT`, `UNSAT`, or `UNKNOWN`), explicit generation permission (`Generation Permitted` vs `Generation Blocked`), contradiction counts (`hard_conflicts`), soft tradeoffs (`soft_tradeoffs`), and unsupported/unknown counts (`unknown_rule_ids`).
- Clearly distinguishes actual contradictions (`Hard Contradiction`) from unsupported features/operators (`Unsupported (UNKNOWN): Not a contradiction`) and documents the solver scope (conservative interval propagation across scalar OHLCV bounds, not general SMT or multi-column relational solving).
- Enriched `VerifyRuleChangeResponse` (`POST /api/conflicts/verify`) with `hard_conflicts`, `soft_tradeoffs`, `unknown_rule_ids`, and `recommendations`, and recorded refreshed conflict scans whenever `apply=True`.
- Added **Preview Fix** and **Apply Fix** actions on recommendation rows (`adjust_bound`, `change_to_soft`, `disable_rule`) via `verifyRecommendationFix()`: preview shows proposed feasibility without modifying SQLite and preserves the table rows so `Apply Fix` can be invoked directly; applying updates SQLite, records a new conflict scan, and refreshes all UI views automatically. Rule add/edit/toggle/delete actions also trigger a fresh conflict scan automatically.

### B2 — Complete Rule Management (`frontend/script.js`)
- Unified rule creation and editing via `openRuleFormModal()` (`openAddRuleModal()` and `openEditRuleModal(ruleId)`), supporting editable rule name, feature, operator, threshold (`ge`, `le`, `between`), severity/kind (`hard`, `soft`), priority (`0–100`), weight (`>= 0`), **tolerance (`>= 0`)**, and optional description.
- Added confirmation modal (`confirmDeleteRule(ruleId)`) before `DELETE /api/rules/{id}` and automatic conflict scan refresh.
- Added `getRuleSupportInfo()` displaying clear support-scope badges on every rule card:
  - `Conflict Scan + Post-Gen Check Only` (for supported `hard` scalar rules — explicitly annotated as not enforced in training or repair)
  - `Logical Loss (when tuned) + Post-Gen Check` (for `soft` scalar rules)
  - `Unsupported (blocks generation)` (for non-OHLCV features or unsupported operators)

### B3 — Strict Enforcement Control (`frontend/index.html`, `frontend/script.js`, `backend/app/schemas.py`, `backend/app/job_runner.py`)
- Added **Strict Rule Enforcement** checkbox (`#gen-strict-enforcement`, unchecked by default so existing safe post-generation checking behavior is preserved) to the Generator configuration form with explicit explanation of what strict mode blocks.
- Passed `strict_rule_enforcement` in `POST /api/jobs` from `startGenerationJob()`.
- Displayed `strict=true/false` inside the job Configuration card in `renderSelectedJobDetail()`.

### B4 — Safe Dataset Deletion (`backend/app/db.py`, `backend/app/schemas.py`, `backend/app/main.py`, `frontend/index.html`, `frontend/script.js`)
- Added `ACLTSGDatabase.get_dataset_dependencies()` and `ACLTSGDatabase.delete_dataset(..., allowed_upload_dir=...)`:
  - Inspects `generation_jobs` (`ON DELETE RESTRICT`) and `experiment_history` references.
  - Blocks deletion with `DatabaseConflictError` (HTTP `409 Conflict`) when any job or experiment references the dataset, preserving all job/experiment records and unrelated artifacts.
  - Unlinks an uploaded CSV file only if `source_type == "upload"`, `shared_refs == 0`, and the resolved path resides strictly inside `upload_dir` (sample `timegan/data/stock_data.csv` is never deleted on disk).
- Exposed `GET /api/datasets/{dataset_id}/dependencies` and `DELETE /api/datasets/{dataset_id}`.
- Added **Delete Dataset** (`#delete-dataset-btn` -> `confirmDeleteSelectedDataset()`) on Dataset Upload with explicit dependency check modal before deletion.

### B5 — Generation Job Cancellation (`backend/app/db.py`, `backend/app/job_runner.py`, `backend/app/schemas.py`, `backend/app/main.py`, `frontend/script.js`)
- Added `POST /api/jobs/{job_id}/cancel` (`JobCancelResponse`) and `cancellation_requested` state on `GenerationJobRecord` / `GenerationJobDetailResponse`.
- Implemented atomic queue cancellation (`cancel_job_if_queued`) and cooperative running cancellation (`threading.Event` checked at entry under `_submit_lock`, pre-input-preparation, pre-training, `_StageCaptureStream.write()` epoch/phase print checkpoints via `_JobCancelledError`, and post-pipeline pre-commit) plus DB race guard in `record_generation_result()` (`DatabaseConflictError` if job is already `'cancelled'`).
- Terminal states (`completed`, `failed`, `cancelled`) reject cancellation with HTTP `409 Conflict`; cancelled jobs transition to `'cancelled'`, preserve logs and any files already created on disk, and never report `'completed'`.
- Added **Cancel Job** buttons (`#cancel-job-btn` and per-row table buttons) with cooperative checkpoint limitation note in Generator UI.

### B6 — Complete Artifact Downloads (`backend/app/db.py`, `frontend/script.js`)
- Extended `ACLTSGDatabase.resolve_result_artifact()` and `available_result_artifacts()` with `OUTPUT_DIR_EXTRA_ARTIFACTS`:
  - `logical_loss_selection` -> `logical_loss_selection.json`
  - `logical_loss_history` -> `logical_loss_history.json`
- Only files verified present on disk inside the resolved job output directory are returned in `available_artifacts` and rendered as download links in `renderSelectedJobDetail()` (covering `baseline`, `repaired`, `acl`, `acl_repaired`, `report`, `config`, `scaler`, `logical_loss_selection`, `logical_loss_history`).

### B7 — Bounded Generated-Data Preview & Sequence Charts (`backend/app/main.py`, `backend/app/schemas.py`, `frontend/script.js`)
- Added `GET /api/jobs/{job_id}/preview?artifact=repaired&offset=0&limit=25&sequence_id=...` (`_read_bounded_generated_preview_sync()` offloaded via `run_in_threadpool`) streaming generated CSV files in bounded memory (`1 <= limit <= 100`, up to `256` chart points for the selected `sequence_id`).
- Added **Generated Data Preview & OHLCV Sequence Chart** in `renderSelectedJobDetail()` (`loadGeneratedPreview()`, `renderGeneratedPreviewPanel()`) allowing users to switch between available outputs (`Repaired CSV (OHLCV Projected)`, `Baseline CSV (Raw)`, `ACL Repaired CSV (OHLCV Projected)`, `ACL Raw CSV`), select `sequence_id`, paginate (`Prev`/`Next`), and view `#genPreviewOhlcvChart` (`Open`/`High`/`Low`/`Close`).

### B8 — Analytics Corrections (`frontend/script.js`, `frontend/index.html`)
- Updated `renderAnalyticsPage()` so `Latest Live Demonstration Run (SQLite)` cleanly separates:
  - `Built-in OHLCV Violations (Base → Repaired)`
  - `User Hard Rules (Checked Only · Base → Repaired)`
  - `User Soft Rules (Base → Repaired)`
  - `Unsupported Rules`
  - `Combined Checked Hard (Built-in + User Hard)`
- Combined totals are never labeled as built-in OHLCV-only totals.
- Wrapped `#demoFeatureChart`, `#lossCurveChart`, `#distributionChart`, and `#constraintChart` in `.chart-canvas-wrap` containers with `maintainAspectRatio: false`.

### B9 — Responsive Mobile Design (`frontend/style.css`)
- Fixed `390px` horizontal overflow by configuring `.main-wrapper { min-width: 0; width: 100%; }`, collapsing desktop `.breadcrumb-project`/`.profile-meta` on `<= 768px`, sizing `.search-wrap { width: 100%; }`, using fluid grid minimums (`minmax(min(100%, ...), 1fr)`), `.modal-box { width: min(520px, calc(100vw - 24px)); max-height: 90vh; }`, `.btn { white-space: nowrap; }` with bounded `.btn svg`, `.quality-bar-label` flex spacing, and `.chart-canvas-wrap` heights (`280px` desktop, `240px` mobile).

---

## Files Changed & Added

- Modified: [backend/app/db.py](file:///C:/Users/balaj/ACL-TSG/backend/app/db.py)
- Modified: [backend/app/schemas.py](file:///C:/Users/balaj/ACL-TSG/backend/app/schemas.py)
- Modified: [backend/app/job_runner.py](file:///C:/Users/balaj/ACL-TSG/backend/app/job_runner.py)
- Modified: [backend/app/main.py](file:///C:/Users/balaj/ACL-TSG/backend/app/main.py)
- Modified: [frontend/index.html](file:///C:/Users/balaj/ACL-TSG/frontend/index.html)
- Modified: [frontend/style.css](file:///C:/Users/balaj/ACL-TSG/frontend/style.css)
- Modified: [frontend/script.js](file:///C:/Users/balaj/ACL-TSG/frontend/script.js)
- Added: [backend/tests/test_stage_b.py](file:///C:/Users/balaj/ACL-TSG/backend/tests/test_stage_b.py)
- Added: [ACL-TSG_STAGE_B_REPORT.md](file:///C:/Users/balaj/ACL-TSG/ACL-TSG_STAGE_B_REPORT.md)

## API & Database Summary

- **New / Updated Endpoints:**
  - `GET /api/datasets/{dataset_id}/dependencies`
  - `DELETE /api/datasets/{dataset_id}`
  - `POST /api/conflicts/verify` (now includes `hard_conflicts`, `soft_tradeoffs`, `unknown_rule_ids`, `recommendations`, and persists conflict scan on `apply=True`)
  - `POST /api/jobs/{job_id}/cancel`
  - `GET /api/jobs/{job_id}/preview`
  - `GET /api/jobs/{job_id}/artifacts/{artifact_key}` (now also resolves `logical_loss_selection` and `logical_loss_history` when present)
  - `GET /api/jobs` / `GET /api/jobs/{job_id}` (includes `cancellation_requested`)
- **Database Changes:** Kept `SCHEMA_VERSION = 2` (zero destructive migration required; existing `storage/acl_tsg.db` preserved untouched and `test_v1_database_migrates_safely_to_v2` passes). Added dependency inspection, atomic `queued -> cancelled` / cooperative `cancelled` helpers, cancellation race guard in `record_generation_result()`, and safe output-dir resolution for logical-loss JSON artifacts.

---

## Automated Tests & Results

Executed after the final edit using `C:\Users\balaj\ACL-TSG\.venv-project\Scripts\python.exe` and `node`:

1. **`node --check frontend/script.js`:** **Exit code 0**.
2. **`pytest -v backend/tests`:** **27 passed, 1 warning** (`0` failures; includes all Stage A tests, `test_stage_b.py`, `test_db.py`, `test_api.py`, `test_csv_validation.py`, and `test_generation_jobs.py`).
3. **`pytest -v` in `timegan/`:** **86 passed, 3 subtests passed** (`0` failures; `git diff --name-only timegan` empty).
4. **Workspace DB Preservation Check:** `storage/acl_tsg.db` counts remained `{'datasets': 1, 'rules': 0, 'conflict_scans': 3, 'generation_jobs': 2, 'experiment_history': 2}`.

---

## Browser Verification Evidence (`http://127.0.0.1:8765/` Isolated Server)

Verified interactively via headless browser across two passes (full Stage B pass + targeted polish re-verification after fixing `Verify Rules` on `UNSAT` sets):

- **B9 (`390x844` Mobile):** Checked Dashboard, Dataset Upload, Rule Configuration, Conflict Detection, Time-Series Generator, and Analytics; `scrollWidth <= innerWidth` (`docScrolledX = 0`), `0` overflowing cards, all chart canvases `230px–240px` height.
- **B4 (Dataset Upload & Deletion):** Uploaded `valid_ohlcv.csv` (`72` rows -> HTTP `200`), confirmed `Delete Dataset` dependency check & deletion (`2 -> 1` datasets), re-uploaded `valid_ohlcv.csv`.
- **B1 & B2 (Rule Edit/Tolerance/Delete & Conflict Verify):** Created contradicting `p_min`/`p_max` (`close >= 200`, `close <= 100`), confirmed `Run Conflict Scan` single-line rendering, clicked `Verify Rules` while `UNSAT` (HTTP `200`, showed `UNSAT` / `Generation Blocked` / `1 hard contradiction`), clicked `Preview Fix` (`adjust_bound -> 200`, preview banner + `Clear Preview` shown while table rows stayed visible), clicked `Apply Fix` directly (`SAT`, `Generation Permitted`), edited tolerance (`0.5`), and verified `Delete` confirmation modal.
- **B3 & B5 (Strict Enforcement & Job Cancellation):** Checked `Strict Rule Enforcement` with `ui_hard_high` active -> blocked HTTP `400`; unchecked it and cancelled `job_065916fea1f2` (`epochs=6`) cleanly -> transitioned to `CANCELLED`, config showed `strict=false`, zero completed results fabricated.
- **B6 & B7 (All 9 Artifacts & Bounded Preview):** Ran `epochs=1` with `Compare [0.0, 0.1]` (`job_35ebf9d4d837` -> `COMPLETED`), verified all 9 artifact buttons, downloaded `job_35ebf9d4d837_logical_loss_selection.json` (`12,754` bytes), verified bounded preview (`Rows 1–25 of 32`), sequence chart (`#genPreviewOhlcvChart`, `402.8x230`), output switching (`Repaired` / `Baseline` / `ACL Repaired`), sequence selector (`Seq #0` -> `Seq #1`), and pagination (`Page 2 / 2`, `Rows 26–32 of 32`).
- **B8 (Analytics Corrections):** Confirmed separated cards (`Built-in OHLCV: 0 → 0`, `User Hard Rules: 32 → 32`, `User Soft Rules: 0 → 0`, `Unsupported Rules: 0`, `Combined Checked Hard: 32 → 32`) and `280px` bounded chart canvases.

---

## Remaining Limitations & Known Unsupported Functionality

1. **Cooperative Cancellation Granularity:** Running CPU training stops cooperatively between TimeGAN phase/epoch log checkpoints (`log_interval` / phase boundaries) or pre-commit, not mid-matrix/mid-step inside `optimizer.step()`, to avoid killing worker threads mid-SQLite/disk write.
2. **Conflict Solver Scope:** `acl_tsg.conflicts` uses conservative interval propagation over scalar OHLCV bounds (`open`, `high`, `low`, `close`, `volume` with `ge`, `le`, `between`). Multi-column relational expressions and non-OHLCV features report `UNKNOWN` rather than full SMT solving.
3. **Custom Hard Rule Enforcement:** Custom scalar `hard` rules remain checked pre/post-generation and blocked when `strict_rule_enforcement=True`, not enforced during TimeGAN training or `repair_ohlcv` projection.
4. **Live Web ML Metrics & Comparison Scope (Stage C/D):** Statistical fidelity (`fidelity.py` Return W1, KS, ACF, effective covariance rank), PyTorch discriminative/predictive metrics, PCA/t-SNE visualizations, side-by-side multi-run comparison, persistent Settings defaults, and adaptive multiplier scheduling remain outside Stage B scope.

---

Stage B is complete and ready for your review. No Git commit or push was performed.
