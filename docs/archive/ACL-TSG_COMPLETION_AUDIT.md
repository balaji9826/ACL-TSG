# ACL-TSG — Full Application Vision and Completion Audit

**Audit Type:** Strictly Read-Only Comprehensive Systems, ML, QA, and Security Audit  
**Repository:** https://github.com/balaji9826/ACL-TSG (`master` @ `5758b93afdc0ca9b28233231b82f0f6bd7a71c18`)  
**Workspace:** `C:\Users\balaj\ACL-TSG`  
**Audit Date:** 2026-12-08

---

## 1. Executive Assessment

ACL-TSG has progressed well beyond its initial upload-only prototype: it now has a functioning FastAPI backend (`backend/app/main.py`), an initialized SQLite v2 database (`storage/acl_tsg.db` via `backend/app/db.py`), strict OHLCV/timestamp CSV validation (`backend/app/csv_processor.py`), a bounded single-worker CPU generation runner (`backend/app/job_runner.py`), an offline Chart.js v4.4.2 dashboard (`frontend/`), a modular TimeGAN + OHLCV constraint research codebase (`timegan/acl_tsg/`), and 106 passing automated Python tests (`20` backend + `86` TimeGAN).

However, **ACL-TSG is NOT yet a complete, end-to-end research-grade synthesis application fulfilling all 14 items of the project vision**:

1. **Research & ML Core vs. Web App Mismatch:** The richest ML evaluation capabilities — full Phase 2 statistical/temporal fidelity & Ridge TRTR/TSTR (`timegan/acl_tsg/fidelity.py`), PyTorch discriminative/predictive scoring (`timegan/metrics/discriminative_metrics.py`, `predictive_metrics.py`), PCA/t-SNE low-dimensional projections (`timegan/metrics/visualization_metrics.py`), and side-by-side baseline-vs-ACL comparison — **only exist in standalone Python scripts** (`timegan/scripts/` and `timegan/main_timegan.py`). Live web generation jobs bypass them, causing the UI to display `"Not available"` for W1, TSTR RMSE, and effective rank, with **zero PCA/t-SNE plots** or synthetic sequence charts in the web UI.
2. **Unfulfilled Adaptive Mechanism & Negative Empirical Evidence:** True adaptive conflict-aware Lagrange multiplier scheduling (dual updates / dynamic $\lambda$) is **missing** (`OHLCVLogicalLoss` uses fixed weights). Across Phases 3.5–4.7, short-budget CPU TimeGAN exhibited persistent temporal/diversity collapse, and the Phase 4.7 `recovery_input_skip=True` intervention worsened average fidelity metrics (correctly left `False` by default).
3. **Partial UI Workflows & Silent Semantic Gaps:** Conflict resolution verification (`POST /api/conflicts/verify`) exists in FastAPI with no frontend UI action; custom `hard` scalar rules created in the UI do not flow into `ACLTSGConfig` loss or post-generation `repair_ohlcv`; `logical_loss_selection.json` / `logical_loss_history.json` lack download endpoints; job cancellation is unimplemented; Settings panels (`API & Environment`, `Model Defaults`) are static read-only views; and interactive browser E2E testing has not been automated.

---

## 2. Existing Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Frontend (frontend/index.html, script.js, style.css, vendor/chart.umd) │
│ Served at GET / by FastAPI (also supports separate :5500 CORS origin)   │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ HTTP JSON + Multipart + File Download
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ FastAPI Layer (backend/app/main.py, schemas.py)                         │
│ ├── Dataset API   ──► csv_processor.py (OHLCV + Date/Timestamp checks)  │
│ ├── Rules/Scan API──► acl_tsg/rules.py, conflicts.py                    │
│ ├── Jobs API      ──► job_runner.py (ThreadPoolExecutor max_workers=1)  │
│ │                        └─► acl_tsg/pipeline.py (run_acl_tsg on CPU)   │
│ ├── Research API  ──► read-only JSON/MD loader from timegan/results/    │
│ └── Persistence   ──► db.py (sqlite3 WAL, schema v2, storage/acl_tsg.db)│
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ Disk Artifacts
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Local Storage & Research Core                                           │
│ ├── storage/uploads/<uuid>_<name>.csv                                   │
│ ├── storage/experiments/<job_id>/{input/prepared_ohlcv.csv, output/*}   │
│ └── timegan/{timegan.py, main_timegan.py, acl_tsg/*, metrics/*, scripts/}│
└─────────────────────────────────────────────────────────────────────────┘
```

### Planned LCM, CDM, and AGS Modules — Evidence-Based Mapping

An exhaustive search across `C:\Users\balaj\ACL-TSG` (source files, backups, notebooks, markdown reports, and prior audit documents) confirmed that **the acronyms `LCM`, `CDM`, and `AGS` do not appear verbatim anywhere in the repository**. Rather than inventing unverified expansions, the planned constraint, conflict, and adaptive/generation responsibilities map to actual modules as follows:

| Planned Area | Actual Files / Symbols | Implemented vs. Missing Reality |
|---|---|---|
| **Logical Constraint / Loss Component** | `timegan/acl_tsg/rules.py` (`Rule`, `OHLCV_ORDER_RULES`, `evaluate_ohlcv`), `timegan/acl_tsg/logical_loss.py` (`OHLCVLogicalLoss`, `LogicalLossConfig`), `timegan/acl_tsg/projection.py` (`repair_ohlcv`) | Domain rule evaluation, differentiable $C^1$ smooth-hinge loss, and deterministic rowwise OHLCV projection are **implemented**. Adaptive multiplier scheduling is **missing**; custom `hard` scalar rules cannot enter `OHLCVLogicalLoss` or `repair_ohlcv`. |
| **Conflict Detection & Resolution Component** | `timegan/acl_tsg/conflicts.py` (`detect_conflicts`, `recommend_resolutions`, `verify_rule_change`), `backend/app/main.py` (`/api/conflicts/scan`, `/api/conflicts/verify`) | Conservative scalar interval-propagation conflict checking and ranked recommendations are **implemented**. Frontend button to test/apply recommendations via `/api/conflicts/verify` is **missing**; relational multi-feature inequalities are unsupported (`UNKNOWN`). |
| **Adaptive / Generation & Diagnostics Mechanisms** | `timegan/acl_tsg/pipeline.py` (`run_acl_tsg`), `timegan/acl_tsg/training_diagnostics.py`, `joint_objective.py`, `sequence_acf.py`, `timegan/timegan.py` | Baseline 3-phase TimeGAN, validation-based static candidate weight selection, sequence-ACF probes, and RNG-isolated stage diagnostics are **implemented**. True adaptive gradient scaling or primal-dual $\lambda$ scheduling during training is **missing**. |

---

## 3. Complete Feature Inventory (14 Vision Areas)

| # | Vision Feature | Status | Evidence (Files, Endpoints, Tests) | Concrete Gaps |
|---|---|---|---|---|
| 1 | **Dataset upload, validation and preview** | **WORKING** | `POST /api/datasets/upload`, `POST /api/datasets/load-sample`, `GET /api/datasets`, `GET /api/datasets/{id}`; `backend/app/csv_processor.py`; `frontend/script.js` (`initDropZone`, `renderDatasetSection`); `backend/tests/test_csv_validation.py` (`7` passed), `test_api.py` | No `DELETE /api/datasets/{id}`; `async def upload_dataset` runs blocking `pd.read_csv` on event loop; non-OHLCV benchmark (`timegan/data/energy_data.csv`) cannot be uploaded or inspected in UI. |
| 2 | **Financial time-series data preprocessing** | **PARTIALLY WORKING** | `timegan/acl_tsg/return_preprocessing.py` (`ohlcv_to_return_features`, `prepare_return_splits`, `inverse_generated_sequences`); `backend/app/csv_processor.py` (`prepare_pipeline_input_csv`); `timegan/data_loading.py`, `utils.py` | `run_acl_tsg` (`pipeline.py#L145-L158`) is hardcoded to 5-col OHLCV and `load_dataset` fails if dates aren't stripped first by `job_runner.py`; synthetic CSVs output `sequence_id,time_step` without calendar dates; datasets `< ~54` rows fail default 70/15/15 split with `seq_len=8`. |
| 3 | **Configurable financial and logical constraints** | **PARTIALLY WORKING** | `GET/POST/DELETE /api/rules`; `timegan/acl_tsg/rules.py`; `frontend/script.js` (`openAddRuleModal`, `toggleRuleEnabled`); `test_acl_rules.py`, `test_api.py` | UI modal cannot **edit** an existing rule or set `tolerance` (hardcoded `0.0` at `script.js#L1103`); UI lets users create `kind="hard"` scalar rules, yet `job_runner.py#L186` strips `RuleKind.HARD` before passing `ACLTSGConfig.rules` (`pipeline.py#L90-L91`). |
| 4 | **Conflict detection and analysis** | **PARTIALLY WORKING** | `POST /api/conflicts/scan`, `GET /api/conflicts/scans`, `GET /api/conflicts/scans/{id}`, `POST /api/conflicts/verify`; `timegan/acl_tsg/conflicts.py`; `test_acl_conflicts.py`, `test_api.py` | `/api/conflicts/verify` is **never called by `frontend/script.js`** — users cannot preview or auto-apply `recommend_resolutions` (`adjust_bound`, `change_to_soft`, `disable_rule`) from the Conflicts table; no relational multi-column constraints supported. |
| 5 | **Baseline TimeGAN generation** | **WORKING** | `POST /api/jobs`, `GET /api/jobs`, `GET /api/jobs/{id}`; `timegan/timegan.py`; `backend/app/job_runner.py`; `test_acl_pipeline.py`, `test_generation_jobs.py` (`3` passed) | CPU-only (`device="cpu"`); demo defaults (`epochs=1, seq=8, hidden=8`); no mid-run cancellation endpoint despite `'cancelled'` existing in DB CHECK constraint; `progress_pct` jumps `0% -> 100%`. |
| 6 | **ACL-TSG generation (logic loss + selection + repair)** | **PARTIALLY WORKING** | `timegan/acl_tsg/logical_loss.py`, `projection.py`, `pipeline.py`; `frontend/index.html#L533` (`#gen-logic-weights`); `test_acl_logical_loss.py`, `test_acl_logical_training.py`, `test_ohlcv_projection.py` | UI only offers `[0.0, 0.1]` preset (no custom weights, `smooth_hinge_tau`, or `validation_logic_weight` inputs); `logical_loss_selection.json` and `logical_loss_history.json` are not exposed via `resolve_result_artifact`; frontend ignores `acl` vs `baseline` output differences. |
| 7 | **Adaptive, conflict-aware and logic-guided research mechanisms** | **PARTIALLY WORKING** | `conflicts.py` (pre-gate), `logical_loss.py` (fixed $C^1$ smooth hinge), `training_diagnostics.py`, `joint_objective.py`, `sequence_acf.py`; `test_phase45_joint_objective_ablation.py`, `test_phase47_recovery_input_skip.py`, `test_training_diagnostics.py` | **Adaptive multiplier / dual-ascent scheduling is MISSING** (`LogicalLossConfig` weights are fixed). Phase 4.1–4.7 negative results (low rank `~1.25-1.59`, `recovery_input_skip=True` degrading fidelity) remain unresolved scientifically under short CPU budgets. |
| 8 | **Synthetic data quality evaluation** | **PARTIALLY WORKING** | `timegan/acl_tsg/fidelity.py` (`test_phase2_fidelity.py`); `timegan/metrics/discriminative_metrics.py`, `predictive_metrics.py`; `timegan/scripts/evaluate_phase2_fidelity.py` | Live web jobs (`job_runner.py`) never invoke `fidelity.py`, `discriminative_score_metrics`, or `predictive_score_metrics`. Web UI displays `"Not available"` for Return W1, TSTR RMSE, and Effective Rank on live jobs. `metrics/*.py` lack unit tests. |
| 9 | **PCA and t-SNE visualizations** | **PARTIALLY WORKING** | `timegan/metrics/visualization_metrics.py` (`low_dimensional_representation`, `plot_distribution_estimate`); `timegan/main_timegan.py`; saved static PNGs in `timegan/results/{pca,tsne}.png` | **MISSING in the web application:** No backend endpoint runs `low_dimensional_representation` on live jobs or serves PNG/scatter coordinates, and `frontend/` has no PCA/t-SNE canvas or viewer. No unit test file covers `visualization_metrics.py`. |
| 10 | **Statistical and financial analytics** | **PARTIALLY WORKING** | `frontend/script.js` (`renderAnalyticsPage`); `GET /api/research/phases`; `evaluate_repair_impact.py`, `fidelity.py` | Analytics shows historical Phase 2 & 4.7 charts plus live per-feature mean absolute repair change only. **Missing:** live real-vs-synthetic OHLCV series charts, return histograms, ACF lag curves, cross-correlation heatmaps; `#demoFeatureChart` lacks fixed `.chart-canvas-wrap` height. |
| 11 | **Baseline-versus-ACL-TSG comparison** | **PARTIALLY WORKING** | `run_acl_tsg` produces paired `baseline_generated.csv`, `repaired_generated.csv`, `acl_generated.csv`, `acl_repaired.csv`, and `comparison_report.json` | **MISSING in web UI:** Frontend displays only a tiny `"Selected weight=..."` badge; there is no side-by-side Baseline vs. Repaired vs. ACL Raw vs. ACL Repaired metrics table, logical loss curve chart, or multi-job diff view. |
| 12 | **Experiment management, saving and reproducibility** | **PARTIALLY WORKING** | `storage/acl_tsg.db` (`experiment_history`, `generation_jobs`, `generation_results`), `GET /api/experiments`, `GET /api/research/phases`, `configuration.json`, `scaler_information.json` | No delete/archive/tag/notes edit or ZIP export for experiments; DB stores machine-specific absolute paths (`C:\Users\balaj\...`); no UI multi-run comparison; interactive Chromium browser E2E flow **NEEDS VALIDATION**. |
| 13 | **Results visualization and downloads** | **PARTIALLY WORKING** | `GET /api/jobs/{job_id}/artifacts/{artifact_key}` (`baseline`, `repaired`, `report`, `config`, `scaler`, `acl`, `acl_repaired`); `frontend/script.js` (`renderSelectedJobDetail`) | Cannot download `logical_loss_selection.json`, `logical_loss_history.json`, or `prepared_ohlcv.csv` via API; no in-browser preview table or sequence plot of generated CSV rows (`baseline_generated.csv` / `repaired_generated.csv`). |
| 14 | **Dashboard and application settings** | **PARTIALLY WORKING** | Dashboard (`index.html#L168-L299`, `script.js#L363-L702`, CDP verified `280px` chart height); Settings (`index.html#L696-L747`, `script.js#L169-L239`) | Settings tabs `API & Environment` and `Model Defaults` are **static read-only `<input readonly>`** fields; accent color swatch resets on reload (not saved to `localStorage` or DB); mobile (`390px`) chart card overflows horizontally (`634.67px` width); global search ignores Datasets & Jobs. |

---

## 4. Frontend-to-Backend Integration Status

| Frontend Control / View | Endpoint Used | Integration Status | Notes / Gaps |
|---|---|---|---|
| Sidebar/Topbar Health & Dashboard KPIs | `GET /api/health` | **WORKING** | Live SQLite table counts (`datasets`, `rules`, `conflict_scans`, `generation_jobs`, `experiment_history`) and schema `v2`. |
| Stored Records Summary & Conflict Chart | `GET /api/health`, `GET /api/conflicts/scans` | **WORKING** | Fixed `280px` `.chart-canvas-wrap`; `dashCountsInstanceId` reused cleanly on refresh. |
| Dataset Dropzone & Sample Button | `POST /api/datasets/upload`, `POST /api/datasets/load-sample`, `GET /api/datasets/{id}` | **WORKING** | Real validation diagnostics (`validation_json`), column stats, and 10-row preview; missing dataset Delete button. |
| Rule Configuration Grid & Modal | `GET /api/rules`, `POST /api/rules`, `DELETE /api/rules/{id}` | **WORKING** (Partial UX) | Can add/toggle/delete scalar rules; lacks Edit modal, `tolerance` field, and hard-rule training scope warning. |
| Conflict Detection Scan & History | `POST /api/conflicts/scan`, `GET /api/conflicts/scans` | **PARTIALLY WORKING** | `POST /api/conflicts/verify` exists in `backend/app/main.py` but has **no UI trigger** on Conflicts page. |
| Generator Form, Polling & Downloads | `POST /api/jobs`, `GET /api/jobs/{id}`, `GET /api/jobs/{id}/artifacts/{key}` | **PARTIALLY WORKING** | Queues, polls (`1s`), logs stages, and downloads core CSV/JSON; lacks job cancel button, `logical_loss_*` JSON downloads, and synthetic row/chart preview. |
| Analytics & Experiments Pages | `GET /api/experiments`, `GET /api/research/phases`, `appState.selectedJobDetail` | **PARTIALLY WORKING** | Cleanly separates historical Phase 2–4.7 reports from live SQLite runs; missing PCA/t-SNE, live fidelity suite, and Baseline-vs-ACL visual comparisons. |
| Settings Page (`API`, `Model Defaults`) | None (Browser `localStorage` for `theme` only) | **MOCK / PLACEHOLDER** | `settings-api` and `settings-model` display static readonly fields (`index.html#L732-L743`); accent swatch is not persisted. |

---

## 5. ML Implementation Status (`timegan/`)

* **Core TimeGAN (`timegan/timegan.py`):** Verified CPU PyTorch 2 implementation preserving baseline defaults (`module_name="gru"`, `recovery_output_activation="sigmoid"`, `logical_loss_weight=0.0`, `joint_objective_arm="A"`, `recovery_input_skip=False`).
* **OHLCV Validation, Conflicts, Repair (`timegan/acl_tsg/rules.py`, `conflicts.py`, `projection.py`):** Mathematically sound rowwise Euclidean projection across all 15 `(O, H, L, C)` equality partitions + `Volume >= 0`. Reduces supported OHLCV violations to `0`.
* **Return Preprocessing & Differentiable Logical Loss (`timegan/acl_tsg/return_preprocessing.py`, `logical_loss.py`):** Train-only `StandardScaler`, log returns relative to prior `Close`, sequential compounding reconstruction, and $C^1$ smooth-hinge penalties. **Fixed penalty weights only — no adaptive Lagrange multiplier update.**
* **Fidelity & Scoring Modules (`timegan/acl_tsg/fidelity.py`, `metrics/discriminative_metrics.py`, `predictive_metrics.py`, `visualization_metrics.py`):** Comprehensive evaluation suite exists, **but is disconnected from the live web pipeline (`backend/app/job_runner.py`)**. Note `timegan/metrics/visualization_metrics_backup.py` is dead backup code tracked in Git.
* **Standalone CLI (`timegan/main_timegan.py`):** Legacy CLI works independently (`metrics/visualization_metrics.py` signature aligned), separate from `acl_tsg.pipeline`.

---

## 6. Database and Persistence Status (`storage/acl_tsg.db`)

* **Schema & Driver:** Python `sqlite3`, `SCHEMA_VERSION = 2`, WAL mode, `PRAGMA foreign_keys = ON`, parameterized queries throughout `backend/app/db.py`. Live workspace DB currently holds `2` schema migrations, `1` dataset (`stock_data.csv`), `3` conflict scans, `2` completed demo jobs (`job_332e491d4cd8`, `job_eebfd537bb27`), `2` generation results, and `2` demonstration `experiment_history` rows.
* **Gaps:**
  1. Absolute OS paths persisted in `datasets.stored_path`, `generation_jobs.output_dir`, `generation_results.*_path`, and `experiment_history.artifact_dir` reduce portability if the project folder moves.
  2. `generation_jobs.status` allows `'cancelled'` in SQLite `CHECK`, but no API/DB cancellation path exists.
  3. No dataset deletion or cascade/cleanup UX for pruning old `storage/uploads/` or `storage/experiments/` runs.
  4. `db.list_datasets()` defaults to `limit=100` while `/api/health` counts up to `10000` (`list_datasets(limit=10000)`), causing a mismatch once `>100` records exist.

---

## 7. Testing and Security Status

### Testing Status
* **Automated Python & JS Syntax Checks (Verified at `5758b93` under `.venv-project`):**
  * `node --check frontend/script.js` -> pass (`0`).
  * `pytest backend/tests` -> **`20 passed, 1 warning`** (`test_db.py` [5], `test_api.py` [5], `test_csv_validation.py` [7], `test_generation_jobs.py` [3]).
  * `pytest -q` (`timegan/`) -> **`86 passed, 3 subtests passed`**.
* **Testing Gaps:**
  * **Zero unit tests** for `timegan/metrics/discriminative_metrics.py`, `predictive_metrics.py`, and `visualization_metrics.py` (PCA/t-SNE).
  * **Zero automated browser E2E tests** (Playwright / Selenium) verifying user clicks, form modals, conflict resolution flow, file upload UI, or responsive mobile overflow (`390px` viewport overflow detected in earlier Edge CDP geometry check).

### Security & Input Validation Status
* **Positive Controls:** Parameterized SQLite queries across `db.py` (tested for SQL injection); `Path(filename).name` + UUID prefix prevents upload path traversal; 500 MB streaming cap on uploads (`413`); HTML escaping (`escapeHtml`) across frontend template strings; CORS restricted to `127.0.0.1` / `localhost` ports `5500` and `8000`; zero secrets or credentials in DB or repo.
* **Security & Robustness Gaps:**
  1. **Event-loop blocking & memory spike (`main.py#L440-L450`):** `async def upload_dataset` calls `pd.read_csv(saved_path)` synchronously on FastAPI's asyncio loop; large files block concurrent `/api/health` or polling requests.
  2. **Verbose exception details (`main.py#L482-L486`):** Catches broad `Exception` during CSV upload and echoes raw `str(error)` back to HTTP clients.
  3. **No HTTP security headers / auth / CSV formula sanitization:** Acceptable for single-user local desktop research, unsafe if exposed on a shared network without auth or CSP/X-Content-Type-Options headers.
  4. **Artifact key whitelist omits logical-training JSONs (`db.py#L868-L888`):** Safe whitelist, but blocks downloading `logical_loss_selection.json` and `logical_loss_history.json`.

---

## 8. Research Limitations & Supported vs. Unsupported Claims

* **Supported Claims:**
  * PyTorch 2 TimeGAN baseline parity preserved (`recovery_input_skip=False`, exact match across Phases 4.1, 4.3, 4.5 Arm A, 4.7 under Python `3.14.0` / PyTorch `2.13.0+cpu` / NumPy `2.5.0`).
  * Conservative scalar rule validation and interval conflict detection (`acl_tsg.rules`, `conflicts.py`).
  * Deterministic rowwise least-squares OHLCV repair reducing supported violations to `0` (`acl_tsg.projection.repair_ohlcv`).
  * Leakage-free return preprocessing and validation-only weight candidate comparison (`acl_tsg.return_preprocessing`, `pipeline.py`).
  * Live CPU web application persisting datasets, rules, scans, jobs, and repaired CSV artifacts in SQLite.
* **Unsupported Claims (Must NOT Be Made Without Future Implementation/Evidence):**
  * **Adaptive primal-dual multiplier scheduling** (only fixed `logical_loss_weight` exists).
  * **Improved statistical fidelity, temporal diversity, or predictive utility** from ACL-TSG, ACF penalties, `recovery_input_skip`, or deterministic repair under the tested CPU budgets (Phase 4.1–4.7 results are negative/diagnostic).
  * **Live web fidelity/PCA/t-SNE scoring** (currently offline CLI scripts only; live UI marks W1/TSTR/Rank as `"Not available"`).
  * **General multi-feature financial rule enforcement in training** (training loss + repair only enforce built-in OHLCV + custom `soft` scalar rules, not custom `hard` scalar rules or cross-row financial rules).

---

## 9. Critical Bugs and Risks

1. **[P0] Custom `hard` Scalar Rules Ignored During Training & Repair Without UI Warning:** Creating `kind="hard"` rules (`close >= 50`) passes `/api/conflicts/scan` and appears as `"Active SQLite Rules"` on Generator, but `job_runner.py#L186` drops `RuleKind.HARD` from `ACLTSGConfig.rules` and `repair_ohlcv` does not enforce custom scalar bounds — users receive `repaired_violations: 0` even if their custom hard bound was violated (`RULE_KIND` semantic mismatch).
2. **[P0] Synchronous `pd.read_csv` & Inspection Inside `async def upload_dataset` (`backend/app/main.py#L409-L486`):** Blocks FastAPI's event loop on large CSV uploads while an active job poll is running.
3. **[P1] Absolute Local File Paths Stored in SQLite (`backend/app/db.py`):** Relocating or containerizing `C:\Users\balaj\ACL-TSG` breaks existing DB rows (`stored_path`, `artifact_dir`, `*_csv_path`).
4. **[P1] Mobile Viewport Horizontal Overflow (`frontend/style.css`):** Earlier Edge DevTools (`390x844`) inspection measured `.chart-card` width `634.67px` on a `390px` viewport; Analytics charts (`#demoFeatureChart`, `#lossCurveChart`, `#distributionChart`, `#constraintChart`) still lack `.chart-canvas-wrap`.
5. **[P1] Analytics / Evaluation Disconnection (`job_runner.py`, `frontend/script.js`):** Live web runs omit `acl_tsg.fidelity`, `discriminative_metrics`, `predictive_metrics`, PCA/t-SNE, and Baseline-vs-ACL comparisons, leaving research evaluation incomplete in the GUI.
6. **[P2] Incomplete Conflict & Job Lifecycle Controls:** `/api/conflicts/verify` has no UI button; `generation_jobs` `'cancelled'` state has no API endpoint; `Settings` form inputs and accent color swatch are non-persistent placeholders.

---

## 10. Prioritized Development Roadmap

### P0 — Critical Correctness, Data Integrity, and Blocking Fixes
1. **Fix Custom Hard-Rule Honesty & Repair/Evaluation Alignment:** Either enforce custom scalar `hard` bounds in `evaluate_ohlcv`/post-generation reporting & warning gates, or clearly block/annotate custom `hard` scalar bounds in `job_runner.py` and UI (`renderGeneratorPage`) so `repaired_violations` never misleads users.
2. **Make `upload_dataset` Non-Blocking (`def` or `run_in_threadpool`) & Sanitize Errors:** Offload CSV parsing/analysis off the asyncio event loop cleanly and prevent raw internal exception/path exposure.
3. **Relative Artifact Path Resolution in `backend/app/db.py`:** Store repo-relative paths (resolving dynamically against `REPO_ROOT` with fallback for legacy absolute rows) and replace hardcoded `limit=100` count divergence.

### P1 — Essential Application Functionality
4. **Interactive Conflict Resolution & Rule Editing UI (`frontend/script.js`, `index.html`):** Wire `"Preview Fix"` / `"Apply Fix"` buttons on conflict recommendations to `POST /api/conflicts/verify`, add Edit modal + `tolerance` input for rules, and add `"Delete Dataset"` (`DELETE /api/datasets/{id}`).
5. **Job Cancellation & Real Artifact Completeness (`db.py`, `job_runner.py`, `main.py`):** Expose `POST /api/jobs/{job_id}/cancel` (cooperative flag between epochs/stages) and add `logical_loss_selection` / `logical_loss_history` / `prepared_input` keys to `resolve_result_artifact`.
6. **Responsive Mobile Overflow & Analytics Chart Containers (`frontend/style.css`, `index.html`):** Fix `390px` horizontal overflow across `.topbar`/`.main-wrapper`/`.charts-grid` and wrap Analytics canvases in bounded height containers.
7. **Live Synthetic Preview & Time-Series Sequence Chart (`frontend/` + `GET /api/jobs/{id}/preview`):** Allow inspecting generated OHLCV rows and plotting real vs. baseline vs. repaired synthetic OHLCV sequences directly inside the Generator/Analytics views.

### P2 — Research and Analytics Completeness
8. **Optional Post-Job Fidelity & Quantitative Scoring in Backend (`job_runner.py` + `acl_tsg.fidelity` + `metrics/`):** Add an opt-in checkbox `"Run Fidelity & PCA/t-SNE Evaluation (slower CPU)"` on `GenerationJobRequest` that runs `evaluate_phase2_fidelity`-style return W1 / KS / ACF / covariance rank / Ridge TSTR, PyTorch discriminative/predictive scores, and `low_dimensional_representation` (`pca`, `tsne`) **only against validation/synthetic comparisons without touching baseline model objectives** — populating live Analytics charts & PCA/t-SNE scatter plots cleanly in Chart.js!
9. **Baseline TimeGAN vs. ACL-TSG Comparison View (`frontend/script.js`, `index.html`):** When candidate weights (e.g. `[0.0, 0.1]`) are run, display a dedicated comparison table (Baseline Raw vs. Baseline Repaired vs. ACL Raw vs. ACL Repaired violations, repair deltas, validation score, and joint loss curves from `logical_loss_history.json`).
10. **Experiment Management & Export Enhancements:** Support comparing two saved runs side-by-side, deleting/archiving failed runs, and downloading a reproducible experiment bundle ZIP cleanly.
11. **Explicit Research Decision on Adaptive Multiplier Scheduling:** Only if scientifically approved as a new experimental phase (never silently altering the preserved baseline), design and test an opt-in primal-dual $\lambda$ scheduler with strict validation-only tuning and bitwise baseline parity gates.

### P3 — UI Polish, Settings, and Automated QA
12. **Persistent Settings & Global Search (`frontend/script.js`, `db.py`):** Persist accent swatch and user-preferred demonstration defaults (`epochs`, `sequence_length`, `hidden_dim`, `batch_size`, `seed`, `price_floor`) in `localStorage` or a `settings` table, and extend `#global-search` to Datasets and Generation Jobs.
13. **Unit Tests for `timegan/metrics/` & Browser E2E Verification:** Add unit tests for `visualization_metrics.py`, `discriminative_metrics.py`, `predictive_metrics.py` (`metrics/`), remove dead `visualization_metrics_backup.py` (with approval), and add headless browser / Edge CDP smoke tests covering the full UI flow.

---

### Recommended Implementation Order

1. **Stage A (P0 Safety & Integrity):** Custom rule scope guardrails + non-blocking upload + relative DB path handling + existing test verification.
2. **Stage B (P1 Complete Core Web Workflows):** Conflict verify/apply UI + rule edit + job artifact downloads (`logical_loss_*`) + generated CSV preview & sequence plots + mobile CSS overflow fix.
3. **Stage C (P2 Live Research Analytics & Visualizations):** Opt-in post-generation fidelity (`acl_tsg.fidelity`) + PCA/t-SNE coordinate API & Chart.js scatter plots + Baseline-vs-ACL comparison panel + PyTorch metric unit tests.
4. **Stage D (P3 Settings Persistence & Full Browser QA):** Persistent Settings defaults, accent persistence, global filter coverage, and automated browser E2E test pass.

*No files outside this audit report (`ACL-TSG_COMPLETION_AUDIT.md`) were created or modified, and `storage/acl_tsg.db` and `git` history remain untouched. Ready for your review and approval before implementing Stage A.*
