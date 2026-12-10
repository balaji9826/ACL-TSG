# ACL-TSG Stage C — Final Browser & End-to-End Verification Report

**Date:** 2026-12-08
**Base Accepted Commit:** `ca45287d5db06dced5a974cea242e692edfe59e0` (Stage A & Stage B)
**Isolated Verification Target:** `http://127.0.0.1:8789/` (`test_stage_c.db`, zero writes to `storage/acl_tsg.db` or `timegan/`)
**Working Tree Policy:** Uncommitted & unpushed (`git diff timegan` empty)

---

## 1. Server Lifecycle & Health Check

1. **Previous Server Stop:** Stopped pre-fix server process `PID 24360` (`taskkill /PID 24360 /T` -> `/F` fallback as child console process required forced termination) and confirmed TCP port `8789` closed (`CLOSED`).
2. **Database & Output Preservation:** Verified `test_stage_c.db` retained `datasets=1`, `generation_jobs=2`, `generation_results=2`, `experiment_history=2`. Cleared only stale pre-fix `evaluation_report.json` cache files inside the scratch output folders for `job_2c6734ee9b81` and `job_7542422db94b` so the updated `backend/app/evaluator.py` recomputed them cleanly from the existing CSVs.
3. **Restart & Health Verification:** Restarted the isolated FastAPI/uvicorn server on port `8789` (`http://127.0.0.1:8789`) using updated `backend/app/evaluator.py` and `frontend/script.js`.
   - `GET /api/health` returned **HTTP `200`**:
     `{"status":"healthy","service":"ACL-TSG Backend","database":"connected","schema_version":2,"counts":{"datasets":1,"rules":0,"conflict_scans":2,"generation_jobs":2,"experiment_history":2}}`
   - Confirmed recomputed evaluation summaries prior to browser launch:
     - `job_2c6734ee9b81` (`acl_repaired`): `sequence_acf1_mean = 0.9978046669048791`, `near_duplicate_rate_001 = 1.0`, `mode_collapse_risk = "high"`, `return_mean_w1 = 0.05506`, `tstr_close_rmse = 0.01910`, `effective_covariance_rank = 1.42385`
     - `job_7542422db94b` (`baseline_repaired`): `sequence_acf1_mean = 0.9048058374348382`, `near_duplicate_rate_001 = 1.0`, `mode_collapse_risk = "high"`, `return_mean_w1 = 0.05735`, `tstr_close_rmse = 0.04622`, `effective_covariance_rank = 1.23078`

---

## 2. Live Browser Verification Summary

Executed via automated Chromium browser (`visited_origins: http://127.0.0.1:8789`, `blocked_origins: none`, **0 console errors**, **0 failed network requests** across 19 requests):

| Check | Status | Observed Evidence |
|---|---|---|
| Initial Load (`http://127.0.0.1:8789/`) | **PASS** | HTTP `200`; loading overlay dismissed cleanly; Dashboard showed `1` dataset, `2` generation jobs, `2` demo runs; `0` console/network errors |
| Generator Evaluation Summary | **PASS** | Job history showed `job_2c6734ee9b81` and `job_7542422db94b` (`Completed`). Job detail showed `Stage C Evaluation JSON` link (`/api/jobs/job_2c6734ee9b81/artifacts/evaluation`), preview (`Rows 1–25 of 4368`), and summary: `Candidate: acl_repaired · Return Mean W1: 0.05506 · TSTR Close RMSE: 0.01910 · Close ACF(1): 0.9978 · Effective Rank: 1.42 · Near-Dup @0.01: 100.0% · Mode Collapse Risk: high` |
| Analytics KPI Cards (`job_2c6734ee9b81`) | **PASS** | Rendered `ACL-TSG Repaired`, `stock_data.csv (0204bf32559f)`, Return W1/KS `0.05506 / 0.5709`, Rank `1.42 · Risk: high`, Near-dup `@0.01: 100.0%`, TSTR `0.01910` vs TRTR `0.01439` (`Zero-return ref: 0.01451`), `ACF(1) 0.9978 · Vol W1 0.01093`, Corr MAE `0.8816` (Levels `0.0175`), `OHLCV: 0 · Hard: 0 · Soft: 0`, `seed=42 · epochs=1 · seq=8` |
| Analytics 6 Chart.js Canvases | **PASS** | All 6 canvases (`#evalDistChart`, `#evalAcfChart`, `#evalPcaChart`, `#evalTsneChart`, `#evalSeqChart`, `#evalDiversityChart`) visible at `384.60 × 280.00` px; verified `#eval-dist-feature` (`"close"`) and `#eval-acf-space` (`"level"`) switching cleanly |
| Cross-Feature Correlation Heatmaps | **PASS** | `#eval-corr-grid` displayed `Real Test` (`Reference`), `Baseline Repaired` (`MAE 0.882`), `ACL-TSG Repaired` (`MAE 0.882`), and `Baseline Raw` (`MAE 0.882`) |
| Within-Run Baseline vs ACL Comparison | **PASS** | `#analytics-bva-body` displayed `Improved: 0`, `Worsened: 0`, `Unchanged: 13`, `Unavailable: 0`, including populated `Near-Duplicate Rate (@0.01)` (`1.00000`) and `Within-Sequence Close Return ACF(1)` (`0.99780`) |
| Cross-Job Comparison & Export | **PASS** | Compared `job_7542422db94b` vs `job_2c6734ee9b81` (`GET /api/compare?...` -> `200`). Warning box displayed: `Incompatible sequence_length: baseline=6 vs candidate=8. · Different seed: baseline=17 vs candidate=42.` Outcome counts: `+4 improved · 5 worsened · 0 N/A` (`13` rows, `TRTR Close RMSE: 0.01436`). Clicking `Export Comparison JSON` downloaded `acl_tsg_compare_job_7542422db94b_vs_job_2c6734ee9b81.json` (`5539` bytes) |
| Missing Metric Handling (`Unavailable` vs `0`) | **PASS** | Live-served `/script.js` inspection confirmed `formatNum(value)` and `formatPercent(value)` both return `"Unavailable"` on `null`, `undefined`, booleans, or non-finite inputs (never `"0"`), matching `backend/tests/test_stage_c_evaluator.py` backend assertions (`None` / `"unavailable"`). *(Note: `page.evaluate()` is disabled by the browser worker sandbox, so in-page JS invocation was not run directly.)* |
| Experiments & `Reproduce Config` | **PASS** | Confirmed both demonstration runs (`job_2c6734ee9b81` and `job_7542422db94b`) with SHA-256 `0204bf32559f`, software stack (`py 3.11.9 · torch 2.9.1+cpu · np 2.3.5`), relative artifact paths (`experiments/job_.../output`), and zero `C:\Users\` strings in visible DOM. Clicking `Reproduce Config` on `job_7542422db94b` navigated to Generator and pre-filled `#seq-length="6"` and `#gen-seed="17"` |
| Mobile Responsiveness (`390 × 844`) | **PASS** | Viewport set to `390 × 844`. `body` width `382.4px`, `#evalDistChart` `279.2px` (`right=330.8`), `#eval-corr-grid` `311.2px`, `#analytics-compare-card` `354.4px`; `h1` position unchanged on horizontal wheel (`h1Moved: false`), zero overflow. *(Note: `scrollWidth` via `page.evaluate()` is disabled in the browser sandbox.)* Host screenshot inspected: `final_step_24.png` |

---

## 3. Integrity & Non-Regression Confirmation

1. **Generated Outputs & Experiment Records Intact (Isolated DB):**
   - `/api/experiments` contains both original demonstration runs (`exp_bb0c230139a2` -> `job_2c6734ee9b81`, `exp_ca363e10a118` -> `job_7542422db94b`), both with `artifact_dir_exists: true`.
   - `job_2c6734ee9b81` retains all 10 artifacts (`baseline`, `repaired`, `report`, `config`, `scaler`, `acl`, `acl_repaired`, `logical_loss_selection`, `logical_loss_history`, `evaluation`); `job_7542422db94b` retains all 6 artifacts (`baseline`, `repaired`, `report`, `config`, `scaler`, `evaluation`).
2. **Original Workspace & Research Code Untouched:**
   - Read-only check on `storage/acl_tsg.db`: unchanged (`datasets=1`, `rules=0`, `conflict_scans=3`, `generation_jobs=2`, `experiment_history=2`).
   - `git diff --stat timegan`: empty (`''`) — TimeGAN model architecture, `recovery_input_skip=False`, training defaults, and Phase 2–4.7 historical reports remain completely unmodified.
3. **Suite Parity (Previous Verified Runs in `ACL-TSG_STAGE_C_METRIC_FIX_REPORT.md` + `script.js` Check):**
   - `node --check frontend/script.js`: exit code `0` (verified after the final edit to `frontend/script.js`).
   - Prior automated suites (`35 passed` in `backend/tests`, `86 passed, 3 subtests passed` in `timegan/`) passed after all Python changes.
4. **Git State:** Uncommitted and unpushed as requested.
