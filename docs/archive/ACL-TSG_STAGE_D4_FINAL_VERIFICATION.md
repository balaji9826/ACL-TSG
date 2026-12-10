# ACL-TSG Stage D4 — Final Verification Report

**Date:** 2026-12-09
**Scope:** End-to-end automated and isolated live-server verification covering Stage D1–D3 integration (`backend/app/evaluator.py`, `backend/app/job_runner.py`, `frontend/index.html`, `frontend/script.js`, `backend/tests/test_stage_d_diagnostics.py`), regression preservation of Stages A–C and `timegan/`, and database integrity.

---

## 1. Automated Verification Summary

| Check | Scope / Command Target | Result | Notes |
|---|---|---|---|
| Frontend JS Syntax | `node --check frontend/script.js` | **PASS** (exit `0`) | Run after final JS/HTML edits |
| Full Backend Suite | `pytest -v backend/tests` | **PASS** (`39 passed`, `1 warning`, `46.07s`) | Includes 4 new Stage D tests in `test_stage_d_diagnostics.py` plus Stage A/B/C/API/DB/CSV suites |
| Full TimeGAN Suite | `pytest -v` in `timegan/` | **PASS** (`86 passed`, `3 subtests passed`, `10.08s`) | Confirms zero regressions in ACL-TSG, conflicts, logical loss, projection, ACF, and diagnostics |
| TimeGAN Isolation Check | `git --no-pager diff --stat timegan` | **PASS** (empty `''`) | Zero changes to `timegan/` model architecture, `ACLTSGConfig` defaults, or historical research artifacts |
| Original DB Integrity | `storage/acl_tsg.db` read-only row counts | **PASS** (`datasets=1, rules=0, conflict_scans=3, generation_jobs=2, experiment_history=2`) | Unmodified throughout Stage D |

### Stage D Backend Regression Coverage (`backend/tests/test_stage_d_diagnostics.py`)
1. `test_collapse_type_distinguishes_amplitude_vs_low_rank_vs_constant`: Verifies `_assess_mode_collapse` separates `amplitude_collapse` (`ep1` low-RMS/100%-duplicate), `low_rank_structural` (`ep5` healthy-RMS/low-rank), and `severe_constant_collapse` (`UNDEFINED` zero-variance) with `top1_eigenvalue_share`.
2. `test_stage_d_evaluator_fields_and_low_epoch_diagnostic_note`: Verifies `close_level_w1`, `total_variance`, `inverse_volume_zero_or_negative_count == 0`, and `diagnostic_notes` (`epochs < 5` undertraining note and `close_level_w1` scale note).
3. `test_stage_d_job_warning_and_core_workflows_preserved`: End-to-end `TestClient` API check verifying `/api/health`, dataset upload, conflict verification (`/api/conflicts/verify` & `/api/conflicts/scan`), strict rule rejection, `epochs=1` low-budget warning propagation (`warnings`), Stage D evaluation fields (`collapse_type`, `close_level_w1`, `diagnostic_notes`), Baseline-vs-ACL comparison, artifact downloads, and dataset dependency protection.
4. `test_timegan_research_defaults_remain_preserved`: Confirms `ACLTSGConfig` defaults (`epochs=1, hidden_dim=4, num_layers=2`) remain untouched.

---

## 2. Isolated Live Browser Verification (`http://127.0.0.1:8789/`)

Executed against an isolated FastAPI/uvicorn instance backed by `scratch/stage_c_live/test_stage_c.db` (gracefully stopped and cleaned up immediately afterward so `storage/acl_tsg.db` remained untouched):

1. **HTTP & Console Cleanliness:**
   - `/` and all initial static/API requests (`14` initial, `20` total tracked across flows) returned HTTP `200`.
   - Browser console errors: **`0`**; HTTP status `>= 400` errors: **`0`**.
2. **Generator Defaults & Stage D Guidance (`#gen-epochs`, `#gen-hidden-dim`):**
   - Verified live DOM values: `#gen-epochs = "5"`, `#gen-hidden-dim = "8"`.
   - Verified helper text displayed cleanly: `"Recommended: 5 epochs (hidden_dim=8) on CPU (~30–60s). 1–2 epochs is a fast smoke test only and causes undertraining collapse."`
3. **Backward Compatibility on Pre-Stage-D Cached Evaluation Records (`schema_version: "stage_c.v1"`):**
   - Inspected both historical isolated jobs (`job_2c6734ee9b81` and `job_7542422db94b`) on Generator Job Details and Analytics (`Live Job Evaluation & Visual Diagnostics (Stage C)`).
   - Verified Stage D UI slots handle missing legacy fields honestly without fabricating `0`: displays `Close Level W1: Unavailable` / `Close Lvl W1: Unavailable` and `Mode Collapse Risk: high (Unavailable)` / `Risk: high (Unavailable)` alongside `Rank 1.42 vs real test 19.94` (`job_2c6734ee9b81`) and `Rank 1.23 vs real test 14.53` (`job_7542422db94b`).
4. **Analytics Charts & Responsive Mobile Viewport (`390 x 844`):**
   - Verified `10` Chart.js canvases (`evalDistChart`, `evalAcfChart`, `evalPcaChart`, `evalTsneChart`, `evalSeqChart`, `evalDiversityChart`, `demoFeatureChart`, `lossCurveChart`, `distributionChart`, `constraintChart`), correlation heatmaps, and comparison tables rendered without error.
   - Verified mobile responsiveness at `390 x 844` across Dashboard, Generator, and Analytics (`htmlWidth=382.4`, `bodyWidth=382.4`, `mainWidth=382.4`, `mainX=0`, `h1` horizontal offset `14 -> 14` after horizontal wheel test; zero page-level horizontal scroll). Note: in the sandboxed browser runner `page.evaluate` is unsupported, so overflow was verified via bounding boxes and wheel scrolling rather than direct `document.documentElement.scrollWidth` JS evaluation; additionally, live end-to-end UI rendering of newly computed `amplitude_collapse` / `low_rank_structural` / `diagnostic_notes` strings on a newly submitted Stage D job was verified via backend `TestClient` integration tests rather than submitting a new training run inside the browser verifier.

---

## 3. Release Readiness

All Stage D verification checks pass cleanly with zero regressions across Stages A–C and `timegan/`. The curated Stage D files are ready to commit and push to `origin/master`.
