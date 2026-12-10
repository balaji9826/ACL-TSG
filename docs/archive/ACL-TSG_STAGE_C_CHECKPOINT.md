# ACL-TSG Stage C — Checkpoint Report

**Date:** 2026-12-08
**Base Accepted Commit:** `ca45287d5db06dced5a974cea242e692edfe59e0` (Stage A & Stage B)
**Working Tree Policy:** Uncommitted & unpushed (`git diff timegan` empty; `storage/acl_tsg.db` untouched)
**Isolated Verification Server:** Running & healthy on `http://127.0.0.1:8789` (`PID 24360`, HTTP `200`, `schema_version=2`)

---

## 1. Executive Summary

Stage C backend evaluation, reproducibility metadata tracking, comparison endpoints, automated unit/integration tests, and frontend Chart.js/HTML/CSS analytics views are implemented and preserved across **10 files** (`6` modified, `4` added).

All **backend**, **TimeGAN research**, and **JavaScript syntax** checks pass cleanly after the final edit. Browser UI verification on port `8789` completed live dataset loading and execution of two demonstration jobs (`job_7542422db94b` and `job_2c6734ee9b81`) before the browser subagent terminated due to model quota exhaustion (`RESOURCE_EXHAUSTED` HTTP 429). Read-only API inspection of those two live runs on port `8789` confirmed end-to-end evaluation, PCA/t-SNE projection generation, cross-job compatibility warnings, and path sanitization—and also surfaced **two exact scalar summary key-mapping defects** in `backend/app/evaluator.py` documented in Section 4 for post-checkpoint correction.

---

## 2. Preserved Stage C File Inventory (10 Files)

All 10 Stage C files remain intact and unedited since passing automated tests:

### Modified Files (6)
1. `backend/app/db.py` — Added `"evaluation": "evaluation_report.json"` to `ACLTSGDatabase.OUTPUT_DIR_EXTRA_ARTIFACTS` for artifact discovery and download.
2. `backend/app/job_runner.py` — Added `_rules_signature`, automatic post-generation Stage C `evaluate_generation_outputs(...)` execution, `evaluation_report.json` persistence on disk, and compact reproducibility + scalar `evaluation_summary` persistence into `experiment_history` (without storing large arrays in SQLite).
3. `backend/app/main.py` — Converted all 8 `/api/research/phases` `artifact_path` entries to repo-relative POSIX paths (`timegan/results/...`) and added `GET /api/jobs/{job_id}/evaluation`, `GET /api/compare`, and `GET /api/compare/export`.
4. `frontend/index.html` — Upgraded `#page-analytics` with job evaluation selector, Stage C KPI grid, 6 Chart.js visualization cards, cross-feature correlation heatmap grid, within-run Baseline-vs-ACL comparison card, and cross-job comparison + export controls.
5. `frontend/style.css` — Added responsive styles for Stage C evaluation toolbars, correlation heatmaps, comparison outcome pills, compatibility warning boxes, and reproducibility key-value cards.
6. `frontend/script.js` — Implemented Stage C chart rendering (`evalDistChart`, `evalAcfChart`, `evalPcaChart`, `evalTsneChart`, `evalSeqChart`, `evalDiversityChart`), correlation heatmaps, within-run and cross-job comparisons, Experiment reproducibility cards, and `reproduceExperiment()` form pre-fill.

### New Files (4)
7. `ACL-TSG_STAGE_C_AUDIT.md` — Phase 1 read-only research audit of existing `timegan/acl_tsg` evaluation modules and defects in legacy `metrics/`.
8. `backend/app/evaluator.py` — Core Stage C evaluation and cross-job comparison engine (`EvaluationConfig`, `evaluate_generation_outputs`, `compare_generation_runs`, `extract_candidate_summary`).
9. `backend/tests/test_stage_c_evaluator.py` — 4 unit tests covering distribution shift sensitivity, candid mode-collapse detection, short-sequence/invalid-row handling, fixed-seed projection determinism, and cross-job compatibility checks.
10. `backend/tests/test_stage_c_api.py` — FastAPI end-to-end integration test covering `/api/research/phases` path privacy, `[0.0, 0.1]` generation + `evaluation_report.json` download, `/api/compare`, `/api/compare/export`, and SQLite `experiment_history` metadata.

---

## 3. Automated Test & Integrity Results (Verified)

| Check | Command / Scope | Observed Result |
|---|---|---|
| JS Syntax Check | `node --check frontend/script.js` | Exit code `0` |
| Backend Suite | `pytest -v backend/tests` (Stage A + Stage B + Stage C + API/DB/CSV/Jobs) | **`32 passed`**, 1 FastAPI OpenTelemetry deprecation warning (`39.77s`) |
| TimeGAN Research Suite | `pytest -v` in `timegan/` | **`86 passed, 3 subtests passed`** (`9.66s`) |
| `timegan/` Diff Check | `git diff --stat timegan` | Empty (`''`) — zero modifications to TimeGAN architecture or research defaults |
| Production DB Integrity | Read-only SQLite count check on `storage/acl_tsg.db` | Untouched: `datasets=1`, `rules=0`, `conflict_scans=3`, `generation_jobs=2`, `experiment_history=2` |
| Isolated Live Server | `GET http://127.0.0.1:8789/api/health` (`PID 24360`) | HTTP `200`, `database="connected"`, `schema_version=2`, `generation_jobs=2`, `experiment_history=2` |

---

## 4. Metric Correctness, Comparison Fairness & Reproducibility Inspection

Inspected live outputs on `http://127.0.0.1:8789` from the two completed demonstration jobs on `stock_data.csv` (`sha256: 0204bf32559fc49308e19e9e5d6b1c152fa7421f81530893ff423b31a3887a60`):
- **Job `job_7542422db94b`:** `baseline` (`epochs=1`, `sequence_length=6`, `hidden_dim=4`, `batch_size=32`, `seed=17`, `logical_loss_weights=[]`)
- **Job `job_2c6734ee9b81`:** `acl_tsg` candidate selection (`epochs=1`, `sequence_length=8`, `hidden_dim=4`, `batch_size=32`, `seed=42`, `logical_loss_weights=[0.0, 0.1]`)

### Verified Correct Behaviors
1. **Leak-Free Splits & Scaler Boundary:** `split_summary` partitions `stock_data.csv` chronologically (`3685` rows -> `2579` train / `553` val / `553` test; `2572` / `546` / `546` windows at `seq_len=8`) with `scaler_fit_split: "training_only"`.
2. **Core Metric Fidelity & Utility:** On `job_2c6734ee9b81`, live evaluation computed:
   - Marginal returns vs `real_test`: `return_mean_w1 = 0.05506`, `return_mean_ks = 0.57085`, `close_return_w1 = 0.00989`
   - Cross-feature return correlation MAE: `0.88159` (levels MAE: `0.01748`)
   - Diversity (`acl_tsg.training_diagnostics.cross_sequence_diversity`): `effective_covariance_rank = 1.42385`, `pairwise_rms_distance = 0.00269`, `exact_unique_sequences = 546/546`
   - Predictive utility (`acl_tsg.fidelity.ridge_predictive_utility` + `zero_return_predictive_utility`): `TRTR Close RMSE = 0.01439`, `Zero-return ref = 0.01451`, `TSTR Close RMSE = 0.01910` (`R² = -0.73685`)
   - Constraints: `builtin_violations = 0`, `user_hard_violations = 0`, `user_soft_violations = 0`
   - Projections: both `pca` and joint `tsne` on standardized within-sequence return transitions returned `"status": "ok"`.
3. **Candid Within-Run & Cross-Job Comparison:**
   - Within `job_2c6734ee9b81`, `baseline_raw == baseline_repaired == acl_raw == acl_repaired` (with `selected_logical_loss_weight: 0.0` because `0` raw violations gave no active logical-loss gradient steps, matching Phase 3.5's research finding). `baseline_vs_acl_comparison` candidly reported `{improved: 0, worsened: 0, unchanged: 11, unavailable: 2}` without inflating results.
   - Cross-job `GET /api/compare?baseline_job_id=job_7542422db94b&candidate_job_id=job_2c6734ee9b81` explicitly set `strictly_comparable = false` and `compatible_for_direct_comparison = false`, flagging `"Incompatible sequence_length: baseline=6 vs candidate=8."` (`critical: true`) and `"Different seed: baseline=17 vs candidate=42."`, and reported mixed outcomes `{improved: 4, worsened: 4, unchanged: 3, unavailable: 2}` honestly (e.g., `return_mean_w1` `-0.00229`, `tstr_close_rmse` `-0.02711`, vs `return_corr_mae` `+0.59117` and `pairwise_rms_distance` `-0.03555`).
4. **Reproducibility & Path Privacy:**
   - Every `/api/jobs/{id}/evaluation` report captures `dataset_id`, `dataset_sha256`, `seed`, `generation_config`, `evaluation_config`, `software_versions` (`python 3.11.9`, `numpy 2.3.5`, `pandas 2.3.3`, `scipy 1.17.1`, `scikit_learn 1.7.2`, `torch 2.9.1+cpu`), and relative `artifact_files`.
   - `/api/research/phases` exposes only repo-relative POSIX paths (`timegan/results/...`) and `/api/experiments` exposes relative `experiments/job_.../output` paths with zero `C:\Users\...` leakage.

### Key-Mapping Defects Found During Metric Inspection (Fix Post-Checkpoint)
Because the 10 Stage C files are frozen at this checkpoint, **two defects in `backend/app/evaluator.py` are documented here without altering files**:
1. **`sequence_acf1_mean` reads wrong key (`mean` vs `value`):** `acl_tsg.sequence_acf.ACF1Diagnostics` serializes the pooled lag-1 ACF scalar under `"value"` (`0.99780` on `job_2c6734ee9b81` synthetic vs `-0.00334` on `real_test`, and `0.00242` on `real_training`), whereas `extract_candidate_summary` in `backend/app/evaluator.py` reads `acf_seq.get("mean")`, causing `candidate_summaries[*].sequence_acf1_mean` and comparison rows for `Within-Sequence Close Return ACF(1)` to report `null` / `"unavailable"`.
2. **`near_duplicate_rate_001` & collapse threshold read wrong keys (`threshold_0.01.rate` vs `0.01.near_neighbor_sequence_rate`):** `acl_tsg.training_diagnostics.cross_sequence_diversity` outputs `near_duplicate_thresholds["0.01"]["near_neighbor_sequence_rate"]` (`1.0` = `100%` on `job_2c6734ee9b81`), whereas `extract_candidate_summary` and `_assess_mode_collapse` read `near_duplicate_thresholds["threshold_0.01"]["rate"]`. Consequently, `near_duplicate_rate_001` reports `null` / `"unavailable"` and `_assess_mode_collapse` scored `job_2c6734ee9b81` (`100%` near-neighbors at `0.01`, `pairwise_rms=0.00269`) as `"elevated"` risk instead of `"high"` collapse risk.

---

## 5. Pending Browser Verification Tests

Once browser verification resumes against `http://127.0.0.1:8789/` (or after applying the two post-checkpoint key fixes above), the following browser/UI checks remain pending:

1. **Generator Detail Stage C Integration:** Inspect `job_2c6734ee9b81` in Generator and confirm the `Stage C Evaluation JSON` artifact download link and `Stage C Research Evaluation Summary` block display populated scalars cleanly.
2. **Analytics 6 Chart.js Visualizations & Controls:** On `#page-analytics`, verify non-zero canvas bounding boxes (`width > 0`, `height > 0`) and Chart rendering for:
   - `#evalDistChart` + changing `#eval-dist-feature` (e.g., `close_log_return` -> `close`)
   - `#evalAcfChart` + changing `#eval-acf-space` (`return` -> `level`)
   - `#evalPcaChart` (2D PCA scatter points)
   - `#evalTsneChart` (2D t-SNE scatter points)
   - `#evalSeqChart` + `#eval-seq-index` selector
   - `#evalDiversityChart`
3. **Correlation Heatmaps Grid (`#eval-corr-grid`):** Verify 5×5 correlation tables for `Real Test`, `Baseline Repaired`, and `ACL-TSG Repaired` render cleanly without overlap or truncation, with off-diagonal MAE badges.
4. **Within-Run & Cross-Job Comparison UI:** Verify `#analytics-bva-body` table, select `job_7542422db94b` vs `job_2c6734ee9b81` in `#compare-job-a` / `#compare-job-b`, click `#compare-runs-btn`, confirm compatibility warning banner renders, confirm comparison table rows render, and verify `#export-compare-btn` triggers valid JSON download.
5. **Experiments Reproducibility & Form Pre-Fill:** On `#page-experiments`, verify `Dataset & SHA-256`, `Model Config`, `Software Stack`, `Eval Highlights`, and relative `Artifacts:` text (confirm zero `C:\Users\` strings in visible DOM), click **Reproduce Config** on `job_7542422db94b`, and confirm navigation to Generator with `#seq-length=6` and `#gen-seed=17` pre-filled.
6. **Responsive Mobile Check & Error Audit:** Test viewport `390x844` on Analytics (`document.documentElement.scrollWidth <= window.innerWidth + 2`), confirm zero console errors and zero failed network requests, and capture verification screenshots before cleanly stopping the isolated server.
