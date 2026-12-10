# ACL-TSG Stage C — Metric Mapping Fix Report

**Date:** 2026-12-08
**Starting Baseline:** `ACL-TSG_STAGE_C_CHECKPOINT.md`
**Modified Files:** `backend/app/evaluator.py`, `backend/tests/test_stage_c_evaluator.py`
**Working Tree Policy:** Uncommitted & unpushed (`git diff timegan` empty; `storage/acl_tsg.db` preserved; isolated server on port `8789` still healthy)

---

## 1. Defects Resolved

Inspection of live Stage C evaluation payloads in `ACL-TSG_STAGE_C_CHECKPOINT.md` identified two scalar key-mapping defects in `backend/app/evaluator.py`. Both are now fixed cleanly without changing metric definitions, TimeGAN architecture, or training defaults.

### Defect 1: Lag-1 Autocorrelation (`ACF1Diagnostics.value` vs `.mean`)
- **Cause:** `acl_tsg.sequence_acf.ACF1Diagnostics` serializes the pooled lag-1 close-return autocorrelation as `"value"` (alongside `"undefined_reason"` and variance diagnostics), whereas `backend/app/evaluator.py` read `.get("mean")` in three locations:
  1. `extract_candidate_summary` (`sequence_acf1_mean`)
  2. `evaluate_generation_outputs` (`real_acf1_mean`)
  3. `compare_generation_runs` (`real_acf_ref`)
- **Fix:**
  - Added `_extract_finite_float(value)` and `_extract_acf1_value(acf_block)` in `backend/app/evaluator.py` so every consumer reads `acf_block.get("value")` through a single validated helper.
  - Preserved the `ACF1Diagnostics` pooled sequence-local definition without altering `timegan/acl_tsg/sequence_acf.py`.
  - Non-mapping blocks, `None`, booleans, and non-finite numbers (`NaN`/`±inf`) explicitly return `None` (`unavailable` in comparison tables), never silently substituting `0.0`.

### Defect 2: Near-Duplicate Sequence Rate (`0.01` & `_assess_mode_collapse`)
- **Cause:** `acl_tsg.training_diagnostics.cross_sequence_diversity` serializes per-threshold rates under `near_duplicate_thresholds["0.01"]["near_neighbor_sequence_rate"]`, whereas `extract_candidate_summary` and `_assess_mode_collapse` read `near_duplicate_thresholds["threshold_0.01"]["rate"]` and defaulted missing metrics (`near_dup_001` / `pw_mean`) to `0.0`.
- **Fix:**
  - Added `_extract_near_duplicate_rate(div_block, threshold_key="0.01")` in `backend/app/evaluator.py` to read `near_duplicate_thresholds["0.01"]["near_neighbor_sequence_rate"]` cleanly via `_extract_finite_float(...)`, returning `None` when missing or non-finite.
  - Updated `_assess_mode_collapse(candidate_name, candidate_div, real_div)`:
    - Reads `near_duplicate_thresholds["0.01"]["near_neighbor_sequence_rate"]`, `pairwise_rms_distance["mean"]`, and `flattened_sequence_covariance_effective_rank` safely as optional finite values (`None` when missing, never `0.0`).
    - When `sequence_count < 2` OR all primary diversity diagnostics (`effective_rank` status/value, `unique_ratio`, `near_dup_001`, `pairwise_rms_distance`) are absent, returns `"risk": "unavailable"` rather than misclassifying missing diagnostics as `"low"` risk / `0%` duplication.
    - Preserves threshold semantics: `high` collapse risk if `eff_rank_status == "UNDEFINED"`, `eff_rank <= 1.25`, `unique_ratio < 0.25`, or `near_dup_001 > 0.50`; `elevated` collapse risk if `pw_mean < 0.35 * real_pw`, `eff_rank < 0.30 * real_eff`, `near_dup_001 > 0.10`, or `unique_ratio < 0.80`; `low` otherwise.
    - Reports explicit `"unavailable"` note strings in `reasons` if `near_dup_001`, `pairwise_rms_distance`, or `effective_rank` is missing.

---

## 2. Regression Tests Added (`backend/tests/test_stage_c_evaluator.py`)

Added three unit regression tests matching actual `ACF1Diagnostics` and `cross_sequence_diversity` structures:

1. `test_acf1_and_near_duplicate_exact_extraction_and_comparison_parity`:
   - Runs `evaluate_generation_outputs(...)` on diverse shifted baseline vs tightly clustered near-duplicate ACL sequences (`jitter=1e-5`).
   - Asserts `candidate_summaries[*]["sequence_acf1_mean"]` matches `sequence_lag1_acf[*]["value"]`.
   - Asserts `candidate_summaries[*]["near_duplicate_rate_001"]` matches `near_duplicate_thresholds["0.01"]["near_neighbor_sequence_rate"]` (`1.0` for clustered ACL, `0.0` for shifted baseline).
   - Asserts clustered ACL receives `collapse_diagnosis["acl_repaired"]["risk"] == "high"`.
   - Confirms `sequence_acf1_mean` and `near_duplicate_rate_001` are evaluated (non-`unavailable`) in both within-run `baseline_vs_acl_comparison` and cross-job `compare_generation_runs`, with `real_test_acf1_reference` populated.
2. `test_missing_or_invalid_acf1_and_near_duplicate_never_become_zero`:
   - Tests `value=None`, `value=float("nan")`, missing `"0.01"` key, and `near_neighbor_sequence_rate=None`.
   - Verifies extracted `sequence_acf1_mean` and `near_duplicate_rate_001` are strictly `None` (never `0.0`).
   - Verifies unrelated summary metrics (`return_mean_w1`, `volatility_w1`, `return_corr_mae`, `effective_covariance_rank`, `pairwise_rms_distance`, `tstr_close_rmse`, `builtin_violations`) remain unchanged.
3. `test_assess_mode_collapse_reacts_to_high_low_and_missing_diagnostics`:
   - Verifies `_assess_mode_collapse` transitions cleanly across `low` (`0.0`), `elevated` (`0.20`), and `high` (`0.75`) near-duplicate rates, returns `"unavailable"` when diagnostic blocks are missing, and emits `"unavailable"` reason text for partial missing near-duplicate fields instead of assuming `0%`.

---

## 3. Post-Fix Verification Results

| Check | Command / Target | Exact Result |
|---|---|---|
| JS Syntax Check | `node --check frontend/script.js` | Exit code `0` |
| Backend Suite | `pytest -v backend/tests` | **`35 passed`**, 1 FastAPI OpenTelemetry deprecation warning (`34.96s`) |
| TimeGAN Research Suite | `pytest -v` in `timegan/` | **`86 passed, 3 subtests passed`** (`9.08s`) |
| TimeGAN Git Diff | `git diff --stat timegan` | Empty (`''`) — architecture, defaults & methodology unchanged |
| Original DB Counts | Read-only check of `storage/acl_tsg.db` | Unchanged (`datasets=1`, `rules=0`, `conflict_scans=3`, `generation_jobs=2`, `experiment_history=2`) |
| Isolated Server | `GET http://127.0.0.1:8789/api/health` (`PID 24360`) | HTTP `200`, running & healthy (untouched per restriction; note it still serves pre-fix in-memory code and cached outputs until restarted for browser testing) |
