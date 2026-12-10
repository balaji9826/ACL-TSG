# ACL-TSG Stage D2 — Confirmed Defect Fixes Report

**Date:** 2026-12-09
**Baseline:** `ACL-TSG_STAGE_D1_DIAGNOSIS_REPORT.md`
**Modified Files:** `backend/app/evaluator.py`, `backend/app/job_runner.py`, `frontend/index.html`, `frontend/script.js`
**New Test File:** `backend/tests/test_stage_d_diagnostics.py`

---

## 1. Confirmed Defects Fixed (And Non-Defects Preserved)

Following D1's empirical findings, only confirmed application, configuration-default, and diagnostic-reporting defects were modified. Model architecture, `TimeGAN` training defaults (`ACLTSGConfig.epochs=1, hidden_dim=4`), `logical_loss.py`, `return_preprocessing.py`, and `repair_ohlcv` projection were verified non-causal and preserved unchanged (`git diff timegan` empty).

### Fix 1 — Prevent Unintended 1-Epoch Undertraining Collapse in Generator UI (`frontend/index.html`, `backend/app/job_runner.py`, `backend/app/evaluator.py`)
- **Evidence (D1):** `ep1_h4` leaves Embedding loss at `10.05` (`pw_rms = 0.00269`, `near_dup @0.01 = 100%`), whereas `ep5_h8` raises `pw_rms` to `1.1069` (`near_dup = 0%`, `rank = 4.0928`, `return_mean_w1 = 0.01124`). Previously `#gen-epochs` defaulted to `1` without any warning.
- **Changes:**
  - Updated `#gen-epochs` in `frontend/index.html` default `value="5"` (matching existing `hidden_dim="8"`) with an inline explanatory hint recommending 5 epochs (`~30–60s` CPU) and warning that 1–2 epochs is a smoke test prone to undertraining collapse.
  - Preserved `epochs=1` capability in `GenerationJobRequest` and `ACLTSGConfig` so fast smoke tests remain valid, while appending an explicit low-budget warning in `backend/app/job_runner.py` (`warnings_list`) and `backend/app/evaluator.py` (`diagnostic_notes`) whenever `epochs < 5`.

### Fix 2 — Distinguish Amplitude Collapse vs. Low-Rank Structural Collapse (`backend/app/evaluator.py`, `frontend/script.js`)
- **Evidence (D1):** Both `ep1_h4` (`pw_rms=0.00269, dup=100%, total_var=0.000173`) and `ep5_h8` (`pw_rms=1.1069, dup=0%, rank=4.09`) triggered diversity risk alerts without separating undertraining amplitude collapse from structural low rank.
- **Changes:**
  - Updated `_assess_mode_collapse(...)` to emit `collapse_type` (`"amplitude_collapse"`, `"low_rank_structural"`, `"severe_constant_collapse"`, `"moderate_diversity_deficit"`, `"low_risk"`, or `"unavailable"`), plus `total_variance` and `top1_eigenvalue_share`.
  - Surfaced `collapse_type` and `diagnostic_notes` inside Generator job details and Analytics Diversity cards/banners (`frontend/script.js`).

### Fix 3 — Separate Price-Level W1 from Share-Volume Unit Dominance & Verify Volume Clamping (`backend/app/evaluator.py`, `frontend/script.js`)
- **Evidence (D1):** Raw `level_mean_w1` (`~1.56M`) averages USD prices (`755.25`) with share Volume (`7,806,920`).
- **Changes:**
  - Added `close_level_w1` and `total_variance` to `extract_candidate_summary` (`candidate_summaries`) and surfaced `Close Lvl W1` alongside `Close Ret W1` on Generator and Analytics.
  - Recorded `inverse_volume_zero_or_negative_count` per candidate in `candidates` metadata and added an explanatory scale note inside `diagnostic_notes`.

---

## 2. Regression Tests Added (`backend/tests/test_stage_d_diagnostics.py`)

1. `test_collapse_type_distinguishes_amplitude_vs_low_rank_vs_constant`: Verifies `_assess_mode_collapse` classifies `ep1` low-RMS/100%-duplicate as `amplitude_collapse`, `ep5` healthy-RMS/low-rank as `low_rank_structural`, and `UNDEFINED` zero-variance as `severe_constant_collapse`, alongside exact `top1_eigenvalue_share`.
2. `test_stage_d_evaluator_fields_and_low_epoch_diagnostic_note`: Verifies `close_level_w1`, `total_variance`, `inverse_volume_zero_or_negative_count == 0`, and `epochs=1 < 5` / `close_level_w1` diagnostic notes.
3. `test_timegan_research_defaults_remain_preserved`: Verifies `ACLTSGConfig` research defaults (`epochs=1, hidden_dim=4, num_layers=2`) remain unaltered.
