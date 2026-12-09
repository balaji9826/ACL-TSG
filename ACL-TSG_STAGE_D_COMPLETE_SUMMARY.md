# ACL-TSG Stage D — Complete Summary Report (D1–D4)

**Date:** 2026-12-09
**Scope:** End-to-end execution of Stage D (D1 Root-Cause Diagnosis, D2 Confirmed Fixes, D3 Controlled Baseline-vs-ACL Validation, and D4 Integration & Verification) without modifying `timegan/` model architecture, research defaults, historical outputs, or `storage/acl_tsg.db`.

---

## 1. What Was Investigated (Stage D1)

Stage C evaluation on `job_2c6734ee9b81` (`epochs=1, hidden_dim=4, seq_len=8, batch_size=32, seed=42, rules=[]`) reported:
- `near_duplicate_rate_001`: `100%` (`1.0000`)
- `effective_covariance_rank`: `1.42` (`1.4239`)
- `mode_collapse_risk`: `high`
- `sequence_acf1_mean` (Close): `0.9978`
- `tstr_close_rmse`: `0.01910` (vs `TRTR = 0.01439`)

Root-cause investigation across metric code (`timegan/acl_tsg/training_diagnostics.py`, `backend/app/evaluator.py`), preprocessing/inverse transforms (`timegan/acl_tsg/return_preprocessing.py`), OHLCV repair (`timegan/acl_tsg/projection.py`), `StageDiversityObserver` stage snapshots (`probe_ep5_h4_bs32_s42`), 4 matched factorial runs (`ep1_h4`, `ep1_h8`, `ep5_h4`, `ep5_h8`), and Phase 2–4.7 artifacts established:

1. **Metric & Pipeline Integrity Confirmed (No Metric Bug):** `near_duplicate_rate_001` (`<= 0.01` training-SD RMS distance over 35D standardized transitions) and `_effective_rank` are mathematically accurate. `job_2c6734ee9b81` genuinely suffered severe variance contraction (`total_variance = 0.000173` vs `17.8921` real test, `mean pairwise_rms = 0.00269` vs `0.9644`, `top1_eigenvalue_share = 90.94%`).
2. **Primary Cause of `100%` Near-Duplicates — `epochs=1, hidden_dim=4` Undertraining:** At `1` epoch (81 batches), `Embedder/Recovery` barely moves (`10.0468 -> 9.8470`). Training the same setup at `epochs=5, hidden_dim=8` drops `near_duplicate_rate_001` from **`100.0%` -> `0.0%`**, restores `pairwise_rms` (`0.00269 -> 1.10688`), reduces `return_mean_w1` by **`79.6%`** (`0.05506 -> 0.01124`), and recovers rank **`4.0928`** (matching Phase 2).
3. **Secondary Structural Limitation — Rank & Temporal Persistence Plateau:** Even with `0%` near-duplicates at `epochs=5, hidden_dim=8`, covariance rank plateaus near `4.1` (vs `19.94` real test) and Close `ACF(1)` stays near `0.74` (vs `-0.0033` real test), consistent with Phase 4.2–4.6 findings on `TimeGAN`'s marginal two-moment loss (`g_loss_v`) and G/S/R rank contraction.
4. **Cleared Non-Causes:** Chronological splitting, training-only `StandardScaler`, `expm1(Log_Volume)` clamping (`0 / 4,368` rows clamped across inspected runs), and `repair_ohlcv` projection (`rank 4.1052 -> 4.0928`, fixing `654` built-in violations) do **not** cause collapse. Furthermore, raw `level_mean_w1` (`~1.56M`) is `99.98%` dominated by share Volume (`7.8M`) rather than Close dollar W1 (`755.25`).

---

## 2. What Was Fixed (Stage D2)

Only verified application, default-configuration, and diagnostic-clarity defects were changed (full details in [ACL-TSG_STAGE_D2_IMPLEMENTATION_REPORT.md](file:///C:/Users/balaj/ACL-TSG/ACL-TSG_STAGE_D2_IMPLEMENTATION_REPORT.md)):

| Area | Change | Files |
|---|---|---|
| Generator Default & Undertraining Guard | Changed UI default `#gen-epochs` from `1` to `5` (paired with `hidden_dim=8`) with clear CPU timing & smoke-test guidance; preserved `epochs=1` API support while emitting explicit `epochs < 5` warnings in `job_runner.py` and `evaluator.py`. | [index.html](file:///C:/Users/balaj/ACL-TSG/frontend/index.html), [job_runner.py](file:///C:/Users/balaj/ACL-TSG/backend/app/job_runner.py), [evaluator.py](file:///C:/Users/balaj/ACL-TSG/backend/app/evaluator.py) |
| Collapse Type Classification | Added `collapse_type` (`amplitude_collapse`, `low_rank_structural`, `severe_constant_collapse`, `moderate_diversity_deficit`, `low_risk`, `unavailable`), `total_variance`, and `top1_eigenvalue_share` to `_assess_mode_collapse`, plus Generator/Analytics UI display. | [evaluator.py](file:///C:/Users/balaj/ACL-TSG/backend/app/evaluator.py), [script.js](file:///C:/Users/balaj/ACL-TSG/frontend/script.js) |
| Scale Separation & Clamping Audit | Exposed `close_level_w1`, `inverse_volume_zero_or_negative_count`, and `diagnostic_notes` in evaluation outputs and UI so share-Volume units no longer obscure dollar-level fidelity. | [evaluator.py](file:///C:/Users/balaj/ACL-TSG/backend/app/evaluator.py), [script.js](file:///C:/Users/balaj/ACL-TSG/frontend/script.js) |
| Regression Tests | Added 4 unit/API tests covering collapse classification, scale diagnostics, end-to-end API propagation, and preserved `ACLTSGConfig` research defaults. | [test_stage_d_diagnostics.py](file:///C:/Users/balaj/ACL-TSG/backend/tests/test_stage_d_diagnostics.py) |

---

## 3. Experimental Validation & Baseline vs. ACL Results (Stage D3)

Under identical `stock_data.csv`, `seq_len=8`, `epochs=5`, `hidden_dim=8`, `batch_size=32`, `seed=42`, training-only `StandardScaler`, and linear Recovery:

### Before-and-After Configuration Impact (`ep1_h4` vs `ep5_h8`, Repaired Baseline)
| Metric | `ep1_h4` (`job_2c6734ee9b81`) | `ep5_h8` (Stage D Recommended Default) | Change |
|---|---:|---:|---|
| `near_duplicate_rate_001` | `100.0%` (`1.0000`) | **`0.0%`** (`0.0000`) | `-100.0 pp` |
| `effective_covariance_rank` *(Real Test=19.94)* | `1.4239` | **`4.0928`** | `+2.6689` (`2.87x`) |
| `pairwise_rms` *(Real Test=0.9644)* | `0.00269` | **`1.10688`** | Fixed amplitude collapse |
| `return_mean_w1` | `0.05506` | **`0.01124`** | `-79.6%` |
| `sequence_acf1_mean` *(Real Test=-0.0033)* | `0.9978` | **`0.7396`** | `-0.2582` |

### Matched Baseline vs. ACL Soft-Rule Experiments
1. **`d3_ep5_h8_soft_vol` (`volume >= 2,000,000`, `weights=[0.0, 0.1]`, CPU `73.06s`):**
   - Validation selected **`0.1`** (`7` metrics improved, `3` slightly worsened, `3` unchanged vs Baseline repaired):
   - Pre-repair built-in OHLCV violations: `654 -> 648` (`0` post-repair); soft volume violations: `109 (2.50%) -> 107 (2.45%)`; `effective_rank`: `4.0928 -> 4.1130`; `tstr_close_rmse`: `0.02173 -> 0.02169`; `Close ACF(1)`: `0.73958 -> 0.73710`; `return_mean_w1`: `0.01124 -> 0.01134`; `volatility_w1`: `0.00134 -> 0.00136`. Effects are modest (`~0.1%–1.0%`).
2. **`d3_ep5_h8_soft_close` (`close >= 400.0`, `weights=[0.0, 0.5]`, CPU `65.74s`):**
   - `85.42%` (`3,731 / 4,368`) of rows violated `close >= 400.0` (training close anchors average `~283` USD). Candidate `w=0.5` increased `moment_discrepancy` (`0.7213` vs `0.7180`), so validation-only selection honestly rejected `0.5` (`selected_weight = 0.0`), restoring exact baseline parity (`13/13` unchanged).
3. **Adaptive Weighting Decision:** Left **unimplemented**, as controlled experiments showed feasibility bound penalties cannot supervise cross-feature/temporal covariance rank (`~4.1` ceiling) and stronger weights risk degrading statistical moment fidelity on infeasible/strict rules.

---

## 4. Verification Summary & Remaining Limitations

- **Tests Passed After Final Code Edits:**
  - `node --check frontend/script.js`: **exit `0`**.
  - `pytest -v backend/tests`: **`39 passed`** (`1` FastAPI/OpenTelemetry deprecation warning, `46.07s`, `0` failed, `0` skipped).
  - `pytest -v` inside `timegan/`: **`86 passed, 3 subtests passed`** (`10.08s`, `0` failed, `0` skipped).
  - Live isolated browser verification (`http://127.0.0.1:8789/`, cleaned up afterward): **`0` console errors**, **`0` failed HTTP requests**, `#gen-epochs = "5"` / `#gen-hidden-dim = "8"` verified, `10` Chart.js canvases rendered, and `390 x 844` mobile layout showed zero page-level horizontal scroll.
- **Unmodified Preservation Verified:** `git diff timegan` empty; `storage/acl_tsg.db` row counts unchanged (`datasets=1, rules=0, conflict_scans=3, generation_jobs=2, experiment_history=2`).
- **Known Limitations & Deferred Scope:**
  1. Structural rank plateau (`~4.1` vs `19.94` real test) and elevated `ACF(1)` (`~0.74`) under `TimeGAN` on 5–10 epochs remain open research problems outside Stage D's model-preservation boundary.
  2. Pre-existing `stage_c.v1` cached evaluation JSON files display `Unavailable` for new Stage D keys (`collapse_type`, `close_level_w1`) until re-run, preserving backward compatibility without fabricating values.
  3. Live browser check inspected legacy `stage_c.v1` records and new UI defaults rather than running a fresh in-browser training job; new Stage D evaluator keys (`collapse_type`, `close_level_w1`, `diagnostic_notes`) were verified end-to-end through `TestClient` integration tests.
