# ACL-TSG Stage E3 — Comprehensive Multi-Domain Metric Evaluation

**Date:** 2026-12-09
**Source Data:** `timegan/results/stage_e_validation/e2_multiseed_summary.json` (`N = 5` matched seeds `17, 42, 73, 101, 202`, `546` test sequences / `4,368` generated rows per candidate per seed).

---

## 1. Fidelity Evaluation

1. **Marginal Return & Price Distances (`W1`):**
   - Overall 5-feature return mean W1 is identical across models (`0.01913 ± 0.00511` Baseline vs `0.01913 ± 0.00508` ACL-TSG), as is `close_log_return` W1 (`0.00685` vs `0.00686`) and rolling volatility W1 (`0.00184` vs `0.00185`).
   - Raw `close_level_w1` averages `$756.78` on both models because leak-free `sample_initial_closes()` anchors trajectories strictly to training closes (`~283` USD) rather than the held-out test regime (`~1,000+` USD).
2. **Cross-Feature Correlation (`return_corr_mae`):**
   - Return correlation matrix MAE is high in both models (`0.51008 ± 0.03958` Baseline vs `0.50991 ± 0.03969` ACL-TSG), with ACL marginally lower in all `4/4` `w=0.1` seeds (`-0.000172` mean delta, `-0.034%`).
3. **Temporal Behaviour (`sequence_acf1_mean`):**
   - Real held-out test Close return lag-1 ACF is `-0.0033`. Both Baseline (`~0.7784` mean, `|err| = 0.78171 ± 0.06227`) and ACL-TSG (`|err| = 0.78127 ± 0.06293`) exhibit substantial positive lag-1 return autocorrelation, showing that soft volume bounds (`lambda = 0.1`) do not alter autoregressive smoothness.

---

## 2. Diversity & Mode-Collapse Evaluation

| Diversity Indicator | Real Test | Baseline Mean ± SD | ACL-TSG Mean ± SD | Finding |
|---|---:|---:|---:|---|
| Near-Duplicate Rate (`<= 0.01` SD) | `0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | Zero amplitude/duplicate collapse across all 5 seeds |
| Mean Pairwise RMS Distance | `0.9644` | `1.0782 ± 0.0393` | `1.0785 ± 0.0387` | Slightly wider global spread than real test (`+11.8%`) |
| Mean Nearest-Neighbor RMS (`seeds 17..202`) | `0.5084` | `0.2495` *(range `0.200–0.277`)* | `0.2496` *(range `0.200–0.278`)* | Tighter local clustering (`~0.25` vs `0.51` real test) |
| Total Standardized Transition Variance | `17.8921` | `23.160 ± 1.426` | `23.171 ± 1.419` | Full-to-higher overall variance (no amplitude collapse) |
| Effective Covariance Rank (`max 35`) | `19.9368` | `3.9877 ± 0.7997` | `3.9910 ± 0.8053` | **Structural low-rank contraction (`~4.0 / 19.9`) in both** |
| Top-1 Covariance Eigenvalue Share | `0.0911` | `0.4825 ± 0.1021` | `0.4824 ± 0.1027` | Single principal mode captures `~48%` of variance |

Per-feature log-return variance (across seeds `17–202`) stays consistent between Baseline and ACL-TSG:
- `open_log_return`: `6.8e-5 – 1.01e-4`
- `high_log_return`: `1.34e-4 – 2.81e-4`
- `low_log_return`: `1.26e-4 – 3.44e-4`
- `close_log_return`: `3.24e-4 – 3.95e-4`
- `volume_log_change`: `0.0431 – 0.0795`
- Inverse-volume non-positive clamping count: **`0 / 4,368` rows** across every seed (`0` masked clamping events). Mode-collapse diagnosis classifies all `5` seeds on both Baseline and ACL-TSG as `low_rank_structural` (rather than `amplitude_collapse`).

---

## 3. Rule Compliance (Raw vs. Repaired, Built-in vs. Soft)

1. **Built-in OHLCV Constraints (Pre-Repair vs. Post-Repair):**
   - Before `repair_ohlcv`: Baseline had `407.0 ± 311.4` built-in violations (`78–735` across seeds), while ACL-TSG had `402.0 ± 306.3` (`78–718`). Across all `3` high-violation seeds where `w=0.1` ran (`42, 73, 101`), ACL reduced raw violations (`654->648`, `83->81`, `735->718`).
   - After `repair_ohlcv`: Both Baseline and ACL-TSG achieved **`0 / 0` built-in OHLCV violations across all 5 seeds** (`100%` built-in feasibility; Baseline repaired `67–410` rows / `156–1,470` values; ACL repaired `66–401` rows / `156–1,436` values).
   - Effect of repair on statistical quality: Comparing `baseline_raw` vs `baseline_repaired`, repair changes `effective_covariance_rank` by `<= 0.0124` (`0.3%`, e.g., `4.1052 -> 4.0928` on seed `42`) and never degrades `tstr_close_rmse` systematically (`0.02381 -> 0.02173` on seed `42`).
2. **User-Defined Soft Rule (`volume >= 2,000,000`):**
   - Violations drop from Baseline `77.40 ± 57.83` (`1.77%` of `4,368` rows) to ACL-TSG `74.60 ± 55.98` (`1.71%`), improving in `4/4` seeds where `w=0.1` was active (`-2, -2, -6, -4` violations). Soft rules are **not** projected by `repair_ohlcv` (`soft_raw == soft_repaired` on every seed), preserving exact distinction between training-time soft guidance and OHLCV hard repair.
3. **Hard-Rule & Unsupported-Rule Integrity:** Verified in Stage A–D regression tests (`test_stage_a.py`, `test_stage_b.py`, `test_stage_d_diagnostics.py`); Stage E2 isolated soft-rule training runs contained zero unsupported operators.

---

## 4. Downstream Utility (TSTR vs. TRTR Benchmark)

- **Real-Data Upper Benchmark (`TRTR`, leak-free Ridge next-step close return):** `0.01439` RMSE.
- **Baseline TimeGAN `TSTR Close RMSE`:** `0.02293 ± 0.00469` (range `0.01796–0.03063`, `+59.3%` above TRTR).
- **ACL-TSG `TSTR Close RMSE`:** `0.02293 ± 0.00471` (range `0.01793–0.03065`, `+59.3%` above TRTR).
- **TSTR Mean Feature RMSE:** `0.13091 ± 0.01780` Baseline vs `0.13078 ± 0.01770` ACL-TSG (`-0.10%`). Neither model improves predictive utility reliably over the other at `lambda = 0.1`.

---

## 5. Computational Efficiency (`1` CPU Thread, Windows CPU PyTorch `2.9.1+cpu`)

| Resource Metric | Mean ± SD (`N = 5`) | Min | Max | Notes |
|---|---:|---:|---:|---|
| Baseline Training Time (`w=0.0`) | `35.91 ± 1.06 s` | `34.88 s` | `37.59 s` | `5` epochs across embedding + supervisor + joint |
| ACL Candidate Training Time (`w=0.1`) | `38.39 ± 1.62 s` | `36.40 s` | `40.38 s` | `+6.9%` overhead for differentiable decode & smooth-hinge grad |
| Total Paired ACL-TSG Pipeline Wall Time | `80.93 ± 4.15 s` | `77.18 s` | `86.55 s` | Trains `2` candidates (`0.0`, `0.1`) + validation selection + generation + repair |
| Full Stage C/D Evaluation Time | `15.64 ± 1.21 s` | `14.25 s` | `16.92 s` | Includes PCA, joint t-SNE (`500` iter), TSTR/TRTR Ridge, and ACF/rank |
| Peak Python Traced Memory (`tracemalloc`) | `151.95 ± 33.46 MB` | `136.98 MB` | `211.80 MB` | Light CPU footprint across full train + eval lifecycle |
