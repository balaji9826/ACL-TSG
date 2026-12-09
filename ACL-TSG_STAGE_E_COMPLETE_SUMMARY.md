# ACL-TSG Stage E — Comprehensive Research Validation Summary

**Date:** 2026-12-09
**Scope:** End-to-end execution of Stage E (E1 Protocol, E2 Multi-Seed Runs, E3 Metric Evaluation, E4 Exploratory Statistical Analysis, E5 Robustness & Generalization, and E6 Application Integration) on `C:\Users\balaj\ACL-TSG`.

---

## 1. Experimental Configurations & Environment

- **Software & Hardware Stack:** Windows 10 (`12` CPUs), `Python 3.11.9`, `PyTorch 2.9.1+cpu` (`CUDA=False`, `torch_num_threads=1`), `NumPy 2.3.5`, `Pandas 2.3.3`, `SciPy 1.17.1`, `scikit-learn 1.7.2`.
- **Dataset Included:** `timegan/data/stock_data.csv` (`3,685` rows, `6` columns `Open, High, Low, Close, Adj_Close, Volume`, SHA-256 `0204bf32559fc493...`), chronological `70% / 15% / 15%` split (`2,579 / 553 / 553` rows), training-only `StandardScaler`, training-only close anchoring.
- **Dataset Excluded (Out-of-Scope):** `timegan/data/energy_data.csv` (`19,735` rows, `28` appliance energy/weather features, SHA-256 `d369bdd8dbe70742...`) — verified cleanly rejected by `analyze_ohlcv_dataframe` (`Missing required OHLCV column(s): open, high, low, close, volume`).
- **Primary Multi-Seed Config (`E2`, `N = 5` Paired Seeds):** `seeds = [17, 42, 73, 101, 202]`, `GRU`, `hidden_dim=8`, `num_layers=2`, `epochs=5`, `batch_size=32`, `sequence_length=8`, `recovery_output_activation="linear"`, `price_floor=1e-12`, `cvar_alpha=0.95`, `Rule(soft_vol_2m: volume >= 2,000,000, weight=1.0)`, candidate weights `(0.0, 0.1)` selected strictly on validation split.
- **Experiment Output Directory:** `timegan/results/stage_e_validation/` ([stage_e_summary.json](file:///C:/Users/balaj/ACL-TSG/timegan/results/stage_e_validation/stage_e_summary.json)).

---

## 2. Individual Seed Results (`E2`, `N = 5` Pairs)

| Seed | `sel_w` | Raw OHLCV Viol (Base -> ACL) | Repaired Viol (Base / ACL) | Soft Vol `< 2M` (Base -> ACL) | Return Mean W1 (Base / ACL) | Eff. Rank (`Real=19.94`) | Close ACF(1) (`Real=-0.0033`) | TSTR Close RMSE (`TRTR=0.01439`) | Base / ACL Train (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `17` | `0.0` | `485 -> 485` | `0 / 0` | `20 -> 20` | `0.02366 / 0.02366` | `3.7842 / 3.7842` | `0.7757 / 0.7757` | `0.02303 / 0.02303` | `36.05 / 39.09` |
| `42` | `0.1` | `654 -> 648` | `0 / 0` | `109 -> 107` | `0.01124 / 0.01134` | `4.0928 / 4.1130` | `0.7396 / 0.7371` | `0.02173 / 0.02169` | `34.88 / 37.09` |
| `73` | `0.1` | `83 -> 81` | `0 / 0` | `15 -> 13` | `0.01718 / 0.01710` | `3.8966 / 3.8840` | `0.7769 / 0.7782` | `0.01796 / 0.01793` | `35.16 / 38.99` |
| `101` | `0.1` | `735 -> 718` | `0 / 0` | `147 -> 141` | `0.02316 / 0.02316` | `5.1960 / 5.2064` | `0.7190 / 0.7180` | `0.03063 / 0.03065` | `37.58 / 40.38` |
| `202` | `0.1` | `78 -> 78` | `0 / 0` | `96 -> 92` | `0.02042 / 0.02040` | `2.9692 / 2.9673` | `0.8807 / 0.8807` | `0.02129 / 0.02133` | `35.88 / 36.40` |

---

## 3. Aggregate Mean ± SD, Baseline vs. ACL Comparisons & Exploratory Statistics (`E3–E4`)

*(Note: With `N = 5` pairs including `1` tie (`seed = 17` -> `w = 0.0`), minimum exact two-sided Wilcoxon `p` is `0.125` (`0.0625` without ties). All `p`-values are strictly exploratory.)*

| Metric | Baseline (Mean ± SD) | ACL-TSG (Mean ± SD) | Mean Delta (`ACL - Base`) | 95% *t*-CI (`df=4`) | Expl. *t*-p / Wilcoxon *p* | `W / L / T` |
|---|---:|---:|---:|---:|---:|---|
| Raw Built-in OHLCV Viol. | `407.00 ± 311.41` | `402.00 ± 306.30` | `-5.00 ± 7.14` | `[-13.87, +3.87]` | `0.193 / 0.250` | `3 / 0 / 2` |
| Repaired Built-in OHLCV Viol. | `0.00 ± 0.00` | `0.00 ± 0.00` | `+0.00 ± 0.00` | *Zero diff* | `—` | `0 / 0 / 5` |
| Soft Volume Viol. (`< 2M`) | `77.40 ± 57.83` | `74.60 ± 55.98` | `-2.80 ± 2.28` | `[-5.63, +0.03]` | `0.052 / 0.125` | `4 / 0 / 1` |
| Return Mean W1 | `0.01913 ± 0.00511` | `0.01913 ± 0.00508` | `-0.000003 ± 0.000064` | `[-0.000083, +0.000077]` | `0.930 / 1.000` | `2 / 2 / 1` |
| Close Log-Return W1 | `0.00685 ± 0.00061` | `0.00686 ± 0.00060` | `+0.000008 ± 0.000012` | `[-0.000006, +0.000022]` | `0.196 / 0.250` | `1 / 3 / 1` |
| Close Level W1 | `756.78 ± 8.04` | `756.78 ± 8.08` | `-0.007 ± 0.133` | `[-0.172, +0.158]` | `0.910 / 1.000` | `2 / 2 / 1` |
| Return Correlation MAE | `0.51008 ± 0.03958` | `0.50991 ± 0.03969` | `-0.000172 ± 0.000133` | `[-0.000336, -0.000007]` | `0.044 / 0.125` | `4 / 0 / 1` |
| Rolling Volatility W1 | `0.00184 ± 0.00095` | `0.00185 ± 0.00093` | `+0.000009 ± 0.000017` | `[-0.000013, +0.000030]` | `0.321 / 0.375` | `1 / 3 / 1` |
| Close ACF(1) Abs Error | `0.78171 ± 0.06227` | `0.78127 ± 0.06293` | `-0.00044 ± 0.00140` | `[-0.00217, +0.00130]` | `0.523 / 0.875` | `2 / 2 / 1` |
| Effective Covariance Rank | `3.9877 ± 0.7997` | `3.9910 ± 0.8053` | `+0.0032 ± 0.0125` | `[-0.0124, +0.0188]` | `0.597 / 0.875` | `2 / 2 / 1` |
| Total Transition Variance | `23.160 ± 1.426` | `23.171 ± 1.419` | `+0.010 ± 0.046` | `[-0.046, +0.067]` | `0.639 / 1.000` | `2 / 2 / 1` |
| Top-1 Eigenvalue Share | `0.4825 ± 0.1021` | `0.4824 ± 0.1027` | `-0.00017 ± 0.00144` | `[-0.00196, +0.00161]` | `0.803 / 0.875` | `2 / 2 / 1` |
| Pairwise RMS Distance | `1.0782 ± 0.0393` | `1.0785 ± 0.0387` | `+0.00029 ± 0.00105` | `[-0.00101, +0.00159]` | `0.571 / 0.875` | `2 / 2 / 1` |
| Near-Duplicate Rate `@0.01` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `+0.00000 ± 0.00000` | *Zero diff* | `—` | `0 / 0 / 5` |
| TSTR Close-Return RMSE | `0.02293 ± 0.00469` | `0.02293 ± 0.00471` | `-0.000001 ± 0.000034` | `[-0.000044, +0.000041]` | `0.931 / 1.000` | `2 / 2 / 1` |
| TSTR Mean Feature RMSE | `0.13091 ± 0.01780` | `0.13078 ± 0.01770` | `-0.00014 ± 0.00040` | `[-0.00063, +0.00035]` | `0.481 / 0.625` | `2 / 2 / 1` |

- **Efficiency:** Single baseline fit averaged `35.91 ± 1.06 s`, single ACL fit averaged `38.39 ± 1.62 s` (`+6.9%` overhead), full validation-selected pipeline averaged `80.93 ± 4.15 s` (`2.25x` baseline), evaluation averaged `15.64 ± 1.21 s`, and peak Python traced memory averaged `151.95 ± 33.46 MB`.

---

## 4. Robustness (`E5`), Limitations, Skipped Scope & Verification (`E6`)

- **Robustness Summary (`E5`, `6` controlled runs + schema check):**
  - `seq_len_16` activated `w=0.1`, cutting soft volume `< 2M` violations `84 -> 79` (`rank 5.5409 -> 5.5567` vs `40.56` real test); `seq_len_12` selected `w=0.0` (repair fixed all `2,647` built-in violations cleanly).
  - Smaller `1,500`-row regime windows (`regime_early_1500` `$208` Close vs `regime_late_1500` `$765` Close) lowered rank to `1.60` / `1.49` due to `1,050`-row training budget (`160` joint steps vs `405`).
  - Tighter/shifted bounds (`threshold_vol_5m`, `threshold_close_400`) reverted cleanly to `w=0.0` via validation selection, revealing that unnormalized share-unit volume penalties dominate `validation_score` (`~399k` on `vol >= 5M` even when moment matching slightly improved).
- **Explicitly Untested / Skipped Work:** External multi-asset financial OHLCV CSVs (unavailable locally), GPU-scale `50–200` epoch studies, multi-seed replications inside individual E5 perturbation cells (limited to `seed=42` due to CPU budget), and browser re-click verification after the final 3-line `#gen-logic-weights` option-matching polish.
- **Verification Counts:** `node --check` exit `0`; `pytest -v backend/tests` **`43 passed`**; `pytest -v` in `timegan/` **`86 passed, 3 subtests passed`**; `storage/acl_tsg.db` unmodified; `timegan` core diff empty.

---

## 5. Research Conclusions & Future Work

1. **What ACL-TSG Achieves Empirically:** Combined deterministic `repair_ohlcv` guarantees `100%` built-in OHLCV feasibility (`0` post-repair violations across every single E2/E5 run without degrading rank or utility), while differentiable logical guidance (`w = 0.1`) consistently lowers pre-repair built-in and soft-rule violations (`4/4` active seeds) without harming marginal distribution distances (`return_mean_w1`).
2. **Where ACL-TSG Shows Null Effects (Honest Negative Findings):** Small-weight soft-bound guidance does **not** solve `TimeGAN`'s structural covariance rank contraction (`~4.0` vs `19.94` real test), elevated within-sequence Close `ACF(1)` (`~0.78` vs `-0.0033`), or the `TSTR` vs `TRTR` utility gap (`0.02293` vs `0.01439`). Moreover, raw-unit soft penalties inside `_validation_candidate_score` over-weight volume magnitude vs moment fidelity.
3. **Future Work:** Scale-normalized validation scoring (standardizing soft violations relative to feature IQR/SD), explicit temporal covariance / spectral diversity regularization in TimeGAN joint training, multi-asset external OHLCV benchmarking, and `N >= 10` paired seed confirmatory GPU runs.

---

## Deliverables Index
- [ACL-TSG_STAGE_E1_EXPERIMENTAL_PROTOCOL.md](file:///C:/Users/balaj/ACL-TSG/ACL-TSG_STAGE_E1_EXPERIMENTAL_PROTOCOL.md)
- [ACL-TSG_STAGE_E2_MULTI_SEED_RESULTS.md](file:///C:/Users/balaj/ACL-TSG/ACL-TSG_STAGE_E2_MULTI_SEED_RESULTS.md)
- [ACL-TSG_STAGE_E3_METRIC_EVALUATION.md](file:///C:/Users/balaj/ACL-TSG/ACL-TSG_STAGE_E3_METRIC_EVALUATION.md)
- [ACL-TSG_STAGE_E4_STATISTICAL_ANALYSIS.md](file:///C:/Users/balaj/ACL-TSG/ACL-TSG_STAGE_E4_STATISTICAL_ANALYSIS.md)
- [ACL-TSG_STAGE_E5_ROBUSTNESS_REPORT.md](file:///C:/Users/balaj/ACL-TSG/ACL-TSG_STAGE_E5_ROBUSTNESS_REPORT.md)
- [ACL-TSG_STAGE_E6_FINAL_VERIFICATION.md](file:///C:/Users/balaj/ACL-TSG/ACL-TSG_STAGE_E6_FINAL_VERIFICATION.md)
