# ACL-TSG Stage E2 — Multi-Seed Controlled Experiment Results

**Date:** 2026-12-09
**Output Directory:** `timegan/results/stage_e_validation/e2_multiseed/`
**Matched Configuration:** `stock_data.csv` (`3,685` rows, SHA-256 `0204bf32559fc493...`), chronological `70% / 15% / 15%` split (`2,579 / 553 / 553` rows), training-only `StandardScaler`, `GRU`, `hidden_dim=8`, `num_layers=2`, `epochs=5`, `batch_size=32`, `sequence_length=8`, `recovery_output_activation="linear"`, `torch_num_threads=1`, `device="cpu"`, `Rule(soft_vol_2m: volume >= 2,000,000, weight=1.0)`, candidate weights `(0.0, 0.1)`.
**Seeds (`N = 5`):** `17, 42, 73, 101, 202`

---

## 1. Validation Candidate Selection Outcome

Under identical per-seed RNG streams (`_SeedContext`), ACL-TSG selects between `w = 0.0` (Baseline) and `w = 0.1` strictly on the chronological validation split (`held_out_test` never inspected during training or selection):

- **`seed = 17`:** Selected **`w = 0.0`** (validation rejected `0.1`; ACL output reverted to exact Baseline parity).
- **`seed = 42`:** Selected **`w = 0.1`**.
- **`seed = 73`:** Selected **`w = 0.1`**.
- **`seed = 101`:** Selected **`w = 0.1`**.
- **`seed = 202`:** Selected **`w = 0.1`**.

**Selection Rate:** `4 / 5` (`80%`) seeds adopted `w = 0.1`; `1 / 5` (`20%`) preserved `w = 0.0`.

---

## 2. Individual Seed Results (Baseline Repaired vs. ACL-TSG Repaired, Plus Raw Violations)

| Seed | Sel `w` | Raw OHLCV Viol (Base -> ACL) | Repaired OHLCV Viol (Base / ACL) | Soft Vol `< 2M` Viol (Base -> ACL) | Return Mean W1 (Base / ACL) | Close Ret W1 (Base / ACL) | Close Lvl W1 (Base / ACL) | Corr MAE (Base / ACL) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `17` | `0.0` | `485 -> 485` | `0 / 0` | `20 -> 20` | `0.02366 / 0.02366` | `0.00754 / 0.00754` | `770.33 / 770.33` | `0.52761 / 0.52761` |
| `42` | `0.1` | `654 -> 648` | `0 / 0` | `109 -> 107` | `0.01124 / 0.01134` | `0.00711 / 0.00711` | `755.25 / 755.18` | `0.55663 / 0.55657` |
| `73` | `0.1` | `83 -> 81` | `0 / 0` | `15 -> 13` | `0.01718 / 0.01710` | `0.00703 / 0.00703` | `750.92 / 750.76` | `0.51890 / 0.51868` |
| `101` | `0.1` | `735 -> 718` | `0 / 0` | `147 -> 141` | `0.02316 / 0.02316` | `0.00669 / 0.00670` | `756.84 / 757.04` | `0.45062 / 0.45032` |
| `202` | `0.1` | `78 -> 78` | `0 / 0` | `96 -> 92` | `0.02042 / 0.02040` | `0.00590 / 0.00592` | `750.57 / 750.58` | `0.49665 / 0.49637` |

| Seed | Eff. Rank (`Real=19.9368`) | Total Var (Base / ACL) | Top-1 Eig Share | Pairwise RMS (`Real=0.9644`) | Near-Dup `@0.01` | Close ACF(1) (`Real=-0.0033`) | TSTR Close RMSE (`TRTR=0.01439`) | Base / ACL Train (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `17` | `3.7842 / 3.7842` | `24.840 / 24.840` | `0.4773 / 0.4773` | `1.1218 / 1.1218` | `0.0% / 0.0%` | `0.7757 / 0.7757` | `0.02303 / 0.02303` | `36.05 / 39.09` |
| `42` | `4.0928 / 4.1130` | `24.061 / 24.062` | `0.4390 / 0.4367` | `1.1069 / 1.1072` | `0.0% / 0.0%` | `0.7396 / 0.7371` | `0.02173 / 0.02169` | `34.88 / 37.09` |
| `73` | `3.8966 / 3.8840` | `23.285 / 23.255` | `0.5077 / 0.5093` | `1.0864 / 1.0856` | `0.0% / 0.0%` | `0.7769 / 0.7782` | `0.01796 / 0.01793` | `35.16 / 38.99` |
| `101` | `5.1960 / 5.2064` | `21.163 / 21.155` | `0.3550 / 0.3546` | `1.0464 / 1.0463` | `0.0% / 0.0%` | `0.7190 / 0.7180` | `0.03063 / 0.03065` | `37.58 / 40.38` |
| `202` | `2.9692 / 2.9673` | `22.452 / 22.541` | `0.6338 / 0.6340` | `1.0295 / 1.0315` | `0.0% / 0.0%` | `0.8807 / 0.8807` | `0.02129 / 0.02133` | `35.88 / 36.40` |

---

## 3. Group Mean & Standard Deviation Summary (`N = 5` Seeds)

| Metric | Baseline (Mean ± SD) | ACL-TSG (Mean ± SD) | Real Test / TRTR Ref |
|---|---:|---:|---:|
| Raw Built-in OHLCV Violations | `407.00 ± 311.41` | `402.00 ± 306.30` | `0` |
| Repaired Built-in OHLCV Violations | `0.00 ± 0.00` | `0.00 ± 0.00` | `0` |
| Soft Volume Violations (`volume >= 2M`) | `77.40 ± 57.83` | `74.60 ± 55.98` | — |
| Return Mean W1 Distance | `0.01913 ± 0.00511` | `0.01913 ± 0.00508` | `0.0000` |
| Close Log-Return W1 Distance | `0.00685 ± 0.00061` | `0.00686 ± 0.00060` | `0.0000` |
| Close Price Level W1 Distance | `756.78 ± 8.04` | `756.78 ± 8.08` | `0.00` |
| Return Correlation MAE | `0.51008 ± 0.03958` | `0.50991 ± 0.03969` | `0.0000` |
| Rolling Volatility W1 Distance | `0.00184 ± 0.00095` | `0.00185 ± 0.00093` | `0.0000` |
| Sequence Close ACF(1) Abs Error | `0.78171 ± 0.06227` | `0.78127 ± 0.06293` | `|ACF1 - (-0.0033)|` |
| Effective Covariance Rank | `3.9877 ± 0.7997` | `3.9910 ± 0.8053` | `19.9368` |
| Total Transition Variance | `23.160 ± 1.426` | `23.171 ± 1.419` | `17.8921` |
| Top-1 Covariance Eigenvalue Share | `0.4825 ± 0.1021` | `0.4824 ± 0.1027` | `0.0911` |
| Mean Pairwise RMS Distance | `1.0782 ± 0.0393` | `1.0785 ± 0.0387` | `0.9644` |
| Near-Duplicate Rate `@0.01` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000` |
| TSTR Close-Return RMSE | `0.02293 ± 0.00469` | `0.02293 ± 0.00471` | `0.01439` *(TRTR)* |
| TSTR Mean Feature RMSE | `0.13091 ± 0.01780` | `0.13078 ± 0.01770` | — |
