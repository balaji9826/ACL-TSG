# ACL-TSG Stage D3 — Controlled Baseline vs. ACL Experiment Report

**Date:** 2026-12-09
**Protocol:** Isolated CPU experiments under identical dataset (`stock_data.csv`, `3,685` rows), chronological split (`70%/15%/15%`, training-only `StandardScaler`), `sequence_length=8`, `epochs=5`, `hidden_dim=8`, `batch_size=32`, `seed=42`, linear Recovery, and identical Stage C `EvaluationConfig`. All artifacts stored in scratch only; `timegan/` and `storage/acl_tsg.db` untouched.

---

## 1. Experiment Matrix (2 Matched Controlled Runs)

| Run ID | Configured Soft Rule | Candidate Weights | Selected Weight (Validation-Only) | Total Wall Time (CPU) |
|---|---|---|---|---:|
| `d3_ep5_h8_soft_vol` | `volume >= 2,000,000` (`weight=1.0`, `tol=0.0`) | `[0.0, 0.1]` | **`0.1`** | `73.06s` |
| `d3_ep5_h8_soft_close` | `close >= 400.0` (`weight=1.0`, `tol=0.0`) | `[0.0, 0.5]` | **`0.0`** *(rejected `0.5`)* | `65.74s` |

---

## 2. Quantitative Results

### Experiment 1: `d3_ep5_h8_soft_vol` (`weights = [0.0, 0.1]`, selected `0.1`)
Validation score favored `0.1` (`soft_rule_validation` mean raw volume deficit dropped cleanly; during training, epoch-5 logical components were `order=0.00117`, `soft_rule:soft_vol_2m=0.00317`, `total=0.00434`, weighted term `0.00043` vs `loss_g=46.583`).

| Metric | Baseline (`w=0.0`, Repaired) | ACL (`w=0.1`, Repaired) | Delta (ACL - Base) | Outcome |
|---|---:|---:|---:|---|
| Built-in OHLCV Violations *(Raw pre-repair)* | 654 | 648 | -6 | Improved |
| Built-in OHLCV Violations *(Post-repair)* | 0 | 0 | 0 | Unchanged |
| Soft Volume Violations (`volume >= 2M`) | 109 (2.50%) | 107 (2.45%) | -2 | Improved |
| Return Mean Wasserstein-1 Distance | 0.01124 | 0.01134 | +0.00009 | Slightly Worsened |
| Close Return Wasserstein-1 Distance | 0.00711 | 0.00711 | -0.000006 | Marginally Improved |
| Rolling Volatility Wasserstein-1 Distance | 0.00134 | 0.00136 | +0.00003 | Slightly Worsened |
| Return Correlation Matrix MAE | 0.55663 | 0.55657 | -0.00006 | Marginally Improved |
| TSTR Close-Return RMSE *(TRTR=0.01439)* | 0.02173 | 0.02169 | -0.00003 | Marginally Improved |
| Effective Covariance Rank *(Real Test=19.94)* | 4.0928 | 4.1130 | +0.0203 | Marginally Improved |
| Mean Pairwise RMS Distance *(Real Test=0.9644)* | 1.10688 | 1.10724 | +0.00036 | Marginally Improved |
| Near-Duplicate Rate `@0.01` | 0.0000 | 0.0000 | 0.0000 | Unchanged |
| Within-Sequence Close ACF(1) *(Real Test=-0.0033)* | 0.73958 | 0.73710 | -0.00248 | Slightly Closer to Real |

Overall repaired comparison counts: **`improved: 7, worsened: 3, unchanged: 3, unavailable: 0`**. Effects at `w=0.1` are real but small (`~0.1%–1.0%`), consistent with `0.1 * total_logical_loss` accounting for `< 0.001%` of `loss_g`.

### Experiment 2: `d3_ep5_h8_soft_close` (`weights = [0.0, 0.5]`, selected `0.0`)
Because training anchors average `~283` USD, `85.42%` (`3,731 / 4,368`) of generated rows violated `close >= 400.0` (mean violation `135.25` USD). During candidate `w=0.5` joint training, epoch-5 logical loss reached `total = 0.44163` (`soft_rules = 0.44046`, weighted contribution `~0.221` vs `loss_g = 46.698`), slightly increasing built-in raw violations (`653` vs `654` on baseline, `moment_discrepancy = 0.7213` vs `0.7180`). Validation-only selection honestly rejected `w=0.5` and selected **`0.0`**, restoring exact baseline parity (`improved: 0, worsened: 0, unchanged: 13`).

---

## 3. Adaptive Weighting Assessment (Not Implemented — Evidence Decision)

Stage D3 evaluated whether introducing adaptive logical-loss multiplier scheduling is empirically justified right now:
- **Conclusion:** **Not justified for mode collapse or structural rank contraction.**
  1. `100%` near-duplicate collapse on `job_2c6734ee9b81` was driven by `epochs=1, hidden_dim=4` undertraining and resolved completely (`100% -> 0%`) under `epochs=5, hidden_dim=8`.
  2. Active soft-rule weights (`0.1`–`0.5`) target differentiable bound/order penalties, whose penalty term drops to `0` once inside feasible bounds and does not supervise multi-step or cross-feature covariance rank (`~4.09 -> 4.11`).
  3. On conflicting/high-violation soft bounds (`close >= 400`), stronger weighting slightly degrades validation moment matching (`w=0.5` rejected by validation). Increasing feasibility multipliers automatically via adaptive scheduling without an explicit statistical diversity/covariance regularizer cannot fix `TimeGAN`'s rank `4.1` ceiling and would risk harming statistical fidelity.
- Consequently, per the Stage D mandate against unvalidated claims, adaptive multiplier scheduling was **explicitly left unimplemented**.
