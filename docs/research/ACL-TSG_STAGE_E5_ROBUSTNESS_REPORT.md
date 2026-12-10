# ACL-TSG Stage E5 — Robustness and Generalization Report

**Date:** 2026-12-09
**Output Directory:** `timegan/results/stage_e_validation/e5_robustness/`
**Reference Configuration:** Matched Baseline (`w=0.0`) vs. ACL-TSG (`w in {0.0, 0.1}` or `{0.0, 0.5}`), `seed=42`, `epochs=5`, `hidden_dim=8`, `num_layers=2`, `batch_size=32`, `GRU`, linear Recovery, `torch_num_threads=1`.

---

## 1. Tested Generalization Matrix (`6` Controlled Runs + `1` Schema Exclusion Check)

| Scenario | Manipulation | `sel_w` | Raw -> Repaired Built-in (Base / ACL) | Soft Rule Viol (Base -> ACL) | Eff. Rank (`Real Test`) Base / ACL | Close ACF(1) (`Real`) Base / ACL | TSTR Close (`TRTR`) Base / ACL | Wall (s) |
|---|---|---|---|---:|---|---|---|---:|
| Baseline E2 Ref (`seq=8`) | Full (`3,685`), `vol >= 2M`, `w=(0,0.1)` | `0.1` | `654->0` / `648->0` | `109 -> 107` | `4.0928 / 4.1130` (`19.94`) | `0.7396 / 0.7371` (`-0.003`) | `0.02173 / 0.02169` (`0.01439`) | `77.18` |
| `e5_seq_len_12` | `sequence_length = 12`, `vol >= 2M` | `0.0` | `2647->0` / `2647->0` | `0 -> 0` | `3.3469 / 3.3469` (`30.45`) | `0.9284 / 0.9284` (`-0.004`) | `0.02585 / 0.02585` (`0.01443`) | `111.85` |
| `e5_seq_len_16` | `sequence_length = 16`, `vol >= 2M` | `0.1` | `43->0` / `43->0` | `84 -> 79` | `5.5409 / 5.5567` (`40.56`) | `0.8839 / 0.8832` (`-0.005`) | `0.02472 / 0.02466` (`0.01447`) | `134.77` |
| `e5_regime_early_1500` | Rows `0..1500` (`Close ~$208, Vol<2M 0.07%`) | `0.0` | `0->0` / `0->0` | `0 -> 0` | `1.5981 / 1.5981` (`17.96`) | `0.9633 / 0.9633` (`+0.002`) | `0.03704 / 0.03704` (`0.01632`) | `34.16` |
| `e5_regime_late_1500` | Rows `2185..3685` (`Close ~$765, Vol<2M 62.9%`) | `0.0` | `0->0` / `0->0` | `842 -> 842` | `1.4889 / 1.4889` (`17.73`) | `0.9673 / 0.9673` (`-0.030`) | `0.03064 / 0.03064` (`0.01658`) | `33.83` |
| `e5_threshold_vol_5m` | Full (`3,685`), `vol >= 5M`, `w=(0,0.1)` | `0.0` | `654->0` / `654->0` | `1085 -> 1085` | `4.0928 / 4.0928` (`19.94`) | `0.7396 / 0.7396` (`-0.003`) | `0.02173 / 0.02173` (`0.01439`) | `84.63` |
| `e5_threshold_close_400` | Full (`3,685`), `close >= 400`, `w=(0,0.5)` | `0.0` | `654->0` / `654->0` | `3731 -> 3731` | `4.0928 / 4.0928` (`19.94`) | `0.7396 / 0.7396` (`-0.003`) | `0.02173 / 0.02173` (`0.01439`) | `83.29` |

*(Across all 6 runs, `near_duplicate_rate_001` remained `0.0000` (`0.0%`).)*

---

## 2. Key Robustness Findings

1. **Sequence Length Sensitivity (`seq_len = 8, 12, 16`):**
   - `seq_len = 16` activated `w = 0.1`, lowering soft volume violations from `84 -> 79` (`-6.0%`), slightly nudging rank (`5.5409 -> 5.5567`), and maintaining `0.0%` near-duplicates.
   - `seq_len = 12` triggered high pre-repair OHLCV violations (`2,647` raw violations fixed cleanly to `0` by `repair_ohlcv`), while `w=0.0` beat `w=0.1` on validation (`0.66309` vs `0.66698`), reverting cleanly to baseline parity.
   - Across `seq_len = 8 -> 12 -> 16`, real test rank grows proportionally (`19.94 -> 30.45 -> 40.56`), whereas TimeGAN's captured effective rank stays compressed (`~3.3–5.6`, `~11%–21%` of real rank) and `ACF(1)` stays elevated (`0.74–0.93`).
2. **Market Regime & Sample-Size Sensitivity (`early_1500` vs. `late_1500`):**
   - Halving the training split to `1,050` rows reduces joint gradient steps per 5 epochs (`32` batches/epoch vs `80`), dropping effective rank to `1.598` (early) and `1.489` (late) and raising `TSTR Close RMSE` (`0.0370` and `0.0306` vs `0.0217` on full series). Both sub-regimes exhibit `0` near-duplicates and `0` built-in OHLCV violations.
   - On `regime_late_1500` (`Volume < 2M` occurs in `62.93%` of real rows), `842` generated rows violated `volume >= 2M`, and `w=0.1` did not lower validation's raw unscaled `mean_soft_rule_violation` (`235,802` vs `234,514`), causing `sel_w = 0.0`.
3. **Rule Threshold Sensitivity & Validation-Score Observation (`vol >= 5M`, `close >= 400`):**
   - For `threshold_close_400`, `85.42%` (`3,731 / 4,368`) of rows violated `close >= 400` due to early training close anchoring (`~283` USD), and `w=0.5` degraded `moment_discrepancy` (`0.7213` vs `0.7180`), so validation correctly rejected `w=0.5`.
   - For `threshold_vol_5m`, candidate `w=0.1` actually slightly reduced validation `moment_discrepancy` (`0.71706` vs `0.71796`), yet raw share-scale `mean_soft_rule_violation` (`399,516` vs `398,809`) outweighed it inside `validation_score`, selecting `w=0.0`.
4. **Raw vs. Repaired Stability:** Across all `6` robustness runs (including `2,647` raw violations in `seq_len=12`), `repair_ohlcv` removed `100%` of built-in OHLCV violations (`0` post-repair) while keeping `effective_covariance_rank` within `<= 1.3%` (`3.3027 -> 3.3469`, `5.5408 -> 5.5409`, `4.1052 -> 4.0928`).
5. **Non-OHLCV Dataset Schema Check (`energy_data.csv`):**
   - `timegan/data/energy_data.csv` (`19,735` rows, `28` columns, SHA-256 `d369bdd8dbe70742...`) was cleanly rejected by `analyze_ohlcv_dataframe` (`ValueError: Missing required OHLCV column(s): open, high, low, close, volume.`).

---

## 3. Validated vs. Untested Generalization Scope

- **Validated:** Multi-seed variability (`N=5`), sequence lengths `8 / 12 / 16`, early vs late price/volume regimes within `stock_data.csv`, soft constraint thresholds (`vol >= 2M`, `vol >= 5M`, `close >= 400`), raw-vs-repaired invariance, and non-OHLCV schema rejection (`energy_data.csv`).
- **Untested (Requires Additional External Data / GPU Budget):** Multi-asset equity/FX/crypto OHLCV datasets beyond `stock_data.csv`, higher epoch budgets (`50–200` epochs), intraday frequencies, and multi-seed replications (`N >= 3`) inside each E5 perturbation cell.
