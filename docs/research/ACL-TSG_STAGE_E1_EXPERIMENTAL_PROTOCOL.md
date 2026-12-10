# ACL-TSG Stage E1 — Formal Experimental Protocol

**Date:** 2026-12-09
**Project:** Adaptive Conflict-Aware Logic-Guided Time-Series Generator (ACL-TSG)
**Execution Environment:** Windows 10 (`12` CPU cores, `PyTorch 2.9.1+cpu`, `CUDA=False`, `Python 3.11.9`, `NumPy 2.3.5`, `Pandas 2.3.3`, `SciPy 1.17.1`, `scikit-learn 1.7.2`, `torch_num_threads=1`)
**Output Directory:** `timegan/results/stage_e_validation/` (strictly isolated from historical Phase 2–4.7 folders and `storage/acl_tsg.db`)

---

## 1. Research Questions

- **RQ1 (Fidelity & Temporal Structure):** Under matched preprocessing, network architecture, and CPU training budget, does ACL-TSG improve or degrade marginal return/price Wasserstein-1 distances, cross-feature correlation preservation, rolling volatility distance, and within-sequence lag-1 autocorrelation relative to baseline `TimeGAN`?
- **RQ2 (Diversity & Mode Collapse Resistance):** Does ACL-TSG improve effective covariance rank, covariance eigenvalue spread, pairwise/nearest-neighbor RMS distances, near-duplicate rate (`<= 0.01` SD), or per-feature standardized variance relative to baseline `TimeGAN`?
- **RQ3 (Rule Compliance Before & After Repair):** Does training with differentiable logical soft-rule penalties reduce raw built-in OHLCV violations and soft-rule violations prior to deterministic `repair_ohlcv`, and do repaired outputs achieve zero built-in violations?
- **RQ4 (Downstream Utility vs. Real Benchmark):** Does ACL-TSG improve Train-on-Synthetic-Test-on-Real (TSTR) one-step return/OHLCV prediction RMSE relative to baseline `TimeGAN`, and how do both compare against the Train-on-Real-Test-on-Real (TRTR) upper benchmark?
- **RQ5 (Efficiency & Robustness):** What is the training/generation runtime and memory overhead of ACL-TSG candidate selection, and how do results vary across random seeds, sequence lengths, market regimes, and constraint thresholds?

---

## 2. Formal Hypotheses

- **H1 (Marginal & Temporal Fidelity — Two-Sided):** Under small-weight differentiable soft-rule training (`lambda = 0.1`), ACL-TSG achieves near-equivalent marginal and temporal fidelity compared to baseline `TimeGAN` (`lambda = 0.0`), unless conflicting soft bounds dominate the generator objective.
- **H2 (Diversity & Structural Rank — Two-Sided / Negative-Result Guard):** Soft bound/order penalties alone do not enforce full multi-step or cross-feature covariance matching and therefore will not materially eliminate `TimeGAN`'s structural rank contraction.
- **H3 (Pre-Repair Soft-Rule Compliance — Directional):** On feasible-in-distribution soft constraints (`volume >= 2,000,000`), ACL-TSG lowers mean normalized soft-rule violation frequency/magnitude relative to `lambda = 0.0`, while `repair_ohlcv` eliminates remaining built-in OHLCV constraint violations (`High >= max(O,C)`, `Low <= min(O,C)`, positive prices, nonnegative volume) for both models.
- **H4 (Validation Gate Protection):** On regime-mismatched soft constraints (`close >= 400.0` vs early training close anchors averaging `~283` USD), validation-only candidate selection rejects destabilizing weights (`lambda = 0.5`) when validation moment discrepancy degrades, preserving baseline parity.

---

## 3. Variables

### Independent Variables
1. **Model Configuration:** Baseline `TimeGAN` (`logical_loss_weight = 0.0`) vs. ACL-TSG (`logical_loss_weights = (0.0, 0.1)` with validation-only selection, or `(0.0, 0.5)` for infeasible-threshold robustness).
2. **Random Seed (`E2`):** `seeds = [17, 42, 73, 101, 202]` (`N = 5` matched pairs).
3. **Sequence Length (`E5`):** `8` (primary), `12`, `16`.
4. **Market Period / Regime (`E5`):** Full series (`3,685` rows), Early regime (`rows 0..1500`), Late regime (`rows 2185..3685`).
5. **Constraint Threshold (`E5`):** `volume >= 2,000,000` (primary), `volume >= 5,000,000` (tighter), `close >= 400.0` (regime-shifted).

### Dependent Variables (Grouped by Stage E3 Domains)
- **Fidelity:** `return_mean_w1`, `close_log_return_w1`, `close_level_w1`, `return_correlation_mae`, `rolling_volatility_w1`, `sequence_acf1_abs_error` (`|synth_ACF1 - real_test_ACF1|`).
- **Diversity:** `effective_covariance_rank`, `total_variance`, `top1_eigenvalue_share`, `mean_pairwise_rms_distance`, `mean_nearest_neighbor_rms_distance`, `near_duplicate_rate_001`, per-feature standardized transition variance.
- **Rule Compliance:** Raw built-in OHLCV violations, Repaired built-in OHLCV violations, Soft-rule violations before & after repair, Unsupported rules status.
- **Downstream Utility:** `tstr_close_rmse`, `tstr_mean_rmse`, paired gap vs `trtr_close_rmse`.
- **Efficiency:** `baseline_training_seconds`, `acl_total_training_seconds`, `generation_seconds`, `evaluation_seconds`, peak traced Python allocation (`MB`), peak process RSS (`MB`).

---

## 4. Dataset Inclusion Criteria & Single-Dataset Limitation

- **Inclusion Criteria:** Numeric tabular daily/intraday financial bars containing all required OHLCV fields (`Open`, `High`, `Low`, `Close`, `Volume`), finite numeric values, strictly positive prices (`> price_floor`), nonnegative volume, and `>= 1,000` rows to permit chronological `70% / 15% / 15%` train/validation/test splits without singleton training batches (`batch_size=32`).
- **Available Workspace Datasets:**
  1. `timegan/data/stock_data.csv` (**INCLUDED**, `3,685` rows, `6` columns `['Open', 'High', 'Low', 'Close', 'Adj_Close', 'Volume']`, SHA-256 `0204bf32559fc493...`, Close `$49.68–$1,268.33`, Volume `7,900–82,768,100`).
  2. `timegan/data/energy_data.csv` (**EXCLUDED — Schema Out-of-Scope**, `19,735` rows, `28` columns `['Appliances', 'lights', 'T1', ...]`, SHA-256 `d369bdd8dbe70742...`): UCI household appliance energy/weather telemetry without OHLCV structure.
- **Identified Limitation:** Only **one** real financial OHLCV dataset exists locally (`stock_data.csv`), which exhibits strong non-stationary regime shift from early rows (`0..1500`: Close mean `$208.11`, `Volume < 2M = 0.07%`) to late rows (`2185..3685`: Close mean `$765.13`, `Volume < 2M = 62.93%`). External equity/FX/crypto tickers remain untested; additional compliant OHLCV CSVs can be evaluated identically using this protocol without fabricated benchmarks.

---

## 5. Fixed Splitting, Preprocessing, Architecture & Training Budget

All primary paired comparisons hold the following strictly identical across Baseline (`w=0.0`) and ACL (`w > 0.0`) inside a reset per-candidate `_SeedContext(seed, torch_num_threads=1)`:
- **Chronological Split:** `70%` Training (`2,579` rows -> `2,572` sequences of length `8`), `15%` Validation (`553` rows -> `546` sequences, used strictly for candidate selection), `15%` Held-out Test (`553` rows -> `546` sequences, untouched until final evaluation).
- **Preprocessing:** OHLCV -> 5 within-sequence return/change transitions (`Open/Close_prev`, `High/Open`, `Low/Open`, `Close/Close_prev`, `log1p(Volume) - log1p(Volume_prev)`), standardized via `StandardScaler` fit strictly on `train` split. Price reconstruction anchors sampled deterministically from training `Close` only.
- **Model Architecture & Budget (E2 Primary):** `TimeGAN(module_name="gru", input_features=5, hidden_dim=8, num_layers=2, epochs=5, batch_size=32, device="cpu", recovery_output_activation="linear")`, `sequence_length=8`, `price_floor=1e-12`, `cvar_alpha=0.95`.
  - *Note on `ACLTSGConfig` research defaults (`epochs=1, hidden_dim=4, batch_size=128`):* Preserved untouched in `timegan/acl_tsg/pipeline.py` for unit tests; Stage D1 proved `epochs=1, hidden_dim=4` causes 100% near-duplicate undertraining collapse, so Stage E validates the Stage D-recommended interactive/research budget (`epochs=5, hidden_dim=8, batch_size=32`).
- **Random Seeds (`E2`):** `seeds = [17, 42, 73, 101, 202]` (`N = 5` paired observations).

---

## 6. Statistical Analysis Methodology

1. **Unit of Independence:** One complete matched training+evaluation seed run (`Baseline vs ACL-TSG` under identical seed `s_i`) constitutes `1` paired observation (`N = 5`). Generated rows (`4,368` rows) or windows (`546` sequences) within a run are **never** treated as independent samples.
2. **Descriptive Summaries (Always Reported):** Per-seed values (`[17, 42, 73, 101, 202]`), group Mean ± Sample SD (`ddof=1`), Median, IQR, and paired differences `d_i = ACL_i - Baseline_i` (with Mean `d_bar`, SD `s_d`, and percentage change).
3. **Exploratory Inferential Tests (`N = 5`, Explicitly Labelled Exploratory):**
   - Check Shapiro-Wilk normality on `d_i` (`p >= 0.05` consistency check, noting low power at `N = 5`).
   - Compute two-sided paired Student's *t*-test (`df = 4`) and 95% *t*-interval (`mean(d) ± 2.776 * s_d / sqrt(5)`) **only when** paired differences have non-zero variance and Shapiro-Wilk does not reject normality (`p >= 0.05`).
   - Report two-sided Wilcoxon signed-rank `p`-value (`scipy.stats.wilcoxon` where non-zero `d_i` exist), explicitly noting that at `N = 5` the minimum achievable two-sided exact Wilcoxon *p*-value is `2 / 2^5 = 0.0625 > 0.05`, so **all Stage E inferential *p*-values are strictly exploratory, not confirmatory proof**.
