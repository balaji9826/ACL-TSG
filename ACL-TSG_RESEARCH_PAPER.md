# ACL-TSG: Constraint-Aware, Conflict-Checked, and Logic-Guided Synthetic Financial Time-Series Generation

**Draft Research Paper (IEEE Structure)**
**Repository:** https://github.com/balaji9826/ACL-TSG

---

## Abstract

Synthetic financial time-series generation frequently produces Open-High-Low-Close-Volume (OHLCV) trajectories that violate domain invariants (`Low <= Open, Close <= High`, strictly positive prices, and nonnegative volume) or user-specified analytical constraints, while neural sequence generators remain susceptible to temporal collapse and covariance rank contraction. We present and empirically evaluate **ACL-TSG**, a constraint-aware, conflict-checked, and logic-guided extension of PyTorch 2 TimeGAN. ACL-TSG integrates conservative interval-propagation conflict analysis, leak-free chronological log-return preprocessing, a fixed-weight differentiable $C^1$ smooth-hinge logical penalty selected strictly on validation data, and an exact rowwise 15-partition Euclidean projection (`repair_ohlcv`), exposed through a reproducible FastAPI and SQLite analytics application. Across five matched random seeds (`17, 42, 73, 101, 202`) on a 3,685-row daily GOOG OHLCV dataset under fixed CPU budgets (`epochs=5`, `hidden_dim=8`, `sequence_length=8`), ACL-TSG reduces soft volume violations pre- and post-repair in all four seeds where positive penalty weight was selected (`77.40 -> 74.60` mean violations; paired exploratory Wilcoxon `p = 0.125`) and lowers raw pre-repair built-in OHLCV violations (`407.0 -> 402.0`), while deterministic `repair_ohlcv` eliminates 100% of built-in OHLCV violations (`0.00 ± 0.00`) for both baseline and ACL-TSG. However, validation selected zero logical weight in `1/5` multi-seed runs and `5/6` robustness perturbations, and paired differences show **no confirmed advantage** in marginal return Wasserstein-1 (`0.01913` vs. `0.01913`), effective covariance rank (`3.99` vs. `3.99` compared against `19.94` real test rank), close lag-1 autocorrelation error (`0.781` vs. `0.782`), or downstream `TSTR` predictive RMSE (`0.02293` vs. `0.02293`), at `~6.9%` per-fit runtime overhead. These negative and neutral findings establish realistic boundaries for fixed-weight logical guidance on small-capacity CPU TimeGAN models.

## Keywords
Synthetic financial time series, OHLCV constraints, TimeGAN, conflict detection, deterministic projection, smooth hinge penalty, mode collapse diagnostics.

---

## I. Introduction

Deep generative models have gained traction for synthesizing realistic financial market trajectories to support stress testing, algorithm development, and data augmentation. Time-series Generative Adversarial Networks (TimeGAN) [1] combine an autoencoder embedding space, supervised one-step latent dynamics, adversarial sequence discrimination, and two-moment distribution matching. Yet unconstrained neural generators operate without explicit awareness of basic market microstructure rules—such as `Low <= Open <= High`, `Low <= Close <= High`, strictly positive asset prices, nonnegative trading volume, or practitioner floor/ceiling bounds—and suffer severe diversity contraction when trained under limited computational budgets.

Crucially, adding symbolic constraints naively introduces two engineering and methodological pitfalls: (1) contradictory user constraints (`UNSAT`) or unrecognized operators (`UNKNOWN`) can silently fail or conflict with built-in OHLC relations, and (2) hard post-hoc clamping alone can mask underlying generator pathologies without clarifying whether neural outputs capture multivariate temporal structure.

In this work, we document the implementation and rigorous Stage E multi-seed validation of **ACL-TSG**. Rather than claiming state-of-the-art fidelity gains, we isolate and evaluate each component—conservative conflict detection, return-feature scaling, fixed-weight differentiable logical penalties, deterministic Euclidean repair, and collapse-type diagnostics—under controlled paired experiments on CPU hardware.

---

## II. Literature Review and Related Work

**TimeGAN Framework:** Yoon et al. [1] introduced TimeGAN, pairing an embedding/recovery autoencoder with a supervised recurrent generator trained jointly against an adversarial latent discriminator (`g_loss_u`, `g_loss_u_e`), a supervised stepwise loss (`g_loss_s`), and two-moment matching (`g_loss_v`). The PyTorch 2 adaptation by `haufjan` [2] preserves this three-phase optimization structure and serves as the baseline backbone of our codebase (`timegan/timegan.py`), matching upstream notebook references on daily GOOG `stock_data.csv` [3] (`discriminative score 0.1589`, `predictive score 0.03996`).

**Public Benchmark Datasets:** Standard tabular time-series benchmarks pair Yoon et al.'s daily GOOG OHLCV stock series [3] with UCI's Appliances Energy Prediction telemetry [4]. As verified in our dataset schema audit (`Section VII`), only `stock_data.csv` exhibits financial OHLCV domain structure; `energy_data.csv` is non-financial environmental telemetry and is therefore explicitly excluded from OHLCV evaluation.

**Interactive Analytics:** Local interactive chart rendering uses the vendored Chart.js v4.4.2 library [5], enabling offline client-side inspection of evaluation distributions, PCA/t-SNE embeddings, and cross-run comparisons.

---

## III. Research Gap

Existing TimeGAN adaptations [1, 2] lack: (a) a pre-training rule-consistency checker separating hard contradictions from soft analytical tradeoffs and unsupported operators; (b) leak-free chronological return preprocessing paired with an exact, globally optimal rowwise OHLC Euclidean projection; (c) mechanistic separation between *undertraining amplitude collapse* and *structural low-rank covariance contraction*; and (d) candid multi-seed paired evaluations reporting both when differentiable logical penalties help rule compliance and when validation rejects weighting or statistical quality remains bounded.

---

## IV. Problem Formulation

Let $X = \{(O_t, H_t, L_t, C_t, V_t)\}_{t=1}^N$ denote a multivariate financial OHLCV time series sliced chronologically into training ($70\%$), validation ($15\%$), and held-out test ($15\%$) splits. Every valid OHLCV bar must satisfy the domain bounds $O_t, H_t, L_t, C_t \ge \text{price\_floor} > 0$, $V_t \ge 0$, and the five built-in ordering inequalities:
$$L_t \le O_t,\quad L_t \le C_t,\quad L_t \le H_t,\quad O_t \le H_t,\quad C_t \le H_t.$$
Given an additional set of user-defined scalar hard or soft constraints $\mathcal{R}$, the research problem asks: *Can pre-training conflict checking, fixed-weight differentiable logical penalties on standardized return transitions, and deterministic rowwise L2 projection improve constraint compliance without degrading marginal fidelity, temporal dynamics, sequence diversity, or downstream predictive utility?*

---

## V. Proposed Methodology

1. **Conservative Interval Conflict Detection (`conflicts.py`):** Scalar `ge`, `le`, and inclusive `between` bounds over `{open, high, low, close, volume}` are propagated across the acyclic OHLC partial order for $2|\mathcal{R}_{\text{order}}| + 2$ fixed-point steps. Hard contradictions yield `UNSAT` (blocking training), unsupported features/operators yield `UNKNOWN`, and feasible sets yield `SAT`.
2. **Return Preprocessing (`return_preprocessing.py`):** Price levels are converted to step log-returns $r_{t,f} = \log(P_{t,f}/C_{t-1})$ and $\log(1+V_t)$, standardized strictly using training-split statistics (`StandardScaler`), and reconstructed sequentially during inference using `sample_initial_closes` drawn exclusively from training `Close` prices. `TimeGAN` uses a linear Recovery activation (`recovery_output_activation="linear"`).
3. **Fixed-Weight Differentiable Smooth-Hinge Loss (`logical_loss.py`):** During joint generator updates with candidate weight $\lambda \ge 0$, `OHLCVLogicalLoss` evaluates the $C^1$ smooth hinge $\psi_\tau(v)$ ($\tau = 0.1$) over normalized OHLC order violations, price-floor breaches in compounded log-price space, negative `log1p(Volume)`, and enabled soft scalar rules. Weight selection compares discrete candidates $\lambda \in \{0.0, 0.1\}$ strictly on `validation_windows` (`held_out_test` remains untouched). Adaptive multiplier scheduling is **not** implemented.
4. **Deterministic 15-Partition OHLC Projection (`projection.py`):** Any infeasible row $(O,H,L,C)$ is projected onto the exact global minimum in $\ell_2^2$ distance by evaluating all $B_4 = 15$ equality-block set partitions, clamping block means at `price_floor`, and selecting the lowest-cost feasible partition, followed by independent $V \leftarrow \max(V, 0)$.

---

## VI. System Architecture

ACL-TSG wraps the core ML package (`timegan/acl_tsg/`) inside a modular FastAPI service (`backend/app/main.py`) backed by SQLite v2 (`backend/app/db.py`), thread-pooled CSV ingestion (`csv_processor.py`), a single-worker cooperatively cancellable CPU runner (`job_runner.py`), an out-of-sample research evaluator (`evaluator.py`), and a vanilla HTML/CSS/JS frontend (`frontend/`) bundled with Chart.js v4.4.2 [5]. Stage D extended diagnostics to classify collapse regimes (`amplitude_collapse` vs. `low_rank_structural` vs. `severe_constant_collapse`), isolate price-level W1 (`close_level_w1`) from share-volume scaling, and recommend `epochs=5, hidden_dim=8` to prevent 1-epoch undertraining collapse.

---

## VII. Experimental Setup

- **Hardware & Software:** Windows 10 (`12` CPU cores, CPU-only execution, `torch_num_threads=1`), Python `3.11.9`, PyTorch `2.9.1+cpu`, NumPy `2.3.5`, Pandas `2.3.3`, SciPy `1.17.1`, scikit-learn `1.7.2`.
- **Dataset Scope & Limitation:** Evaluated on the single locally available financial OHLCV file `stock_data.csv` [3] (`3,685` rows; `2,579` training, `553` validation, `553` held-out test; `no` date column). Because `energy_data.csv` [4] lacks OHLCV columns (`Missing required OHLCV column(s): open, high, low, close, volume`), cross-market financial generalization across multiple tickers/asset classes remains untested.
- **Matched Multi-Seed Protocol (Stage E2, `N = 5` Seeds):** Seeds `[17, 42, 73, 101, 202]`, GRU (`hidden_dim=8`, `num_layers=2`, `epochs=5`, `batch_size=32`, `sequence_length=8`), soft constraint `volume >= 2,000,000` (`weight=1.0`), pairing `Baseline (w=0.0)` vs. `ACL-TSG (w in {0.0, 0.1})` inside identical per-seed RNG streams (`_SeedContext`), yielding `546` test-sized sequences (`4,368` rows) per candidate per seed.
- **Robustness Matrix (Stage E5, `seed=42`):** Perturbed sequence lengths (`seq_len = 12, 16`), chronological market regimes (`rows 0..1500` early ~$208 Close vs. `rows 2185..3685` late ~$765 Close), and soft rule thresholds (`volume >= 5M` at `w=(0,0.1)`, `close >= 400` at `w=(0,0.5)`).

---

## VIII. Results

### A. Multi-Seed Paired Evaluation (`N = 5` Seeds, Repaired Outputs Unless Noted)

| Domain | Metric | Baseline (Mean ± SD) | ACL-TSG (Mean ± SD) | Real Test / TRTR | Mean Delta |
|---|---|---:|---:|---:|---:|
| **Compliance** | Raw Built-in OHLCV Viol. | `407.00 ± 311.41` | `402.00 ± 306.30` | `0` | `-5.00` |
| **Compliance** | Repaired Built-in Viol. | `0.00 ± 0.00` | `0.00 ± 0.00` | `0` | `0.00` |
| **Compliance** | Soft Vol Viol. (`< 2M`) | `77.40 ± 57.83` | `74.60 ± 55.98` | — | `-2.80` |
| **Fidelity** | Return Mean W1 | `0.01913 ± 0.00511` | `0.01913 ± 0.00508` | `0.0000` | `-0.000003` |
| **Fidelity** | Close Log-Return W1 | `0.00685 ± 0.00061` | `0.00686 ± 0.00060` | `0.0000` | `+0.000008` |
| **Fidelity** | Close Price Level W1 (`$`) | `756.78 ± 8.04` | `756.78 ± 8.08` | `0.00` | `-0.007` |
| **Fidelity** | Return Correlation MAE | `0.51008 ± 0.03958` | `0.50991 ± 0.03969` | `0.0000` | `-0.00017` |
| **Temporal** | Rolling Volatility W1 | `0.00184 ± 0.00095` | `0.00185 ± 0.00093` | `0.0000` | `+0.000009` |
| **Temporal** | Close `ACF(1)` Abs Err | `0.78171 ± 0.06227` | `0.78127 ± 0.06293` | `\|-0.0033\|` | `-0.00044` |
| **Diversity** | Effective Covariance Rank | `3.9877 ± 0.7997` | `3.9910 ± 0.8053` | `19.9368` | `+0.0032` |
| **Diversity** | Top-1 Eigenvalue Share | `0.4825 ± 0.1021` | `0.4824 ± 0.1027` | `0.0911` | `-0.00017` |
| **Diversity** | Near-Duplicate `@0.01` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000` | `0.0000` |
| **Utility** | `TSTR` Close RMSE | `0.02293 ± 0.00469` | `0.02293 ± 0.00471` | `0.01439` *(TRTR)* | `-0.000001` |
| **Efficiency** | Single Model Train (s) | `35.91 ± 1.06 s` | `38.39 ± 1.62 s` | — | `+2.48 s (+6.9%)` |

![Stage E2 Fidelity and Diversity](docs/figures/fig1_multiseed_fidelity_diversity.png)
*Figure 1. Per-seed paired comparison (`N = 5` seeds on `stock_data.csv`) showing (a) mean return Wasserstein-1 distance (unitless return SD space), (b) effective sequence covariance rank against the held-out real test rank reference (`19.94`), and (c) cross-feature return correlation MAE.*

![Stage E2 Rule Compliance](docs/figures/fig2_rule_compliance_raw_vs_repaired.png)
*Figure 2. Constraint compliance across seeds `17, 42, 73, 101, 202` comparing (a) built-in OHLCV violations before vs. after `repair_ohlcv` (count across `4,368` rows) and (b) user soft volume `< 2M` rule violations (`4/4` active `w=0.1` seeds improved).*

![Stage E2 TSTR Utility and Runtime](docs/figures/fig3_utility_and_runtime.png)
*Figure 3. (a) Per-seed downstream Close-return Ridge `TSTR` RMSE vs. real-data `TRTR` benchmark (`0.01439`) and (b) mean ± SD CPU wall time (seconds, 1 thread) for Baseline (`35.9 s`), ACL (`38.4 s`), full paired pipeline (`80.9 s`), and evaluation (`15.6 s`).*

### B. Robustness Probes (Stage E5, `seed = 42`)

Validation selected `w = 0.1` only for `seq_len = 16` (reducing soft volume `< 2M` violations `84 -> 79`, rank `5.5409 -> 5.5567` vs. real `40.56`) and rejected positive logical weights (`selected_w = 0.0`) on `seq_len = 12` (`2,647` raw built-in violations repaired to `0`), `early_1500` (`rank=1.60`), `late_1500` (`rank=1.49`), `threshold_vol_5m`, and `threshold_close_400`. On `threshold_vol_5m`, raw share-scale `mean_soft_rule_violation` (`~399k`) outweighed a small moment-discrepancy gain (`0.7171` vs. `0.7180`), triggering `w = 0.0` selection.

![Stage E5 Robustness Sensitivity](docs/figures/fig4_e5_robustness_sensitivity.png)
*Figure 4. Stage E5 robustness probes (`seed = 42`) across sequence lengths (`8, 12, 16`), market regimes (`early_1500` vs. `late_1500`), and rule thresholds (`vol >= 5M`, `close >= 400`), displaying (a) effective covariance rank vs. real test and (b) `TSTR` Close-return RMSE vs. `TRTR`.*

---

## IX. Statistical Analysis

One matched `(Baseline, ACL-TSG)` seed run forms `1` independent pair (`N = 5`; individual rows are never treated as independent). Shapiro-Wilk normality tests did not reject normality on any non-zero difference (`p >= 0.0660`). However, because `N = 5` with `1` tie (`seed = 17` -> `w = 0.0`) yields a minimum possible two-sided exact Wilcoxon signed-rank *p*-value of `0.125 > 0.05` (`0.0625` without ties), **all inferential tests are strictly exploratory and none establish statistical significance**:
- **Soft Volume Violations (`< 2M`):** Mean paired delta `-2.80 ± 2.28`, 95% *t*-CI `[-5.63, +0.03]`, exploratory *t*-p `= 0.0516`, Wilcoxon `p = 0.1250` (`4` improved, `0` worsened, `1` tie).
- **Return Correlation MAE:** Mean paired delta `-0.000172 ± 0.000133` (`-0.034%`), 95% *t*-CI `[-0.000336, -0.000007]`, exploratory parametric `t_p = 0.0444`, exact Wilcoxon `p = 0.1250` (effect is `~230x` smaller than inter-seed SD `0.0396`).
- **Fidelity (`return_mean_w1`), Rank (`effective_covariance_rank`), `ACF(1)`, and `TSTR`:** All exploratory *t*-test (`p = 0.523–0.931`) and Wilcoxon (`p = 0.875–1.000`) tests support the null hypothesis of zero meaningful difference at `lambda = 0.1`.

---

## X. Discussion

Our Stage D and E results isolate two critical lessons for logic-guided synthetic financial time-series systems. First, **deterministic post-generation repair (`repair_ohlcv`) is the decisive mechanism for built-in OHLCV feasibility**, fixing `100%` of built-in violations across all seeds (`407` mean raw violations -> `0`) with negligible rank impact (`<= 0.3%` at `seq_len=8`) while helping Baseline and ACL-TSG identically. Second, **small-weight differentiable soft guidance (`w=0.1`) consistently trims target soft violations (`4/4` active seeds) without harming marginal distributions, but cannot cure TimeGAN's upstream rank contraction (`~3.99` vs. `19.94` real) or lag-1 return smoothness (`0.78` vs. `-0.0033` real)**, confirming our earlier mechanistic Phase 4.2–4.7 findings.

---

## XI. Limitations

1. **Single Financial Dataset:** Validated solely on historical GOOG `stock_data.csv` [3] (lacking calendar date columns); cross-asset generalization is unverified.
2. **Low Power & Frequent Zero-Weight Selection:** `N = 5` pairs provide exploratory power only; validation frequently selected `w = 0.0`, largely due to unscaled share-unit violation terms inside `_validation_candidate_score`.
3. **Conservative Rule Subset:** Conflict checking covers scalar `ge`, `le`, and `between` bounds on OHLCV fields only (not general SMT), and no adaptive multiplier update exists.
4. **CPU Training Scale:** Experiments ran at `epochs=5, hidden_dim=8`; GPU-scale training (`50–200` epochs) remains untested.

---

## XII. Conclusion

ACL-TSG delivers a verified, reproducible pipeline and web workbench combining interval conflict analysis, leak-free return preprocessing, validation-gated fixed-weight logical guidance, and exact 15-partition OHLCV projection. Empirical evidence across five paired seeds establishes `100%` deterministic OHLCV feasibility post-repair and modest pre-repair soft-rule gains at `~6.9%` per-fit runtime cost, while candidly demonstrating **zero confirmed fidelity, covariance rank (`~3.99` vs. `19.94` real), or `TSTR` utility improvement** over baseline TimeGAN.

---

## XIII. Future Work

Future engineering iterations should normalize soft-rule validation scores relative to standardized feature scales, test covariance-preserving / spectral diversity losses alongside larger GPU training budgets, and benchmark across multi-asset equity, FX, and intraday OHLCV datasets.

---

## References

[1] J. Yoon, D. Jarrett, and M. van der Schaar, "Time-series Generative Adversarial Networks," *Advances in Neural Information Processing Systems (NeurIPS)*, 2019. Original codebase: https://github.com/jsyoon0823/TimeGAN.git

[2] `haufjan`, PyTorch 2 TimeGAN adaptation (MIT License), repository file: `timegan/LICENSE`.

[3] Historical GOOG daily OHLCV benchmark dataset (`timegan/data/stock_data.csv`), Yahoo Finance reference via TimeGAN benchmark: https://finance.yahoo.com/quote/GOOG/history?p=GOOG

[4] UCI Machine Learning Repository, "Appliances Energy Prediction" dataset (`timegan/data/energy_data.csv` — schema-excluded telemetry reference): http://archive.ics.uci.edu/ml/datasets/Appliances+energy+prediction

[5] Chart.js v4.4.2 (`frontend/vendor/chart.umd.min.js`, MIT License): `frontend/vendor/LICENSE.chartjs.txt`.
