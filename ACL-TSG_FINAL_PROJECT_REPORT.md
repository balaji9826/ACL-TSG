# ACL-TSG: Constraint-Aware, Conflict-Aware, and Logic-Guided Synthetic Financial Time-Series Generator — Final Academic Project Report

---

## 1. Cover Page Information *(Placeholders)*

- **Institution / University:** `[INSTITUTION / UNIVERSITY NAME PLACEHOLDER]`
- **Department:** `[DEPARTMENT OF COMPUTER SCIENCE / AI & ML PLACEHOLDER]`
- **Project Title:** *ACL-TSG: Adaptive Conflict-Aware Logic-Guided Time-Series Generator for Financial OHLCV Data* *(Implemented as a Rule-Aware, Conflict-Checked, Fixed-Weight Logic-Guided Extension of TimeGAN with Deterministic OHLCV Repair)*
- **Submitted By:** `[STUDENT NAME PLACEHOLDER]` — USN: `[USN PLACEHOLDER]`
- **Team Members (if applicable):** `[TEAM MEMBER NAMES & USNs PLACEHOLDER]`
- **Project Guide:** `[GUIDE NAME & DESIGNATION PLACEHOLDER]`
- **Academic Year / Date:** `[ACADEMIC YEAR]` / `[SUBMISSION DATE PLACEHOLDER]`
- **Repository:** `https://github.com/balaji9826/ACL-TSG`

---

## 2. Certificate *(Placeholder)*

> **[CERTIFICATE PLACEHOLDER]**
>
> Certified that the project work entitled **"ACL-TSG: Constraint-Aware, Conflict-Aware, and Logic-Guided Time-Series Generator"** is a record of work carried out by `[STUDENT NAME PLACEHOLDER]` (`USN: [USN PLACEHOLDER]`) in partial fulfillment of `[DEGREE NAME]` during `[ACADEMIC YEAR]`.
>
> *Signature of Guide:* `[GUIDE SIGNATURE PLACEHOLDER]` (`[GUIDE NAME]`)
> *Signature of HOD:* `[HOD SIGNATURE PLACEHOLDER]` (`[HOD NAME]`)
> *Signature of Examiners:* `[EXAMINER 1 SIGNATURE]`, `[EXAMINER 2 SIGNATURE]`
> *Date:* `[DATE PLACEHOLDER]`

---

## 3. Declaration *(Placeholder)*

> **[DECLARATION PLACEHOLDER]**
>
> I/We `[STUDENT NAME(S) PLACEHOLDER]` (`USN: [USN PLACEHOLDER]`) hereby declare that this project report is based on implemented software, tests, and experimental evidence in the `ACL-TSG` repository, and all upstream baselines and datasets are appropriately cited. All signatures and institutional dates are placeholders pending formal academic submission.
>
> *Student Signature(s):* `[SIGNATURE PLACEHOLDER]`
> *Date:* `[DATE PLACEHOLDER]`

---

## 4. Acknowledgement *(Placeholder)*

> **[ACKNOWLEDGEMENT PLACEHOLDER]**
>
> I/We thank `[GUIDE NAME PLACEHOLDER]`, `[HEAD OF DEPARTMENT PLACEHOLDER]`, and `[INSTITUTION NAME PLACEHOLDER]` for academic guidance and support, as well as the open-source authors of TimeGAN [1], TimeGAN-PyTorch (`haufjan`) [2], and Chart.js [5].

---

## 5. Abstract

Synthetic financial time-series generation with deep recurrent GANs often breaks fundamental Open-High-Low-Close-Volume (OHLCV) domain relationships and suffers from diversity collapse under constrained training budgets. This project designs, implements, and empirically evaluates **ACL-TSG**, extending PyTorch 2 TimeGAN [1, 2] with rule validation, conservative interval-propagation conflict resolution, chronological return-feature preprocessing, a fixed-weight differentiable $C^1$ smooth-hinge logical loss, exact rowwise 15-partition Euclidean OHLCV repair (`repair_ohlcv`), multi-domain evaluation diagnostics, and a local FastAPI + SQLite + Chart.js web workbench. Multi-seed CPU validation (`N = 5` paired seeds: `17, 42, 73, 101, 202`) on daily GOOG `stock_data.csv` (`3,685` rows) shows deterministic repair achieves `0` built-in violations across all runs, while differentiable soft guidance (`lambda = 0.1`) trims soft volume violations on `4/4` active seeds (`77.40 -> 74.60` mean violations) at `~6.9%` per-fit runtime overhead. Crucially, honest statistical evaluation reveals **zero confirmed superiority** in marginal W1 fidelity (`0.01913` vs. `0.01913`), effective sequence covariance rank (`3.99` vs. `3.99` against `19.94` real test rank), close `ACF(1)`, or `TSTR` utility (`0.02293` vs. `0.02293`).

---

## 6. Table of Contents

1. Cover Page Information *(Placeholders)*
2. Certificate *(Placeholder)*
3. Declaration *(Placeholder)*
4. Acknowledgement *(Placeholder)*
5. Abstract
6. Table of Contents
7. List of Figures
8. List of Tables
9. Introduction
10. Literature Survey
11. Problem Statement and Objectives
12. System Requirements
13. System Design
14. Methodology
15. Implementation
16. Experimental Setup
17. Results and Discussion
18. Testing
19. Conclusion
20. Future Enhancements
21. References
22. Appendices

---

## 7. List of Figures

- **Figure 1:** [Stage E2 Multi-Seed Marginal Fidelity, Covariance Rank & Correlation Comparison (`fig1_multiseed_fidelity_diversity.png`)](docs/figures/fig1_multiseed_fidelity_diversity.png)
- **Figure 2:** [Stage E2 Raw vs. Repaired Built-in OHLCV & Soft-Rule Compliance (`fig2_rule_compliance_raw_vs_repaired.png`)](docs/figures/fig2_rule_compliance_raw_vs_repaired.png)
- **Figure 3:** [Stage E2 TSTR vs. TRTR Predictive Utility & CPU Runtime Breakdown (`fig3_utility_and_runtime.png`)](docs/figures/fig3_utility_and_runtime.png)
- **Figure 4:** [Stage E5 Robustness Across Sequence Lengths, Market Regimes & Rule Thresholds (`fig4_e5_robustness_sensitivity.png`)](docs/figures/fig4_e5_robustness_sensitivity.png)

---

## 8. List of Tables

- **Table 1:** Software & Hardware System Requirements
- **Table 2:** ACL-TSG Core Python Modules & Responsibilities
- **Table 3:** Stage E2 Multi-Seed Paired Summary (`Baseline` vs. `ACL-TSG`, Mean ± SD, `N = 5`)
- **Table 4:** Stage E5 Robustness Probes (`seed = 42`)
- **Table 5:** Final Automated Test Suite Summary (`129` unit/integration tests total)

---

## 9. Introduction

Financial machine learning applications often require realistic synthetic OHLCV time series when historical samples are sensitive, scarce, or restricted. Deep sequence GANs such as TimeGAN [1] learn temporal latent representations but ignore deterministic financial inequalities (`Low <= Open <= High`, `Low <= Close <= High`, `Close > 0`, `Volume >= 0`) and provide no workflow to verify whether user-defined rules contradict one another.

ACL-TSG addresses this engineering and research challenge cleanly across three integrated tiers: (1) an isolated `acl_tsg` symbolic-geometric rule, conflict, loss, and projection library; (2) a thread-safe FastAPI + SQLite v2 orchestration layer with leak-free out-of-sample evaluation; and (3) a single-page offline-capable analytics UI (`Chart.js v4.4.2`).

---

## 10. Literature Survey

1. **TimeGAN (Yoon, Jarrett, & van der Schaar, NeurIPS 2019) [1]:** Introduces an autoencoder (`Embedder` + `Recovery`), latent `Supervisor`, and adversarial `Generator`/`Discriminator` trained across reconstruction, supervised, and joint adversarial + two-moment objectives. Upstream stock benchmark reference achieves `0.1589` discriminative and `0.03996` predictive score (`timegan/README.md`).
2. **TimeGAN-PyTorch (`haufjan`) [2]:** Open-source MIT PyTorch 2 reimplementation preserving GRU/LSTM recurrent backbones, `10 * sqrt(MSE)` reconstruction scaling, `100 * g_loss_v` moment matching, and discriminator update gating (`d_loss > 0.15`).
3. **Benchmark Data Sources [3, 4]:** Daily historical GOOG OHLCV CSV (`stock_data.csv`, `3,685` rows) [3] provides the single financial benchmark in the repository; UCI Appliances Energy Prediction telemetry (`energy_data.csv`, `19,735` rows, `28` columns) [4] is non-OHLCV environmental sensor data and is excluded from financial validation.

---

## 11. Problem Statement and Objectives

- **Problem Statement:** Vanilla TimeGAN outputs violate OHLCV ordering/domain invariants (`14,196` violations in price-level Stage 1–9), suffer severe 1-epoch amplitude collapse (`100%` near-duplicates at `epochs=1, hidden_dim=4`), lack conflict detection for practitioner constraints, and conflate feasibility with statistical fidelity.
- **Objectives:**
  1. Detect conflicting or unsupported scalar rules (`SAT` / `UNSAT` / `UNKNOWN`) before GPU/CPU training.
  2. Preprocess data using chronological train-only `StandardScaler` on log-returns (`log(P_t/C_{t-1})`) and `log1p(Volume)`.
  3. Add opt-in fixed-weight differentiable $C^1$ smooth-hinge logical regularization with validation-only candidate selection.
  4. Guarantee 100% built-in OHLCV feasibility via exact 15-partition L2 Euclidean projection (`repair_ohlcv`).
  5. Deliver full-stack UI workflows, cooperative cancellation, reproducibility manifests, and honest Stage E multi-seed statistical validation.

---

## 12. System Requirements

| Component | Verified Specification |
|---|---|
| Operating System / CPU | Windows 10/11 (tested on 12-core x64 CPU, CUDA not required; `torch_num_threads=1`) |
| Python Runtime | Python `3.11.9` (`.venv-project`) |
| Core ML Libraries | `torch==2.9.1+cpu`, `numpy==2.3.5`, `pandas==2.3.3`, `scikit-learn==1.7.2`, `scipy==1.17.1`, `matplotlib==3.10.7`, `tqdm==4.67.1` |
| Web / API Stack | `fastapi==0.162.7`, `uvicorn==0.54.0`, `pydantic` (v2), `python-multipart==0.0.33`, `sqlite3` (stdlib) |
| Frontend Assets | Vanilla HTML5/CSS3/ES6 JS + local vendored `Chart.js v4.4.2` (MIT license), checked with Node.js |

---

## 13. System Design

ACL-TSG separates concerns cleanly across UI, REST API, SQLite v2 persistence (`storage/acl_tsg.db`), and stateless ML execution (`timegan/acl_tsg/`).

| Layer / Module | Key Responsibility |
|---|---|
| `backend/app/db.py` | 8-table schema (`datasets`, `dataset_metadata`, `rules`, `conflict_scans`, `generation_jobs`, `generation_results`, `experiment_history`, `schema_migrations`), `ON DELETE RESTRICT` dataset guard, relative artifact paths + traversal prevention |
| `backend/app/csv_processor.py` | Numeric OHLCV verification, Date/Timestamp ordering, non-OHLCV rejection (`energy_data.csv`) |
| `backend/app/job_runner.py` | Single-worker threadpool (`max_active_jobs=1`), strict hard-rule rejection, cooperative phase cancellation guards, atomic DB updates |
| `backend/app/evaluator.py` | Leak-free fidelity (`W1`, `KS`, correlation MAE), `ACF(1)`, PCA/t-SNE, `collapse_type` diagnostics, `TRTR`/`TSTR`, cross-job compare |
| `backend/app/main.py` | 31 routes including `/api/research/phases`, `/api/research/stage-e`, `/api/compare`, `/api/compare/export`, sanitized error responses |

---

## 14. Methodology

1. **Conservative Conflict Analysis (`conflicts.py`):** Propagates `ge`, `le`, and `between` intervals across `{low <= open, low <= close, low <= high, open <= high, close <= high}` (`2*5 + 2 = 12` passes). Unsupported rules trigger `UNKNOWN` rather than silent ignoring; hard contradictions return `UNSAT`. *(Not a general SMT solver.)*
2. **Return Transformation (`return_preprocessing.py`):** Maps prices to `log(P_t/C_{t-1})` and volume to `log1p(V_t)` over chronological `70% / 15% / 15%` splits with training-only `StandardScaler` and training-only `Close` anchors.
3. **TimeGAN + Fixed-Weight Smooth Hinge (`timegan.py`, `logical_loss.py`):** Joint generator minimizes adversarial + `100*sqrt(g_loss_s)` + `100*g_loss_v` + fixed candidate weight $\lambda \cdot L_{\text{logic}}(\hat{x})$ using $C^1$ smooth hinge ($\tau=0.1$) over scaled OHLC order, `price_floor`, `volume >= 0`, and enabled soft scalar rules. Candidate $\lambda$ is picked strictly on validation. **No adaptive multiplier scheduling is implemented.**
4. **Exact 15-Partition Euclidean Repair (`projection.py`):** Enumerates all 15 equality-block partitions of `(O, H, L, C)`, evaluates clamped block means, and picks minimum squared-L2 feasible tuple per violating row; `Volume` clamped via `max(V, 0)`.

---

## 15. Implementation

Stages A–E transformed ACL-TSG from a prototype into an end-to-end verified system:
- **Stage A:** Custom hard-rule tracking/strict rejection, separated violation counts, non-blocking threadpool CSV upload, project-relative artifact paths, sanitized error messages.
- **Stage B:** Frontend conflict Verify/Preview/Apply UI, full rule editing & tolerances, dependency-checked dataset deletion, cooperative queued/running cancellation, bounded generated-data preview pagination, and 9 conditional artifact downloads, responsive at `390 x 844`.
- **Stage C:** Full evaluation engine (`W1`, `KS`, ACF, volatility, correlation heatmaps, PCA, t-SNE, Ridge `TSTR/TRTR`, `effective_covariance_rank`, `near_duplicate_rate_001`), cross-job comparison & export, and `Reproduce Config`.
- **Stage D:** Resolved 1-epoch undertraining collapse UI default (`#gen-epochs = 5` paired with `hidden_dim = 8`), separated `amplitude_collapse` vs `low_rank_structural` (`collapse_type`), and added `close_level_w1`.
- **Stage E:** Added automated multi-seed & robustness validation script (`run_stage_e_validation.py`), `GET /api/research/stage-e`, and Analytics Stage E benchmark integration.

---

## 16. Experimental Setup

- **Multi-Seed Primary Study (Stage E2):** Dataset `stock_data.csv` (`3,685` rows, SHA-256 `0204bf32559fc493...`), `seeds = [17, 42, 73, 101, 202]`, `GRU`, `epochs=5`, `hidden_dim=8`, `num_layers=2`, `batch_size=32`, `sequence_length=8`, linear Recovery, `torch_num_threads=1`, `soft_vol_2m: volume >= 2,000,000`, candidate weights `(0.0, 0.1)`.
- **Robustness Study (Stage E5, `seed=42`):** Tested `seq_len = 12, 16`, early regime (`rows 0..1500`), late regime (`rows 2185..3685`), tighter `volume >= 5M`, shifted `close >= 400` (`weights=(0.0, 0.5)`), and `energy_data.csv` schema exclusion.

---

## 17. Results and Discussion

| Metric (`N = 5` Pairs) | Baseline (Mean ± SD) | ACL-TSG (Mean ± SD) | Real Test / TRTR | Mean Delta (Expl. *t*-p / Wilcoxon *p*) |
|---|---:|---:|---:|---|
| Raw Built-in OHLCV Viol. | `407.00 ± 311.41` | `402.00 ± 306.30` | `0` | `-5.00` (`0.193` / `0.250`) |
| Repaired Built-in OHLCV Viol. | `0.00 ± 0.00` | `0.00 ± 0.00` | `0` | `0.00` *(100% pass)* |
| Soft Volume Viol. (`< 2M`) | `77.40 ± 57.83` | `74.60 ± 55.98` | — | `-2.80` (`0.052` / `0.125`, `4/4` active seeds better) |
| Return Mean W1 | `0.01913 ± 0.00511` | `0.01913 ± 0.00508` | `0.0000` | `-0.000003` (`0.930` / `1.000`) |
| Effective Covariance Rank | `3.9877 ± 0.7997` | `3.9910 ± 0.8053` | `19.9368` | `+0.0032` (`0.597` / `0.875`) |
| Close `ACF(1)` Abs Err | `0.78171 ± 0.06227` | `0.78127 ± 0.06293` | `|-0.0033|` | `-0.00044` (`0.523` / `0.875`) |
| `TSTR` Close RMSE | `0.02293 ± 0.00469` | `0.02293 ± 0.00471` | `0.01439` *(TRTR)* | `-0.000001` (`0.931` / `1.000`) |
| Single-Fit Train Time (s) | `35.91 ± 1.06 s` | `38.39 ± 1.62 s` | — | `+2.48 s (+6.9%)` |

![Multi-Seed Fidelity and Diversity](docs/figures/fig1_multiseed_fidelity_diversity.png)
![Rule Compliance Raw vs Repaired](docs/figures/fig2_rule_compliance_raw_vs_repaired.png)
![TSTR Utility and Runtime](docs/figures/fig3_utility_and_runtime.png)

**Stage E5 Robustness Summary (`seed = 42`):** Validation selected `w = 0.1` on `seq_len = 16` (`soft_vol_2m` `84 -> 79`, `rank 5.5409 -> 5.5567` vs. `40.56` real) and selected `w = 0.0` elsewhere (`seq_len = 12` fixed `2,647` built-in violations via `repair_ohlcv`; `1,500`-row regimes dropped rank to `1.5–1.6`; `vol >= 5M` raw penalty dominated `validation_score`).

![Robustness Sensitivity](docs/figures/fig4_e5_robustness_sensitivity.png)

---

## 18. Testing

| Suite | Scope | Verified Result |
|---|---|---|
| JavaScript Syntax | `node --check frontend/script.js` | Exit `0` |
| Backend Automated Suite | `pytest -v backend/tests` (API, DB, CSV, Jobs, Stages A–E) | `43 passed, 1 warning` |
| TimeGAN Automated Suite | `pytest -v` inside `timegan/` (rules, conflicts, projection, loss, parity, ACF, diagnostics) | `86 passed, 3 subtests passed` |
| Live Browser & Mobile Check | Isolated server on `http://127.0.0.1:8789/`, Stage E card, `390 x 844` layout | `0` console/HTTP errors, `0` horizontal overflow |

---

## 19. Conclusion

ACL-TSG provides a modular, reproducible system combining conflict-checked scalar rule management, leak-free return preprocessing, validation-selected fixed-weight differentiable soft guidance, and exact 15-partition OHLCV projection. Empirical evidence across five seeds shows `100%` post-repair built-in feasibility for both baseline and ACL-TSG, minor pre-repair soft-rule improvements (`4/4` active seeds) at `~6.9%` per-fit runtime cost, and no confirmed superiority over baseline TimeGAN on fidelity, sequence covariance rank, or `TSTR` utility.

---

## 20. Future Enhancements

1. Normalize soft-rule residuals relative to standardized feature scales inside `_validation_candidate_score`.
2. Add multivariate covariance / spectral regularization to directly address TimeGAN's `~4.0` rank plateau.
3. Validate across diverse external equity/FX/crypto OHLCV datasets under higher GPU epoch budgets and `N >= 10` seeds.
4. Explore true damped Lagrangian multiplier scheduling if pre-repair compliance must be driven without post-hoc projection.

---

## 21. References

[1] J. Yoon, D. Jarrett, and M. van der Schaar, "Time-series Generative Adversarial Networks," *NeurIPS*, 2019. (`https://github.com/jsyoon0823/TimeGAN.git`)
[2] `haufjan`, TimeGAN-PyTorch implementation (MIT License, `timegan/LICENSE`).
[3] Historical GOOG daily OHLCV dataset (`timegan/data/stock_data.csv`): `https://finance.yahoo.com/quote/GOOG/history?p=GOOG`
[4] UCI Appliances Energy Prediction dataset (`timegan/data/energy_data.csv`): `http://archive.ics.uci.edu/ml/datasets/Appliances+energy+prediction`
[5] Chart.js v4.4.2 (`frontend/vendor/chart.umd.min.js`, MIT License).

---

## 22. Appendices

- **Appendix A — Key CLI Commands:** `uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`; `pytest -v backend/tests`; `pytest -v` in `timegan/`; `python timegan/scripts/run_stage_e_validation.py --mode all`.
- **Appendix B — Key Project Documentation:** `ACL-TSG_STAGE_F1_PROJECT_AUDIT.md`, `ACL-TSG_FINAL_TECHNICAL_DOCUMENTATION.md`, `ACL-TSG_RESEARCH_PAPER.md`, `ACL-TSG_STAGE_D1_DIAGNOSIS_REPORT.md` through `ACL-TSG_STAGE_E_COMPLETE_SUMMARY.md`.
