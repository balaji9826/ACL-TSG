# ACL-TSG — 20-Slide Final Technical Presentation

---

## Slide 1: Title
- **Title:** ACL-TSG: Constraint-Aware, Conflict-Checked, and Logic-Guided Time-Series Generator
- **Subtitle:** Architecture, Empirical Diagnostics, Multi-Seed Validation, and Reproducible Workbench
- **Details:** Presenter: `[STUDENT NAME PLACEHOLDER]` · Guide: `[GUIDE NAME PLACEHOLDER]` · GitHub: `balaji9826/ACL-TSG`
- **Visual:** Clean system title banner with 3-tier stack badge (`PyTorch 2` · `FastAPI + SQLite` · `Chart.js v4`)
- **Speaker Notes:** Introduce ACL-TSG as a rule-aware, conflict-aware, logic-guided TimeGAN extension for financial OHLCV time series, noting upfront that the evaluation emphasizes honest empirical evidence including negative and neutral results.

---

## Slide 2: Introduction
- Synthetic financial OHLCV bars support testing and augmentation without exposing proprietary series.
- Vanilla TimeGAN learns latent temporal dynamics but ignores hard financial bar invariants (`Low <= Open, Close <= High`, `Volume >= 0`).
- ACL-TSG pairs constraint validation, conflict checking, return-space learning, and deterministic repair inside a local web platform.
- **Visual:** Annotated single OHLCV candlestick bar highlighting `Low <= {Open, Close} <= High` and `Volume >= 0`.
- **Speaker Notes:** Briefly explain OHLCV domain constraints and why raw neural outputs frequently break intraday/daily bar bounds.

---

## Slide 3: Problem Statement
- **Domain Violations:** Raw TimeGAN produces invalid bar orderings (`14,196` violations in price-level Stage 1–9).
- **Rule Conflicts:** User hard/soft constraints can contradict built-in ordering (`UNSAT`) or use unsupported operators (`UNKNOWN`).
- **Diversity Collapse:** Low CPU budgets (`epochs=1`) cause `100%` near-duplicate amplitude collapse; higher budgets still stall near covariance rank `~4.0` vs. `19.9` real.
- **Visual:** Stage D collapse comparison snippet (`ep1_h4` 100% near-dup vs `ep5_h8` 0% near-dup, rank `4.09`).
- **Speaker Notes:** Frame the twin challenges: constraint feasibility and authentic temporal/covariance diversity.

---

## Slide 4: Motivation
- Invalid synthetic OHLCV bars fail downstream backtesting and risk engines immediately.
- Naive coordinate clamping distorts correlations or hides collapsed models.
- Separating conflict resolution, differentiable training penalties, deterministic projection, and leak-free out-of-sample evaluation makes trade-offs transparent.
- **Visual:** Three-column separation diagram: `Pre-Training Gate` -> `Soft Training Bias` -> `Post-Gen Repair`.
- **Speaker Notes:** Emphasize why feasibility guarantees should never be confused with statistical fidelity.

---

## Slide 5: Research Objectives
- Build conservative interval-propagation conflict detection (`SAT` / `UNSAT` / `UNKNOWN`).
- Preserve leak-free chronological preprocessing using `StandardScaler` on log-returns (`70% / 15% / 15%`).
- Implement fixed-weight $C^1$ smooth-hinge `OHLCVLogicalLoss` with validation-only selection.
- Guarantee zero built-in OHLCV violations via exact 15-partition L2 Euclidean projection.
- Validate statistically across multiple seeds and robustness regimes on local CPU hardware.
- **Visual:** Five-milestone numbered objective roadmap.
- **Speaker Notes:** Clarify that adaptive Lagrange multiplier scheduling was intentionally NOT implemented and baseline TimeGAN defaults remain preserved.

---

## Slide 6: Literature Survey
- **TimeGAN (Yoon et al., NeurIPS 2019):** Combines embedding/recovery autoencoder with supervised latent generator and adversarial discriminator (`Stock` baseline benchmark: discriminative `0.1589`, predictive `0.03996`).
- **PyTorch 2 TimeGAN (`haufjan`):** Preserves GRU/LSTM backbones, `10 * sqrt(MSE)` reconstruction, `100 * g_loss_v` two-moment matching, and `d_loss > 0.15` discriminator gating.
- **Benchmark Datasets:** Historical GOOG daily OHLCV (`stock_data.csv`, 3,685 rows); UCI `energy_data.csv` (excluded as non-OHLCV telemetry).
- **Visual:** Two-row reference matrix contrasting TimeGAN [1, 2] against dataset schema scope [3, 4].
- **Speaker Notes:** Stick strictly to the repository's verified upstream references.

---

## Slide 7: Research Gap
- Upstream TimeGAN has **zero symbolic constraint checking** and no conflict-resolution workflow.
- Existing notebooks rely on min-max price levels (`KS D = 1.0` drift under regime shifts).
- Prior studies rarely separate *undertraining amplitude collapse* from *structural low-rank contraction*.
- Few evaluations pair fixed-weight logic training against identical baseline runs over multiple seeds.
- **Visual:** Gap comparison matrix (`Vanilla TimeGAN` vs `Needed Capabilities`).
- **Speaker Notes:** Connect the gaps directly to our empirical findings in Phases 2–4.7 and Stage E.

---

## Slide 8: Existing System
- `TimeGAN` baseline (`timegan/timegan.py`): min-max scaled features, sigmoid `Recovery` output, zero rule inputs.
- Original prototype dashboard lacked SQLite persistence, live job control, conflict preview/apply, and automated out-of-sample analytics.
- Earlier demonstration config (`epochs=1`) risked severe undertraining collapse without warning.
- **Visual:** Legacy TimeGAN flow chart (`CSV -> MinMax -> Sigmoid TimeGAN -> Raw Output`).
- **Speaker Notes:** Contrast the initial prototype state identified in our project audit with the completed system.

---

## Slide 9: Proposed System
- **Conflict Engine (`conflicts.py`):** Conservative bound propagation across scalar `ge`, `le`, `between` + OHLC partial orders.
- **Return Pipeline (`return_preprocessing.py`):** Log-returns anchored strictly to training closes, linear `Recovery`.
- **Logical Loss (`logical_loss.py`):** Optional fixed-weight $C^1$ smooth hinge over scaled domain/order/soft rules.
- **Repair (`projection.py`):** Exact 15-partition Euclidean projection for `(O, H, L, C)` + `max(Volume, 0)`.
- **Workbench:** FastAPI (31 endpoints) + SQLite v2 (8 tables) + Chart.js analytics & Stage E reproducibility.
- **Visual:** High-level ACL-TSG feature stack diagram.
- **Speaker Notes:** Highlight modularity—baseline `TimeGAN` remains untouched unless `logical_loss_weight > 0`.

---

## Slide 10: Architecture
- **UI Tier (`frontend/`):** Vanilla HTML/CSS/JS + local `Chart.js v4.4.2`, mobile-responsive (`390px`), `0` external CDN dependencies.
- **API & DB Tier (`backend/app/`):** FastAPI async upload, single-worker `JobExecutionManager` (`max_active_jobs=1`), cooperative cancellation, 9 artifact endpoints.
- **ML Tier (`timegan/acl_tsg/`):** Isolated pure Python/PyTorch/NumPy/SciPy packages with `129` total backend + ML tests.
- **Visual:** Three-tier Mermaid/block architecture diagram (`UI <-> FastAPI/SQLite <-> acl_tsg/TimeGAN`).
- **Speaker Notes:** Note strict data-privacy and filesystem path-traversal sanitization across all API routes.

---

## Slide 11: TimeGAN Methodology
- **Phase 1 (Autoencoder):** `Embedder` + `Recovery` minimize `10 * sqrt(MSE(x_tilde, x))`.
- **Phase 2 (Supervisor):** Latent autoregressive prediction minimizes `MSE(h_hat[:, :-1], h[:, 1:])`.
- **Phase 3 (Joint):** `2` Generator/Supervisor + Embedder/Recovery steps per Discriminator step (`d_loss > 0.15` gate):
  `L_G = L_u + gamma * L_u_e + 100 * sqrt(L_s) + 100 * (L_v1 + L_v2)`.
- **Visual:** Three-phase TimeGAN training loop diagram showing `L_v1/L_v2` diagonal moment terms.
- **Speaker Notes:** Point out that `L_v1` and `L_v2` match diagonal std/mean only—explaining why cross-feature and multi-step rank plateaus near `~4.0`.

---

## Slide 12: Logic-Guided Methodology
- Converts scaled features back to return space `u = x_hat * scale + mean` using training scaler only.
- Evaluates $C^1$ smooth hinge (`tau = 0.1`): quadratic `[0, tau)`, linear tail `[tau, inf)`, zero when feasible.
- Sums normalized OHLC order terms, log `price_floor`, `Volume >= 0`, and enabled `SOFT` scalar rules.
- Candidate weights `(0.0, 0.1)` scored strictly on **validation windows** (`held_out_test` never touched).
- **Visual:** Smooth hinge curve plot ($\psi_\tau(v)$ vs raw hinge $\max(0, v)$) + validation selection gate.
- **Speaker Notes:** Reiterate: fixed weights selected once per run; no adaptive primal-dual multiplier schedule exists.

---

## Slide 13: Conflict Detection and Repair
- **Interval Conflict Checker:** Propagates `{low <= open, low <= close, low <= high, open <= high, close <= high}` over `12` fixed-point passes; outputs `SAT` / `UNSAT` / `UNKNOWN` + ranked `adjust_bound` / `change_to_soft` fixes.
- **Exact OHLC Projection (`repair_ohlcv`):** Enumerates all `15` equality-block set partitions of `{O, H, L, C}`, clamps block means at `price_floor`, and picks minimum squared-L2 feasible point.
- `Volume` clamped independently via `max(V, 0)`.
- **Visual:** 4-variable equality partition tree / repair intuition diagram (`L <= O, C <= H`).
- **Speaker Notes:** Note that `repair_ohlcv` fixes both Baseline and ACL-TSG built-in violations to zero while keeping rank delta within `<= 0.3%` at `seq_len=8`.

---

## Slide 14: Implementation and Interface
- **Dataset & Rules UI:** Thread-pooled OHLCV validation, timestamp ordering, rule CRUD/tolerances, dependency-protected deletion.
- **Conflicts & Generator:** Interactive `SAT/UNSAT/UNKNOWN` preview/apply, strict enforcement toggle, `epochs=5, hidden_dim=8` default, cooperative cancel, bounded pagination preview.
- **Analytics & Stage E:** 6 Chart.js diagnostics, correlation heatmaps, PCA/t-SNE, side-by-side comparison + JSON export, Stage E `Reproduce Config`.
- **Visual:** Screenshot/wireframe composite of Generator & Analytics Stage E views (`http://127.0.0.1:8789/`).
- **Speaker Notes:** Mention offline Chart.js v4.4.2 bundling and mobile verification at `390 x 844`.

---

## Slide 15: Experimental Setup (Stage E)
- **Hardware / Stack:** Windows 10 CPU (`PyTorch 2.9.1+cpu`, `torch_num_threads=1`, `Python 3.11.9`).
- **Dataset Scope:** Historical daily GOOG `stock_data.csv` (`3,685` rows; `2,579` train / `553` val / `553` test); `energy_data.csv` rejected as non-OHLCV.
- **E2 Multi-Seed (`N = 5`):** Seeds `17, 42, 73, 101, 202`, `epochs=5, hidden_dim=8, seq=8, bs=32`, rule `volume >= 2M`, weights `(0.0, 0.1)`.
- **E5 Robustness (`seed=42`):** `seq_len={8, 12, 16}`, `early_1500` vs `late_1500` regimes, `volume >= 5M`, `close >= 400`.
- **Visual:** Chronological 70/15/15 split bar + E2/E5 experimental matrix table.
- **Speaker Notes:** Emphasize that `N = 5` makes paired tests strictly exploratory (Wilcoxon minimum possible `p = 0.0625`).

---

## Slide 16: Fidelity and Diversity Results
- **Near-Duplicate Collapse Resolved by Training Budget:** `0.0%` near-duplicates `@0.01` across all 5 seeds (`epochs=5, hidden=8`), vs `100%` at `epochs=1`.
- **Marginal W1 & Correlation:** Return Mean W1 identical (`0.01913 ± 0.00511` Base vs `0.01913 ± 0.00508` ACL, `t_p = 0.930`).
- **Structural Rank Ceiling:** Effective covariance rank `3.988 ± 0.800` Base vs `3.991 ± 0.805` ACL vs **`19.94` real test** (`t_p = 0.597`).
- **Temporal `ACF(1)`:** Both stay elevated (`~0.78` vs `-0.0033` real test).
- **Visual:** Insert **`Figure 1`** (`docs/figures/fig1_multiseed_fidelity_diversity.png`).
- **Speaker Notes:** Clearly state negative result: small-weight soft rules do not fix TimeGAN's covariance rank or ACF persistence.

---

## Slide 17: Rule Compliance and Utility Results
- **Built-in OHLCV Rules:** Raw violations lowered (`407.0 -> 402.0` mean); `repair_ohlcv` achieves **`0.00 ± 0.00`** for both models on all 5 seeds.
- **Soft Rule (`volume >= 2M`):** Reduced on **`4/4`** active `w=0.1` seeds (`77.40 -> 74.60` mean; exploratory `t_p = 0.052`, Wilcoxon `p = 0.125`).
- **Downstream Utility (`TSTR` vs `TRTR`):** Close RMSE `0.02293` Base vs `0.02293` ACL (`TRTR = 0.01439`, `t_p = 0.931`).
- **CPU Runtime Overhead:** Single ACL fit `38.39s` vs Base `35.91s` (`+6.9%`); paired pipeline `80.93s`.
- **Visual:** Insert **`Figure 2`** (`docs/figures/fig2_rule_compliance_raw_vs_repaired.png`) and **`Figure 3`** (`docs/figures/fig3_utility_and_runtime.png`).
- **Speaker Notes:** Highlight validation candidate selection: `seed=17` and `5/6` E5 cases selected `w=0.0` (often because unscaled share violations dominated `validation_score`).

---

## Slide 18: Limitations
- **Single Financial Dataset:** Validated on `stock_data.csv` only (`energy_data.csv` out-of-scope; multi-market generalization untested).
- **Statistical Power:** `N = 5` pairs provide exploratory trends, not confirmatory significance.
- **Fixed Weights & Conservative Solver:** No adaptive primal-dual updates; no general SMT solver; custom hard rules not projected by `repair_ohlcv`.
- **Unnormalized Validation Penalty:** Raw share-unit soft penalties outweigh normalized moment discrepancies under strict thresholds (`vol >= 5M`).
- **Visual:** Insert **`Figure 4`** (`docs/figures/fig4_e5_robustness_sensitivity.png`).
- **Speaker Notes:** Present limitations transparently as scientific boundaries for follow-on research.

---

## Slide 19: Conclusion and Future Work
- **Delivered System:** Complete reproducible Stage A–E software stack with `129` passing backend/ML tests (`0` broken workflows).
- **Scientific Takeaway:** Exact deterministic `repair_ohlcv` guarantees `100%` OHLCV feasibility for both Baseline & ACL-TSG; `lambda=0.1` offers modest soft-rule gains at `+6.9%` compute cost without improving statistical fidelity or rank (`~3.99` vs `19.94`).
- **Future Work:** Scale-normalized validation scores, explicit covariance/spectral diversity regularizers, multi-asset benchmarks, and GPU high-epoch trials.
- **Visual:** Two-column summary box: `Validated Today` vs `Next Research Horizon`.
- **Speaker Notes:** Close with balanced engineering pride + scientific rigor.

---

## Slide 20: References and Q&A
- [1] J. Yoon, D. Jarrett, and M. van der Schaar, "Time-series Generative Adversarial Networks," *NeurIPS*, 2019.
- [2] `haufjan`, PyTorch 2 TimeGAN adaptation (`timegan/LICENSE`).
- [3] Historical GOOG daily OHLCV dataset (`stock_data.csv`, Yahoo Finance reference).
- [4] UCI Appliances Energy Prediction dataset (`energy_data.csv`, schema-excluded).
- [5] Chart.js v4.4.2 (`frontend/vendor/LICENSE.chartjs.txt`).
- **Questions & Live Demonstration:** Ready for walkthrough per `ACL-TSG_FINAL_DEMO_GUIDE.md`.
- **Visual:** Clean Q&A closing slide with GitHub repo URL `https://github.com/balaji9826/ACL-TSG`.
- **Speaker Notes:** Invite audience questions and transition cleanly to the live local application walkthrough.
