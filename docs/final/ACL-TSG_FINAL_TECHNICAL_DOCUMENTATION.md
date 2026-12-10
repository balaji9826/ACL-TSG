# ACL-TSG — Final Technical Documentation

**Version:** Stage F Release (`v2.0` Web + Evaluation + Stage E Validation)
**License:** MIT ([LICENSE](../../LICENSE))

---

## 1. Project Overview

ACL-TSG (Adaptive Conflict-Aware Logic-Guided Time-Series Generator) is a rule-aware, conflict-aware, logic-guided extension of PyTorch 2 TimeGAN designed for synthetic OHLCV (`Open`, `High`, `Low`, `Close`, `Volume`) financial time-series generation, pre-training constraint conflict analysis, deterministic feasibility repair, multi-domain quality evaluation, and reproducible local execution.

**Important Implementation Boundary:** Although the project acronym includes "Adaptive", **adaptive Lagrange / primal-dual multiplier scheduling is NOT implemented**. Differentiable logical training uses **fixed** penalty weights evaluated over candidate weights via validation-split selection (`logical_loss_weights`, default-off `0.0`).

---

## 2. Problem Statement

General-purpose deep generative time-series models such as TimeGAN optimize adversarial, supervised latent dynamics, and marginal two-moment objectives without domain awareness. Applied directly to financial OHLCV bars, generated sequences exhibit two structural failure modes:
1. **Domain & Ordering Violations:** Raw generated rows frequently violate financial partial-order invariants (`Low <= Open <= High`, `Low <= Close <= High`), positive prices, positive/nonnegative trading volume, or practitioner range rules.
2. **Contradictory User Rules & Opaque Diagnostics:** Arbitrary user-supplied constraints can silently conflict with built-in OHLC ordering, while naive post-hoc repair can mask training collapse (`amplitude_collapse` vs. `low_rank_structural`) or fail to separate statistical fidelity from structural feasibility.

---

## 3. Motivation

- Financial downstream pipelines, risk stress-tests, and synthetic market simulators require strict adherence to basic bar structure (`Low <= Open, Close <= High`, positive prices, nonnegative volume) before downstream consumption.
- Naive coordinate-wise clamping introduces severe distortions or hides broken models; exact joint Euclidean repair isolates feasibility guarantees cleanly from generator behavior.
- Separating hard-rule conflict checking, differentiable soft training guidance, post-generation deterministic repair, and leak-free out-of-sample evaluation (`TRTR` vs `TSTR`, diversity rank, temporal ACF) enables honest empirical assessment of when logic guidance helps and where neural sequence diversity remains bounded.

---

## 4. Research Objectives

1. Construct a conservative interval-propagation conflict analyzer (`detect_conflicts`) over scalar OHLCV constraints and built-in ordering relations, blocking `UNSAT` or `UNKNOWN` hard rule sets before training (`strict_rule_enforcement`).
2. Eliminate scale/level instability via leakage-safe chronological log-return and `log1p(Volume)` preprocessing (`return_preprocessing.py`) anchored strictly to training `Close` prices.
3. Implement a differentiable $C^1$ smooth-hinge logical penalty (`OHLCVLogicalLoss`) over scaled return features with validation-only fixed-weight selection.
4. Implement an exact deterministic rowwise L2 Euclidean OHLC projection (`repair_ohlcv`) guaranteeing zero built-in domain/ordering violations.
5. Integrate a full-stack FastAPI + SQLite + Chart.js v4 application with non-blocking CSV validation, cooperative job cancellation, bounded preview, 9 downloadable artifacts, Stage C/D diagnostics, and multi-seed Stage E research benchmarking.

---

## 5. Existing-System Limitations (Vanilla TimeGAN Baseline)

- `TimeGAN` (`timegan/timegan.py`) uses min-max scaling and sigmoid Recovery outputs with zero constraint awareness, yielding `14,196` OHLCV violations in Stage 1–9 raw baseline runs (`4,368` rows).
- Its two-moment generator term (`g_loss_v`) matches only step-wise marginal mean and diagonal standard deviation (`torch.std(..., dim=0)`), leaving multi-step temporal autocorrelation (`ACF(1)`) and full sequence covariance rank (`~3.99` vs `19.94` real test) unconstrained.
- Under low training budgets (`epochs=1, hidden_dim=4`), `Embedder/Recovery` undertraining triggers `100%` cross-sequence near-duplicate amplitude collapse (`pairwise_rms = 0.00269`).

---

## 6. Proposed System

ACL-TSG preserves the underlying `TimeGAN` network and baseline objective (`logical_loss_weight=0.0` default-off) while wrapping it with:
1. **Conservative Conflict Engine (`acl_tsg/conflicts.py`):** Pre-training satisfiability check (`SAT`/`UNSAT`/`UNKNOWN`) + ranked non-mutating conflict resolution suggestions (`adjust_bound`, `change_to_soft`) + post-edit full-set verification (`verify_rule_change`).
2. **Return-Feature Representation (`acl_tsg/return_preprocessing.py`):** Chronological `70%/15%/15%` split, training-only `StandardScaler`, log-return transformations, and linear Recovery output head (`recovery_output_activation="linear"`).
3. **Fixed-Weight Differentiable Soft Guidance (`acl_tsg/logical_loss.py`):** $C^1$ smooth-hinge loss added optionally during joint generator optimization (`lambda in logical_loss_weights`), chosen solely on the chronological validation split.
4. **Deterministic Post-Generation Repair (`acl_tsg/projection.py`):** Exact 15-partition L2 OHLC projection + separate `max(Volume, 0)` clamp.
5. **Reproducible Web Workbench & Evaluator (`backend/`, `frontend/`):** End-to-end experiment persistence, cancellation-safe CPU runner, and leak-free Fidelity/Diversity/Rule/Utility analytics.

---

## 7. System Architecture

```mermaid
flowchart LR
    UI["Frontend SPA (HTML/CSS/JS + Chart.js v4.4.2)"] <--> API["FastAPI Backend (backend/app/main.py)"]
    API <--> DB["SQLite Schema v2 (db.py) & Relative Artifact Storage"]
    API --> CSV["Async Threadpool CSV Validator (csv_processor.py)"]
    API --> CONF["Conservative Conflict Engine (acl_tsg/conflicts.py)"]
    API --> RUN["Single-Worker Job Runner (job_runner.py)"]
    RUN --> PIPE["ACL-TSG Pipeline (acl_tsg/pipeline.py)"]
    PIPE --> TG["TimeGAN Core (GRU/LSTM + Optional OHLCVLogicalLoss)"]
    TG --> REP["Deterministic OHLCV Repair (acl_tsg/projection.py)"]
    REP --> EVAL["Stage C/D Evaluator (backend/app/evaluator.py)"]
    EVAL --> UI
```

---

## 8. Module Descriptions

| File | Key Symbols & Responsibilities |
|---|---|
| `timegan/timegan.py` | `Embedder`, `Recovery`, `Generator`, `Supervisor`, `Discriminator`, `generator_loss`, `TimeGAN.fit`, `TimeGAN.transform` |
| `timegan/acl_tsg/rules.py` | `Rule`, `RuleKind`, `ConstraintStatus`, `OHLCV_ORDER_RULES`, `evaluate_rule`, `cvar_upper_tail`, `evaluate_ohlcv` |
| `timegan/acl_tsg/conflicts.py` | `FeasibilityStatus`, `detect_conflicts`, `recommend_resolutions`, `verify_rule_change` |
| `timegan/acl_tsg/return_preprocessing.py` | `ohlcv_to_return_features`, `prepare_return_splits`, `sample_initial_closes`, `inverse_generated_sequences` |
| `timegan/acl_tsg/logical_loss.py` | `LogicalLossConfig`, `OHLCVLogicalLoss`, `_smooth_positive`, `validate_soft_rules` |
| `timegan/acl_tsg/projection.py` | `OHLCVRepairResult`, `_project_ohlc_prices` (15 equality partitions), `repair_ohlcv` |
| `timegan/acl_tsg/pipeline.py` | `ACLTSGConfig`, `run_acl_tsg`, `_validation_candidate_score` |
| `timegan/acl_tsg/fidelity.py` | `transition_features`, `compare_distributions`, `autocorrelation_by_feature`, `ridge_predictive_utility`, `temporal_diversity` |
| `timegan/acl_tsg/sequence_acf.py` | `sequence_lag1_acf_numpy`, `sequence_lag1_acf_torch` |
| `timegan/acl_tsg/training_diagnostics.py` | `StageDiversityObserver`, `cross_sequence_diversity`, `_effective_rank`, `within_sequence_diversity` |
| `backend/app/db.py` | `ACLTSGDatabase` (8 SQLite tables, v1->v2 migration, safe relative artifact resolution & traversal guards) |
| `backend/app/csv_processor.py` | `analyze_ohlcv_dataframe`, `inspect_csv_file`, `validate_generation_readiness`, `prepare_pipeline_input_csv` |
| `backend/app/job_runner.py` | `JobExecutionManager`, `to_acl_rule`, strict hard-rule rejection, cooperative phase cancellation |
| `backend/app/evaluator.py` | `evaluate_generation_outputs`, `_assess_mode_collapse` (`collapse_type`), `compare_generation_runs` |
| `backend/app/main.py` | FastAPI lifespan initialization, 31 REST/static routes, sanitized error handling |

---

## 9. Data Flow

1. **Ingestion:** Raw CSV/TSV uploaded via threadpool -> numeric OHLCV validation & optional timestamp sorting -> stored under `storage/uploads/` with SHA-256 hash recorded in `datasets`.
2. **Rule & Conflict Gate:** Rules stored in `rules` -> `detect_conflicts` propagates intervals across OHLC partial orders -> returns `SAT`, `UNSAT`, or `UNKNOWN`.
3. **Training & Candidate Selection:** Chronological `70% / 15% / 15%` split -> return features transformed (`prepare_return_splits`) -> `StandardScaler` fit strictly on `train` -> Baseline (`w=0.0`) and candidate (`w > 0.0`) `TimeGAN` models trained under identical `_SeedContext` -> candidate selected strictly on `validation_windows` (`held_out_test` unseen).
4. **Generation, Repair & Evaluation:** Test-sized latent noise sampled -> inverse return reconstruction compounded from training-close anchors -> built-in + custom rules evaluated before and after `repair_ohlcv` -> `evaluate_generation_outputs` writes metrics against held-out `real_test` without data leakage.

---

## 10. Mathematical Formulation

### 10.1 Return-Feature Preprocessing (`return_preprocessing.py`)
Given OHLCV row sequence $(O_t, H_t, L_t, C_t, V_t)$ with anchor close $C_{-1} = C_0$ for step $0$ and $C_{t-1}$ otherwise:
$$r_{t,f} = \log\!\left(\frac{P_{t,f}}{C_{t-1}}\right), \quad f \in \{O, H, L, C\}, \qquad \Delta v_t = \log(1 + V_t)$$
Standardization uses training split mean $\mu_{\text{train}}$ and scale $\sigma_{\text{train}}$:
$$\tilde{z}_t = \frac{u_t - \mu_{\text{train}}}{\sigma_{\text{train}}}, \qquad u_t = (r_{t,O}, r_{t,H}, r_{t,L}, r_{t,C}, \Delta v_t).$$
Within-sequence return transitions used by `fidelity.py` and `evaluator.py` drop step $0$ of each generated sequence (whose anchor is not stored in CSV) so transitions never cross sequence boundaries.

---

## 11. TimeGAN Methodology (`timegan/timegan.py`)

Let real scaled sequence $x \in \mathbb{R}^{B \times T \times 5}$ and latent noise $z \sim \mathcal{U}(0, 1)^{B \times T \times 5}$. Networks consist of `Embedder` $E$, `Recovery` $R$, `Generator` $G$, `Supervisor` $S$ (`num_layers - 1` layers), and `Discriminator` $D$:
1. **Embedding / Recovery Phase:** $h = E(x)$, $\tilde{x} = R(h)$, minimizing $L_E^{(1)} = 10\sqrt{\operatorname{MSE}(\tilde{x}, x)}$.
2. **Supervised Latent Phase:** $\hat{h}_{\text{sup}} = S(h)$, minimizing $L_S = \operatorname{MSE}(\hat{h}_{\text{sup}, :, :-1, :}, h_{:, 1:, :})$.
3. **Joint Phase (per epoch, 2 G/S+E/R passes per D pass):**
   - Generator / Supervisor pass computes $\hat{h} = G(z)$, $\hat{h}_s = S(\hat{h})$, $\hat{x} = R(\hat{h}_s)$, discriminator logits $y_{\text{fake}} = D(\hat{h}_s)$, $y_{\text{fake}, e} = D(\hat{h})$:
     $$L_G = \operatorname{BCE}(y_{\text{fake}}, \mathbf{1}) + \gamma \operatorname{BCE}(y_{\text{fake}, e}, \mathbf{1}) + 100\sqrt{L_{S,\text{gen}}} + 100\left(L_{V1} + L_{V2}\right) + \lambda \, L_{\text{logic}}(\hat{x})$$
     where $\gamma = 1$, $L_{V1} = \operatorname{mean}\!\left|\sqrt{\operatorname{std}(\hat{x}, 0)} - \sqrt{\operatorname{std}(x, 0)}\right|$, and $L_{V2} = \operatorname{mean}\!\left|\operatorname{mean}(\hat{x}, 0) - \operatorname{mean}(x, 0)\right|$. If $\lambda = 0$, $L_{\text{logic}}$ is omitted from the computation graph.
   - Embedder / Recovery joint pass minimizes $L_E^{(1)} + 0.1\, L_S$.
   - Discriminator updates only when $L_D > 0.15$.

---

## 12. Logic-Guided Loss Formulation (`acl_tsg/logical_loss.py`)

Using training scaler $(\mu, \sigma)$ and unscaled return features $u = \tilde{x} \odot \sigma + \mu$, `OHLCVLogicalLoss` applies the $C^1$ smooth hinge $\psi_\tau(v)$ ($\tau = 0.1$):
$$\psi_\tau(v) = \begin{cases} 0, & v \le 0, \\ \frac{v^2}{2\tau}, & 0 < v < \tau, \\ v - \frac{\tau}{2}, & v \ge \tau. \end{cases}$$
Total logical penalty sums:
- **Order penalty** across `_ORDER_PAIRS` $= \{(L,O), (L,C), (L,H), (O,H), (C,H)\}$, each normalized by $\sqrt{\sigma_a^2 + \sigma_b^2}$.
- **Price floor penalty** on sequentially compounded $\log P_{t,f}$ vs. $\log(\text{price\_floor})$ (`1e-12`).
- **Volume penalty** $\psi_\tau(-u_{:,:,4} / \max(\sigma_4, \epsilon))$.
- **Enabled user soft rules** (`ge`, `le`, `between` with `tolerance` and fixed `Rule.weight`, normalized in log-price space or scaled log1p-volume space).

**Validation Candidate Selection (`pipeline.py`):** Evaluates candidate weights $\lambda \in \Lambda$ on held-out `validation_windows`:
$$J_{\text{val}}(\lambda) = \frac{1}{5}\sum_{j=1}^5 \left(\mu_{\text{val}, j}^2 \text{ gap} + \sigma_{\text{val}, j}^2 \text{ gap}\right) + w_{\text{val}} \cdot \text{mean\_norm\_viol}_{\text{val}}$$
choosing $\arg\min_\lambda J_{\text{val}}(\lambda)$ with ties broken toward smallest $\lambda$. **No primal-dual / adaptive weighting schedule exists.**

---

## 13. Rule and Conflict Handling (`acl_tsg/rules.py`, `acl_tsg/conflicts.py`)

```text
Algorithm 1: Conservative Interval Conflict Check (detect_conflicts)
1. Initialize feature intervals:
   O, H, L, C in [price_floor, +inf), Volume in [0.0, +inf).
2. For each enabled rule r:
   If r.feature not in {O,H,L,C,V} or r.operator not in {ge, le, between}:
     add r.id to UNKNOWN; continue
   Tighten lower/upper interval bounds with provenance tracking.
3. Repeat (2 * |OHLC_RELATIONS| + 2) iterations until fixed point:
   For each partial-order relation (left <= right):
     left.upper  <- min(left.upper, right.upper)
     right.lower <- max(right.lower, left.lower)
   If any feature has lower > upper:
     Mark conflict as hard_conflict (all provenance hard) else soft_tradeoff.
4. Status = UNSAT if hard_conflict exists; else UNKNOWN if unknown_ids exists; else SAT.
```

- `strict_rule_enforcement=True` in `job_runner.py` rejects runs with any custom hard rule not enforceable by `OHLCVLogicalLoss`/`repair_ohlcv` or any unsupported rule. When `False`, custom hard rules are blocked if `UNSAT` or `UNKNOWN` conflict scans fail, and checked post-generation rather than projected.

---

## 14. Projection and Repair Methodology (`acl_tsg/projection.py`)

For each infeasible OHLC vector $y = (O, H, L, C)$, `repair_ohlcv` solves the exact rowwise quadratic program:
$$\min_{x \in \mathbb{R}^4} \|x - y\|_2^2 \quad \text{s.t.} \quad x_i \ge \text{price\_floor},\; L \le O,C,H,\; O,C \le H.$$
By KKT optimality on this 4-variable isotone/order cone, active constraints partition `{0, 1, 2, 3}` into equality blocks whose exact solution within each partition is the clamped block arithmetic mean. Enumerating all $B_4 = 15$ set partitions guarantees finding the exact global minimum Euclidean projection in $O(15)$ vectorized operations per infeasible row. Already-feasible rows are untouched; `Volume` is clamped independently via $\max(V, 0)$.

---

## 15. Evaluation Metrics (`timegan/acl_tsg/fidelity.py`, `backend/app/evaluator.py`)

- **Marginal Fidelity:** Feature-wise Wasserstein-1 (`scipy.stats.wasserstein_distance`), two-sample KS statistic (`ks_2samp`), `return_mean_w1`, `close_return_w1`, and separate `close_level_w1` (avoiding volume-unit domination in `level_mean_w1`).
- **Temporal & Cross-Feature:** Sequence-boundary-safe `sequence_lag1_acf_numpy` (`ACF(1)`), lag 1–3 ACF, rolling close volatility W1, and mean absolute off-diagonal Pearson correlation matrix difference (`return_corr_mae`).
- **Diversity & Mode Collapse:** Flattened `(N, (T-1)*5)` training-standardized transition vectors -> `effective_covariance_rank` $= \exp(-\sum_i p_i \log p_i)$, `total_variance`, `top1_eigenvalue_share`, pairwise & nearest-neighbor RMS distances, `near_duplicate_rate_001` (`<= 0.01` SD), and Stage D `collapse_type` classification (`amplitude_collapse` vs `low_rank_structural` vs `severe_constant_collapse`).
- **Utility (`TSTR` vs `TRTR`):** Leak-free Ridge regression (`Ridge(alpha=1.0)`) trained on synthetic (`TSTR`) or real training (`TRTR`) sequences to forecast next-step close & mean feature returns on held-out `real_test`.
- **Rule Compliance:** Separate counts for pre/post-repair built-in OHLCV rules, user hard rules, user soft rules, and unsupported rules.

---

## 16. API and Database Architecture (`backend/app/`)

- **SQLite Schema v2 (`db.py`):** 8 tables (`schema_migrations`, `datasets`, `dataset_metadata`, `rules`, `conflict_scans`, `generation_jobs`, `generation_results`, `experiment_history`) using WAL mode and `PRAGMA foreign_keys = ON`.
- **REST Surface (`main.py`):** 31 endpoints supporting dataset upload/sample/deletion (`409` if referenced unless forced or unblocked), rules CRUD + tolerance edits, conflict scan/verify/recommend, queued/running cooperative cancellation, bounded preview pagination, 9 individual artifact downloads, per-job Stage C/D evaluation, cross-job comparison & export, and read-only research/Stage E endpoints.

---

## 17. Installation and Execution Instructions

```powershell
# 1. Create and activate Python 3.11 environment
py -3.11 -m venv .venv-project
.\.venv-project\Scripts\Activate.ps1
python -m pip install -r .\timegan\requirements-dev.txt

# 2. Start web application (FastAPI + SQLite + Static Frontend)
.\.venv-project\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000/

# 3. Reproduce Stage E multi-seed & robustness validation (CPU, ~13 min total)
.\.venv-project\Scripts\python.exe timegan/scripts/run_stage_e_validation.py --mode all
```

---

## 18. Testing Methodology

- **Frontend Syntax Check:** `node --check frontend/script.js`
- **Backend Automated Suite (`43` tests in `backend/tests/`):** Covers CSV validation (`test_csv_validation.py`), SQLite v1->v2 migration & SQL-injection safety (`test_db.py`), API routes (`test_api.py`), live job cancellation/validation (`test_generation_jobs.py`), Stage A hard rules/paths (`test_stage_a.py`), Stage B conflict UI/deletion/cancellation (`test_stage_b.py`), Stage C evaluator & metric fixes (`test_stage_c_*.py`), Stage D collapse classification (`test_stage_d_diagnostics.py`), and Stage E statistical/API integration (`test_stage_e_integration.py`).
- **TimeGAN Automated Suite (`86` tests, `3` subtests in `timegan/tests/`):** Covers rules, conflict intervals, smooth-hinge gradients, training parity gates, 15-partition OHLC projection, return fidelity, sequence ACF, Phase 4.5 objective ablations, Phase 4.7 skip parity, and observer RNG isolation.

---

## 19. Limitations and Future Work

- **Validated Empirical Findings:** Under Stage E (`5` seeds on `stock_data.csv`), ACL-TSG offers small pre-repair soft-rule improvements (`77.4 -> 74.6` mean violations) at `+6.9%` per-fit runtime overhead, while deterministic `repair_ohlcv` handles all built-in violations (`0` post-repair). ACL-TSG shows **no confirmed fidelity, rank (`3.99` vs `19.94` real), or `TSTR` utility gain** over baseline TimeGAN.
- **Technical Gaps & Future Work:** Normalize soft-rule validation penalties relative to moment discrepancy in `_validation_candidate_score`; evaluate genuine covariance/spectral regularizers to address structural rank contraction; test multi-ticker OHLCV datasets and higher GPU training budgets; and study true damped primal-dual multiplier scheduling if training-time constraint satisfaction beyond `repair_ohlcv` is needed.
