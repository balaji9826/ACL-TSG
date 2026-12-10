# ACL-TSG: Technical Project Report

**Project:** Adaptive Conflict-Aware Logic-Guided Time-Series Generator (`ACL-TSG`)
**Workspace:** `<repo-root>` (`timegan/` core codebase)
**Final Research Decision:** Default TimeGAN baseline (`recovery_input_skip=False`, `logical_loss_weight=0.0`, `joint_objective_arm="A"`, `recovery_output_activation="sigmoid"`) remains the recommended configuration; deterministic post-generation OHLCV repair guarantees supported rule feasibility; `recovery_input_skip` remains disabled by default.

---

## 1. Executive Summary

ACL-TSG investigates constraint-aware synthetic financial time-series generation on OHLCV market data using TimeGAN (Yoon et al., NeurIPS 2019). The codebase implements:
1. A preserved PyTorch 2 TimeGAN baseline (`timegan/timegan.py`) with opt-in, default-off extensions (`recovery_output_activation`, `logical_loss_fn`, `logical_loss_weight`, `joint_objective_arm`, `recovery_input_skip`, and `diagnostic_observer`).
2. A rule validation and interval conflict-analysis engine (`acl_tsg/rules.py`, `acl_tsg/conflicts.py`).
3. A deterministic rowwise joint least-squares OHLCV feasibility repair operator (`acl_tsg/projection.py`).
4. Leakage-safe chronological return-feature preprocessing (`acl_tsg/return_preprocessing.py`, `acl_tsg/pipeline.py`).
5. A fixed-weight differentiable $C^1$ smooth-hinge logical penalty (`acl_tsg/logical_loss.py`).
6. A multi-phase empirical investigation (Stages 1–9 and Phases 2–4.7) diagnosing synthetic temporal collapse, testing fixed logical and lag-1 ACF penalties, ablating joint-objective terms, probing Recovery attenuation, and evaluating an opt-in Recovery input skip under strict bitwise parity gates.

Across Phases 4.1–4.7, held-out test rows were strictly untouched (`held_out_test_rows_read: 0`). In the final Phase 4.7 run under the matched Python `3.14.0` / PyTorch `2.13.0+cpu` / NumPy `2.5.0` environment, baseline parity against Phase 4.3 passed across all three paired seeds (`17`, `42`, `73`). The Recovery input-skip intervention increased Recovery perturbation gain (`0.006694 -> 0.055076`) and output covariance trace (`3.102e-05 -> 1.995e-04`), but failed to restore flattened sequence rank (`1.384 -> 1.245`), worsened average Close-return W1, cross-feature correlation discrepancy, and TSTR RMSE, and introduced raw OHLCV violations in seeds 17 and 42 (`2,144` and `4,368`, removed to `0` by deterministic repair).

---

## 2. Implemented Architecture and Modules

### 2.1 Core TimeGAN (`timegan/timegan.py`, `timegan/main_timegan.py`, `timegan/data_loading.py`, `timegan/utils.py`)
* **Networks:** `Embedder`, `Recovery`, `Generator`, `Supervisor` (`num_layers - 1` recurrent layers), and unidirectional `Discriminator`, supporting `gru` and `lstm` backbones.
* **Three-Phase Training (`TimeGAN.fit`):**
  1. Embedding/Recovery pretraining minimizing `10 * sqrt(MSE(x_tilde, x))`.
  2. Supervisor pretraining minimizing one-step latent prediction `MSE(h_hat_supervise[:, :-1, :], h[:, 1:, :])`.
  3. Joint training: two Generator/Supervisor + Embedder/Recovery passes per Discriminator pass, with the Discriminator update gated by `d_loss > 0.15`.
* **Opt-In Extensions (Default-Off):**
  * `recovery_output_activation`: `"sigmoid"` (default) or `"linear"` (required for return-feature logical loss).
  * `logical_loss_fn` / `logical_loss_weight`: default `None` / `0.0`; when `0.0`, the callback is skipped to preserve the exact baseline computation graph.
  * `joint_objective_arm`: `"A"` (default pass-through) through `"F"` for Phase 4.5 mechanistic ablations.
  * `recovery_input_skip`: `bool = False` (default); when `True`, adds zero-initialized `nn.Parameter(torch.zeros(input_features, hidden_dim))` `U` directly into Recovery logits: $\hat{x}_t = \sigma(W_r h_t^R + b_r + U s_t)$.
  * `diagnostic_observer`: optional read-only `StageDiversityObserver` isolated from global RNG and loss graphs.
* **Data Loading & Visualization:** `data_loading.py` reads explicit CSV files in source row order, preserves `stock_data.csv` duplicate `Adj_Close` removal, and fails closed on missing files. `metrics/visualization_metrics.py` was aligned with `main_timegan.py` (`random_state=42`, `output_dir="results"` defaults) without touching `timegan.py` or model behavior.

### 2.2 ACL-TSG Modules (`timegan/acl_tsg/`)
| Module | Responsibility |
|---|---|
| `rules.py` | `Rule`, `RuleKind` (`hard`/`soft`), `OHLCV_FIELDS`, `OHLCV_ORDER_RULES`, normalized hinge `evaluate_rule`, `cvar_upper_tail`, `violation_summary`, and `evaluate_ohlcv`. |
| `conflicts.py` | Interval-propagation `detect_conflicts`, ranked `recommend_resolutions`, and `verify_rule_change` over scalar OHLCV bounds and built-in ordering. |
| `projection.py` | Deterministic rowwise joint Euclidean `repair_ohlcv` over all 15 OHLC equality-block partitions + separate `Volume >= 0` clamp. |
| `return_preprocessing.py` | `ohlcv_to_return_features`, `prepare_return_splits` (train-only `StandardScaler`), `inverse_generated_sequences`, and `sample_initial_closes`. |
| `logical_loss.py` | Differentiable $C^1$ smooth-hinge `OHLCVLogicalLoss` with `LogicalLossConfig` on scaled return features (fixed weights; no adaptive scheduling). |
| `pipeline.py` | `ACLTSGConfig` and `run_acl_tsg`: conflict gate, return preprocessing, validation-based selection over `--logical-loss-weights`, raw vs. repaired evaluation, and JSON/CSV export. |
| `fidelity.py` | Phase 2 statistical & temporal fidelity suite: marginal W1/KS, return & level ACF (lags 1–5), rolling volatility, cross-feature correlations, flattened effective rank, and Ridge TRTR/TSTR utility. |
| `sequence_acf.py` | Boundary-safe pooled sequence-local lag-1 Close-return ACF (`sequence_lag1_acf_numpy`, `sequence_lag1_acf_torch`) with explicit `UndefinedACFError` on degenerate variance. |
| `joint_objective.py` | Term-level Phase 4.5 ablation masks (`A`–`F`) over adversarial, moment-matching, and supervised objective terms. |
| `training_diagnostics.py` | RNG-isolated `StageDiversityObserver` capturing checkpoints, fixed noise banks `A`/`B`, batch hashes, per-term gradient norms, cross-sequence and within-sequence diversity metrics. |

### 2.3 Prototype Web Interface (`backend/app/main.py`, `frontend/`)
* `backend/app/main.py` exposes `GET /`, `GET /api/health`, and `POST /api/datasets/upload` (validates CSV/TSV up to 500 MB, stores under `storage/uploads/`, returns shape, missing counts, and 5-row preview).
* `frontend/` (`index.html`, `script.js`, `style.css`) connects dataset upload to `/api/datasets/upload`; its rule cards, conflict tables/charts, generation progress, and analytics displays are static/mock client-side UI prototypes and are not connected to `timegan/acl_tsg`.

---

## 3. Dataset and Preprocessing Methodology

* **Primary Benchmark Dataset:** `timegan/data/stock_data.csv` (3,685 rows; Yahoo Finance GOOG reference). Duplicate `Adj_Close` is dropped in `data_loading.py`, leaving 5 canonical features: `Open`, `High`, `Low`, `Close`, `Volume` (the CSV contains no date column; source row order defines chronology). `timegan/data/energy_data.csv` is also present (UCI Appliances energy prediction reference).
* **Chronological Splitting (No Leakage):**
  * Training: first 70% (`2,579` rows, indices `0:2579`).
  * Validation: next 15% (`553` rows, indices `2579:3132`).
  * Held-out Test: final 15% (`553` rows, indices `3132:3685`).
  * In Phases 3.5 and 4.1–4.7, `pd.read_csv(..., nrows=3132)` explicitly ensures `held_out_test_rows_read == 0`.
* **Return-Feature Representation (`return_preprocessing.py`):**
  * Price features at step $t$: $r_{t,f} = \log(P_{t,f} / \text{Close}_{t-1})$ for $f \in \{\text{Open}, \text{High}, \text{Low}, \text{Close}\}$ (with row 0 referenced to its own `Close`), and $\log(1 + \text{Volume}_t)$.
  * **Scaling:** `StandardScaler` in `acl_tsg/pipeline.py` (Phase 2/3/3.5) and `MinMaxScaler(0, 1)` in Phases 4.1–4.7, always fitted on **training observations only**.
  * **Reconstruction:** Generated sequences are inverse-scaled and sequentially compounded from `initial_closes` sampled exclusively from `training_close` via a private seeded RNG (`np.random.default_rng`), never using validation or test prices.

---

## 4. Logical Constraints, Conflict Detection, Differentiable Loss, and Repair

### 4.1 Hard & Soft Rules (`acl_tsg/rules.py`)
Built-in OHLCV domain and ordering rules:
* Price positivity: `open`, `high`, `low`, `close` $\ge \text{price\_floor}$ (default `1e-12`).
* Volume nonnegativity: `volume` $\ge 0$.
* Ordering partial order: `low <= open`, `low <= close`, `low <= high`, `open <= high`, `close <= high`.

Per-rule violations are normalized by feature median scale and summarized with count, violation rate, invalid count, mean, max, `p50`/`p90`/`p95`/`p99`, and empirical upper-tail $\text{CVaR}_\alpha$ ($\alpha = 0.95$).

### 4.2 Conservative Conflict Checker (`acl_tsg/conflicts.py`)
`detect_conflicts` propagates scalar `ge`, `le`, and `between` bounds across the built-in OHLC partial order to classify rule sets as `SAT`, `UNSAT` (hard conflict), or `UNKNOWN` (unsupported feature/operator). Pipelines fail closed unless `status == SAT`. `recommend_resolutions` proposes non-mutating bound adjustments or softening (ordered by `Rule.priority`), and `verify_rule_change` rechecks full-set feasibility before acceptance.

### 4.3 Differentiable Logical Loss (`acl_tsg/logical_loss.py`)
`OHLCVLogicalLoss` evaluates generated scaled return tensors in PyTorch using a $C^1$ smooth-hinge penalty:
$$\psi_\tau(v) = \begin{cases} 0 & v \le 0 \\ \frac{v^2}{2\tau} & 0 < v < \tau \\ v - \frac{\tau}{2} & v \ge \tau \end{cases}$$
over normalized OHLC order violations, reconstructed `log_prices` against `log(price_floor)`, negative `log1p(Volume)`, and optional soft rules. Weights (`LogicalLossConfig`, `logical_loss_weight`) are **fixed**; validation selection in `pipeline.py` chooses among candidate weights including `0.0` with ties broken toward the smallest weight.

### 4.4 Deterministic Feasibility Repair (`acl_tsg/projection.py`)
For any finite OHLC tuple $y = (O, H, L, C)$ failing domain/order constraints, `repair_ohlcv` solves the exact rowwise Euclidean projection:
$$\min_{x \in \mathbb{R}^4} \|x - y\|_2^2 \quad \text{s.t.} \quad x_i \ge \text{price\_floor},\; L \le O,C,H,\; O,C \le H$$
by enumerating all 15 equality-block partitions of the 4 OHLC variables, computing clamped block means, rejecting infeasible candidates, and choosing the minimum-cost feasible tuple. Volume is clamped independently via $\max(\text{Volume}, 0)$. Already-feasible rows are copied unchanged, and non-finite inputs fail closed.

---

## 5. Summary of Experimental Phases & Final Conclusions

*(Full tables and metrics are documented in [EXPERIMENT_RESULTS.md](../research/EXPERIMENT_RESULTS.md).)*

1. **Stages 1–9 (Price-Level TimeGAN + Repair, 1 epoch, seed 42):** Raw baseline produced `14,196` violations across `4,368` rows; both coordinate-wise and joint least-squares projection reduced violations to `0`, with joint projection cutting squared OHLC movement roughly in half (`17.40M` vs. `34.66M`), though collapsing to `Low = Open = Close` on all 4,368 rows and showing severe level mismatch (`KS D = 1.0`).
2. **Phase 2 (Return Preprocessing, 5 epochs, `hidden_dim=8`, seed 42):** Return-feature modeling improved return-space W1 (`0.00708` on `close_log_return`) and reduced raw violations (`654` across `360` rows -> `0` post-repair), but price levels still drifted (`KS D = 1.0`), `TSTR` RMSE (`0.1265`) underperformed the zero-return reference (`0.0771`), lag-1 return ACF was overly persistent (`0.739` vs. `-0.0016` test), and flattened sequence effective rank was low (`4.105` vs. `19.937` test).
3. **Phase 3 & 3.5 (Differentiable Logical Loss, 1 epoch, seeds 17/42/73):** With `hidden_dim=4`, raw output already had `0` OHLCV violations at weight `0`, yielding `0/42` active logical-loss steps and `0` gradient ratio; validation selected weight `0.0` across all seeds.
4. **Phase 4.1 & 4.2 (Lag-1 ACF Calibration & Collapse Diagnosis, 10 epochs, seeds 17/42/73):** Fixed ACF regularization reduced mean validation ACF1 error (`0.5374` vs. `0.7599` at `7.1818` via seed 73) while worsening correlation discrepancy and TSTR RMSE. Phase 4.2 proved severe cross-sequence (`97.3–100%` near-neighbors `< 0.01` RMS, rank `1.50` vs. `12.51` validation) and within-sequence collapse (Close-return SD `0.0227` vs. `0.576` validation), resulting in a **NO-GO** for fixed ACF tuning.
5. **Phase 4.3 & 4.5 (Stage Diagnosis & Joint-Objective Ablations A–F):** Low output diversity was already present at untrained initialization (`100%` near-neighbors, rank `1.63`), with the clearest contraction during **joint training** (Generator projected rank `5.09 -> 1.38`). None of the single-term objective ablations (`B`–`F`) restored diversity.
6. **Phase 4.6 (Inference-Only Noise & Recovery Probe):** Ruled out complete noise disregard and endpoint sigmoid saturation, isolating **Recovery output-head amplitude attenuation** (projected finite-difference gain `~0.0065` vs. recurrent hidden gain `~0.047`) alongside upstream Generator/Supervisor rank contraction.
7. **Phase 4.7 (Recovery Input Skip, Seeds 17/42/73):**
   * Initial run under `.venv` (Python `3.11.9` / PyTorch `2.9.1+cpu`) failed the baseline parity gate at `batch_diagnostics[456]` (`joint_generator`, epoch 1) due to a 1-ULP float32 difference in `adversarial_raw`.
   * Re-running unchanged under Python `3.14.0` / PyTorch `2.13.0+cpu` / NumPy `2.5.0` passed all baseline parity, zero-skip, and paired-input gates across all 3 seeds.
   * **Final Intervention Outcome:** `recovery_input_skip=True` raised Recovery perturbation gain (`0.00669 -> 0.05508`) and output covariance trace (`3.10e-5 -> 2.00e-4`), **did not** restore sequence rank (`1.384 -> 1.245`), worsened average W1, correlation discrepancy, TSTR RMSE, and lag-1 ACF, and introduced `2,144` (seed 17) and `4,368` (seed 42) raw OHLCV violations (all repaired to `0` by `repair_ohlcv`).

### Final Research Decision
- Keep `recovery_input_skip=False` by default.
- Retain the original TimeGAN default configuration (`recovery_output_activation="sigmoid"`, `logical_loss_weight=0.0`, `joint_objective_arm="A"`, `recovery_input_skip=False`) as the recommended baseline, paired with `acl_tsg.projection.repair_ohlcv` when strict OHLCV feasibility is required.
- Conclude experimental work at Phase 4.7; no further training or tuning is warranted without addressing upstream Generator/Supervisor rank contraction and short-horizon/small-capacity training regimes.

---

## 6. Reproducibility & References

See [README.md](../../README.md) for environment setup and exact commands, [EXPERIMENT_RESULTS.md](../research/EXPERIMENT_RESULTS.md) for full tables, and [LIMITATIONS.md](../research/LIMITATIONS.md) for scope guardrails.

### References
1. Jinsung Yoon, Daniel Jarrett, and Mihaela van der Schaar. *Time-series Generative Adversarial Networks.* Neural Information Processing Systems (NeurIPS), 2019. Original codebase: https://github.com/jsyoon0823/TimeGAN.git
2. PyTorch 2 TimeGAN adaptation (`haufjan`, MIT License — [timegan/LICENSE](../../timegan/LICENSE)).
3. Stock dataset reference: https://finance.yahoo.com/quote/GOOG/history?p=GOOG
4. Energy dataset reference: http://archive.ics.uci.edu/ml/datasets/Appliances+energy+prediction
