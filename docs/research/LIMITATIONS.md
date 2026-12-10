# Known Limitations, Non-Claims, and Future Work

## 1. Methodological & Implementation Scope

* **No Adaptive Multiplier Scheduling:** `OHLCVLogicalLoss` (`timegan/acl_tsg/logical_loss.py`) uses **fixed** penalty weights (`LogicalLossConfig`, `logical_loss_weight`). Candidate weights are chosen once on validation in `acl_tsg/pipeline.py`. There is no primal-dual / Lagrangian multiplier update, $\lambda/\rho$ schedule, or priority-weighted adaptive gradient balancing (`Rule.priority` is used only for conflict resolution ranking).
* **Conservative Conflict Checker (Not a General SMT Solver):** `acl_tsg/conflicts.py` performs bound propagation over scalar `ge`, `le`, and inclusive `between` rules on `open`, `high`, `low`, `close`, `volume` and their built-in partial order. Any unsupported feature or operator returns `FeasibilityStatus.UNKNOWN` and blocks training.
* **Feasibility Repair Does Not Imply Fidelity:** `acl_tsg/projection.py` guarantees per-row satisfaction of supported OHLCV domain and ordering constraints in squared Euclidean distance, with `Volume` clamped independently to $\ge 0$. It has no temporal smoothness or distributional objective and can produce boundary equalities (`Low = Open = Close` in Stage 9).
* **Web UI & Live CPU Demonstration Scope:** The FastAPI backend (`backend/app/main.py`, `db.py`, `csv_processor.py`, `job_runner.py`) connects to `acl_tsg.pipeline.run_acl_tsg` with bounded single-job CPU concurrency (`max_active_jobs=1`) and demonstration defaults (`epochs=1`, `sequence_length=8`, `hidden_dim=8`, `recovery_input_skip=False`). Live demonstration jobs report constraint validation, repair counts, per-feature summary stats, and execution times, while offline Phase 2 statistical/predictive metrics (`Wasserstein-1`, `TSTR RMSE`, `Effective Covariance Rank`) are marked `Not available` rather than estimated. Custom `hard` rules are checked during conflict scanning (`can_train`), whereas `ACLTSGConfig` only passes custom `soft` rules to `OHLCVLogicalLoss` alongside built-in OHLCV repair.

## 2. Experimental & Statistical Limitations

* **Preliminary Compute & Capacity Budgets:**
  * Stages 1–9 (`1` epoch), Phase 2 (`5` epochs, `hidden_dim=8`), Phase 3.5 (`1` epoch, `hidden_dim=4`), and Phases 4.1–4.7 (`10` epochs/stage, `hidden_dim=4`, `seq_len=8`, `num_layers=2`, `batch_size=128`) are short-budget CPU runs where training losses had not converged.
* **Persistent Temporal & Cross-Sequence Diversity Collapse:**
  * Across Phases 4.1–4.7, generated sequences remain low-rank (`~1.25–1.59` vs. `12.51–12.55` for disjoint validation chunks) with severely compressed within-sequence Close-return standard deviation (`~0.002–0.055` of training SD vs. `0.576` validation) and excessive lag-1 persistence (`0.72–0.99` vs. `0.124` validation).
* **Negative Intervention Results:**
  * Fixed logical-loss weighting (Phase 3.5) had zero active training steps because baseline `hidden_dim=4` outputs already produced zero raw violations.
  * Fixed lag-1 ACF regularization (Phase 4.1–4.2) did not restore temporal diversity and degraded correlation/utility metrics.
  * Joint-objective term ablations `B`–`F` (Phase 4.5) did not prevent rank contraction.
  * Recovery input skip (`recovery_input_skip=True`, Phase 4.7) increased perturbation gain (`0.0067 -> 0.0551`) and covariance trace (`3.10e-5 -> 2.00e-4`), but reduced effective rank (`1.384 -> 1.245`), degraded average W1, correlation discrepancy, and TSTR RMSE, and introduced raw OHLCV violations in seeds 17 and 42. It is therefore kept **disabled by default**.
* **Dataset & Chronology Constraints:**
  * `timegan/data/stock_data.csv` has no date column; chronological splits rely on CSV source row order.
  * Phases 3.5 and 4.1–4.7 intentionally left the final 15% held-out test split (`553` rows) unread; their metrics reflect validation references only.
* **Runtime Sensitivity for Bitwise Reproducibility:**
  * Exact bitwise parity with Phase 4.3 checkpoints requires Python `3.14.0`, PyTorch `2.13.0+cpu`, and NumPy `2.5.0`; PyTorch `2.9.1+cpu` differs by 1 float32 ULP in `adversarial_raw` at joint epoch 1.

## 3. Explicit Non-Claims

The repository and experiments **do not** support claims of:
- Adaptive conflict-aware multiplier scheduling during TimeGAN training.
- Improved overall synthetic fidelity, predictive utility, or temporal diversity from `recovery_input_skip`, fixed ACF penalties, or deterministic OHLCV repair.
- Statistical fidelity, predictive utility, or temporal diversity metrics inside live single-epoch web demonstration runs (where Phase 2 offline metrics remain uncomputed and shown as `Not available`).
- Held-out test performance for Phases 3.5–4.7.

## 4. Future Work

1. **Address Upstream Rank Contraction & Capacity:** Evaluate wider hidden dimensions (`hidden_dim >= 24`), longer horizons (`seq_len >= 24`), non-overlapping or stride-matched windows, and full training budgets once compute permits, using held-out test data only after configuration lock.
2. **True Adaptive Primal-Dual Training:** Implement a genuine Lagrangian multiplier update with dual ascent/damping over hard/soft constraint residuals if moving beyond post-generation projection.
3. **Optional Post-Job Fidelity Evaluation & Multi-Worker Queueing:** Add optional background execution of `evaluate_phase2_fidelity` on completed demonstration outputs when compute allows.
