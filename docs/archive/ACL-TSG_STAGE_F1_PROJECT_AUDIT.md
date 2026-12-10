# ACL-TSG Stage F1 — Complete Repository & System Audit

**Date:** 2026-12-09
**Authority:** Verified directly against source files in `C:\Users\balaj\ACL-TSG`, `timegan/results/stage_e_validation/stage_e_summary.json`, Stage A–E verification reports, and live test runs (`43` backend tests, `86` TimeGAN tests).

---

## 1. System Architecture Overview

ACL-TSG is organized as three integrated layers running locally on Windows CPU environments (`Python 3.11.9`, `PyTorch 2.9.1+cpu`):

| Layer | Directory / Entry Point | Authority & Verified Responsibilities |
|---|---|---|
| **ML & Constraint Engine** | `timegan/` (`timegan.py`, `acl_tsg/`) | Preserved PyTorch 2 TimeGAN baseline + opt-in return preprocessing, scalar rule validation, interval conflict propagation, fixed-weight smooth-hinge `OHLCVLogicalLoss`, 15-partition deterministic `repair_ohlcv`, fidelity/ACF metrics, and RNG-isolated `StageDiversityObserver`. |
| **Backend API & Persistence** | `backend/app/` (`main.py`, `db.py`, `schemas.py`, `csv_processor.py`, `job_runner.py`, `evaluator.py`) | FastAPI v2 REST service with `sqlite3` schema v2 persistence (`8` tables), thread-pooled CSV ingestion, single-worker cooperative-cancellable job runner, strict hard-rule enforcement gate, artifact resolver with path-traversal protection, Stage C/D evaluator + cross-job comparator, and read-only research phase + Stage E endpoints. |
| **Web Frontend** | `frontend/` (`index.html`, `script.js`, `style.css`, `vendor/chart.umd.min.js`) | Single-page offline-capable UI (`Chart.js v4.4.2` bundled locally) covering Dashboard, Dataset upload/validation/deletion, Rule CRUD/tolerances, Conflict scan + preview/apply fixes, Generator (`epochs=5, hidden_dim=8` default, strict checkbox, cancellation, bounded preview, 9 artifact links), Analytics (6 interactive diagnostic charts, correlation heatmaps, within-run & cross-job comparison, Stage E benchmark + historical Phase 2–4.7 views), and Experiments reproducibility. |

---

## 2. Verified Implementation Inventory (Module by Module)

### 2.1 ML Engine (`timegan/timegan.py` & `timegan/acl_tsg/`)
- **TimeGAN Baseline (`timegan/timegan.py`):** `Embedder`, `Recovery`, `Generator`, `Supervisor`, and `Discriminator` (GRU/LSTM). Three training phases: Embedder/Recovery MSE reconstruction (`10 * sqrt(MSE)`), Supervisor latent one-step MSE prediction, and joint training (`2` G/S + E/R updates per D update gated by `d_loss > 0.15`). Preserves baseline defaults (`recovery_output_activation="sigmoid"`, `logical_loss_weight=0.0`, `joint_objective_arm="A"`, `recovery_input_skip=False`).
- **Rule Engine (`acl_tsg/rules.py`):** `Rule` dataclass (`ge`, `le`, `between`), built-in `OHLCV_ORDER_RULES` (`low <= open`, `low <= close`, `low <= high`, `open <= high`, `close <= high`) + positive domain (`price_floor = 1e-12`) + `volume >= 0`, empirical upper-tail `CVaR` (`alpha=0.95`), normalized violation counts/rates.
- **Conflict Analyzer (`acl_tsg/conflicts.py`):** Conservative fixed-point interval propagation (`2 * |R| + 2` passes) classifying rule sets as `SAT`, `UNSAT` (`hard_conflict`), or `UNKNOWN` (unsupported operators/features). Generates non-mutating `adjust_bound` / `change_to_soft` recommendations ranked by `Rule.priority`, plus `verify_rule_change` full-set verification. **Not** a general SMT/SAT solver.
- **Return Preprocessing (`acl_tsg/return_preprocessing.py`):** Chronological `train / validation / test` splitting (`70% / 15% / 15%`), `log(P_t / Close_{t-1})` price returns and `log1p(Volume)` features, training-only `StandardScaler`, deterministic `sample_initial_closes()` from training closes only, and `inverse_generated_sequences()`.
- **Differentiable Logical Loss (`acl_tsg/logical_loss.py`):** Fixed-weight $C^1$ smooth hinge (`smooth_hinge_tau = 0.1`) penalizing scaled OHLC order violations, reconstructed price floor (`log(price_floor)`), negative `log1p(volume)`, and **enabled soft scalar rules** (`OHLCV_FIELDS`, `{ge, le, between}`). Uses fixed weights selected once on validation; **no adaptive primal-dual multiplier scheduling exists**.
- **Deterministic Repair (`acl_tsg/projection.py`):** Exact rowwise Euclidean L2 projection of `(O, H, L, C)` across all 15 equality-block partitions (`_OHLC_PARTITIONS`), plus independent `max(Volume, 0)` clamp. Preserves already-feasible rows unchanged.
- **Pipeline (`acl_tsg/pipeline.py`):** `ACLTSGConfig` (unit-test defaults `epochs=1, hidden_dim=4, num_layers=2, batch_size=128`) and `run_acl_tsg()` enforcing conflict gate (`SAT` required), validation-only candidate weight selection, separate `baseline_generated`, `repaired_generated`, `acl_generated`, `acl_repaired` exports, `configuration.json`, `scaler_information.json`, `comparison_report.json`, and `logical_loss_*.json`.

### 2.2 Backend & Database (`backend/app/`)
- **SQLite Schema v2 (`db.py`):** `schema_migrations`, `datasets`, `dataset_metadata`, `rules`, `conflict_scans`, `generation_jobs`, `generation_results`, `experiment_history` with foreign keys (`ON DELETE RESTRICT` on `generation_jobs.dataset_id` blocking accidental deletion of referenced datasets), project-relative artifact path resolution + legacy migration support, and path-traversal rejection.
- **CSV Processor (`csv_processor.py`):** Validates OHLCV numeric columns (`Open, High, Low, Close, Volume`), rejects non-numeric/boolean values, handles optional `Date`/`Timestamp` chronological sorting + duplicate timestamp warnings, detects non-OHLCV CSVs (`energy_data.csv` rejected cleanly).
- **API Endpoints (`main.py` — `31` routes total):**
  - UI & Health: `GET /`, `GET /style.css`, `GET /script.js`, `GET /api/status`, `GET /api/health`
  - Datasets: `POST /api/datasets/upload` (thread-pooled), `POST /api/datasets/load-sample`, `GET /api/datasets`, `GET /api/datasets/{dataset_id}`, `GET /api/datasets/{dataset_id}/dependencies`, `DELETE /api/datasets/{dataset_id}`
  - Rules & Conflicts: `GET /api/rules`, `POST /api/rules` (create/upsert), `DELETE /api/rules/{rule_id}`, `POST /api/conflicts/scan`, `GET /api/conflicts/scans`, `GET /api/conflicts/scans/{scan_id}`, `POST /api/conflicts/verify`
  - Jobs & Evaluation: `POST /api/jobs`, `GET /api/jobs`, `GET /api/jobs/{job_id}`, `POST /api/jobs/{job_id}/cancel` (queued immediate + cooperative phase checkpoints during training), `GET /api/jobs/{job_id}/preview`, `GET /api/jobs/{job_id}/artifacts/{artifact_key}`, `GET /api/jobs/{job_id}/evaluation`, `GET /api/compare`, `GET /api/compare/export`
  - Research & History: `GET /api/experiments`, `GET /api/experiments/{experiment_id}`, `GET /api/research/phases`, `GET /api/research/stage-e`
- **Evaluator (`evaluator.py`):** Computes leak-free marginal return/level W1 & KS, aligned histograms, sequence & within-sequence ACF, rolling volatility W1, return/level correlation heatmaps & MAE, 2D PCA & joint 2D t-SNE projections, `cross_sequence_diversity` (`effective_covariance_rank`, `total_variance`, `pairwise_rms_distance`, `near_duplicate_rate_001`), Stage D `collapse_type` (`amplitude_collapse` vs `low_rank_structural` vs `severe_constant_collapse`), `close_level_w1`, Ridge TSTR vs TRTR predictive utility, built-in vs user hard/soft vs unsupported rule separation, and cross-job compatibility checks. Missing metrics always serialize as `None` / `"Unavailable"`, never `0`.

---

## 3. Verified Non-Features & Honest Boundaries (What Is NOT Implemented)

1. **No Adaptive Loss Weighting / Primal-Dual Multiplier Scheduling:** Only fixed weights or validation-selected discrete candidates (`--logical-loss-weights`) exist.
2. **No Full SMT/SAT Solving or Custom Hard-Rule Projection:** Custom hard rules block conflicting sets during `detect_conflicts` and reject unsupported operators/features under `strict_rule_enforcement=True`, and are evaluated post-generation, but `repair_ohlcv` projects only built-in OHLC order + price floor + `Volume >= 0`.
3. **No Mid-Batch Torch Cancellation Interrupt:** `POST /api/jobs/{job_id}/cancel` stops queued jobs immediately and halts running jobs safely between pipeline phases (e.g., before ACL candidate fits/post-processing), never during an in-flight `TimeGAN.fit()` PyTorch loop, while preventing stale worker completion overwrites via atomic DB guards.
4. **No Confirmed Fidelity/Utility Superiority Over Baseline TimeGAN:** Verified across Stage E (`N = 5` paired seeds on `stock_data.csv`): ACL-TSG improves soft-rule compliance slightly pre-repair (`4/4` active seeds) at `~6.9%` per-fit runtime overhead, while `effective_covariance_rank` (`~3.99` vs `19.94` real test), close `ACF(1)`, `return_mean_w1`, and `TSTR` utility show zero confirmed advantage.
5. **Single Financial Dataset Scope & Short CPU Budgets:** Only `stock_data.csv` (`3,685` daily OHLCV rows without date column) is validated; multi-market generalization and GPU high-epoch regimes remain untested.
