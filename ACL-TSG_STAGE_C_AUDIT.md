# ACL-TSG — Stage C Phase 1: Read-Only Research & Evaluation Audit

**Audit Date:** 2026-12-08
**Baseline Commit:** `ca45287d5db06dced5a974cea242e692edfe59e0` (`master`)
**Scope:** Strictly read-only audit of evaluation modules, generation pipeline, artifact storage, SQLite experiment history, and frontend Analytics prior to Stage C implementation.

---

## 1. Existing Evaluation & Metric Modules Inspected

### A. [timegan/acl_tsg/fidelity.py](file:///C:/Users/balaj/ACL-TSG/timegan/acl_tsg/fidelity.py)
- **Implemented capabilities:**
  - `transition_features()` / `sequence_transition_groups()`: Computes 5 return-space transition features (`open_log_return`, `high_log_return`, `low_log_return`, `close_log_return`, `volume_log_change`) within sequence/split boundaries (omitting row 0 of each synthetic sequence because per-sequence random anchors are not stored).
  - `feature_summary()`: `count`, `mean`, `standard_deviation_population`, `minimum`, `q01`, `q05`, `median`, `q95`, `q99`, `maximum`, `skewness`, `excess_kurtosis`.
  - `compare_distributions()` / `distribution_comparisons()`: Empirical 1D `wasserstein_1` (`scipy.stats.wasserstein_distance`) and `ks_d` (`scipy.stats.ks_2samp`).
  - `rolling_volatility_groups()`: Rolling window population SD within sequence/split boundaries (`window >= 2`).
  - `autocorrelation_by_feature()`: Pooled within-group Pearson autocorrelation across `lag_1..lag_max`.
  - `correlation_matrix()` / `correlation_difference()`: Pearson cross-feature correlation matrices and off-diagonal mean/max absolute differences.
  - `temporal_diversity()`: Standardized flattened return-window `effective_covariance_rank`, `effective_rank_fraction`, and `mean_standardized_adjacent_transition_distance` (mean/scale supplied from training split only).
  - `ridge_predictive_utility()` / `zero_return_predictive_utility()`: Leak-free one-step forecasting benchmark (`Ridge(alpha=1.0)`, `StandardScaler` fit on training source only) measuring TRTR (`real_training -> real_test`), TSTR (`synthetic -> real_test`), and `zero_return_reference` (`mae`, `rmse`, `rmse_over_test_standard_deviation`, `r2`).
  - `evaluate_phase2_fidelity()`: Evaluates `real_training`, `real_test`, `synthetic_baseline`, and `synthetic_repaired`.
- **Identified limitations:**
  1. Accepts only two synthetic collections (`baseline_sequences`, `repaired_sequences`) — cannot evaluate optional `acl_sequences` / `acl_repaired_sequences` in one pass.
  2. Strict validation fails via `ValueError` on short sequences (`sequence_length <= 5` breaks default `volatility_window=5` / `predictive_context=3`) or constant/tiny splits (`< 2` train/test examples in `ridge_predictive_utility`), rather than marking affected metric blocks `unavailable` with reasons.
  3. Lacks near-duplicate / nearest-neighbor mode-collapse metrics (`exact_unique_sequences`, `pairwise_rms_distance`, `nearest_neighbor_rms_distance`, near-duplicate threshold rates).
  4. Does not return downsampled histogram/ECDF bins, PCA/t-SNE coordinates, or user hard/soft rule summaries.

### B. [timegan/acl_tsg/training_diagnostics.py](file:///C:/Users/balaj/ACL-TSG/timegan/acl_tsg/training_diagnostics.py)
- **Implemented capabilities:**
  - `cross_sequence_diversity()`: Flattened standardized return transitions with `exact_unique_sequences`, `exact_duplicate_sequences`, pairwise RMS distance summary (`mean`, `std`, `minimum`, `p05`, `median`, `p95`, `maximum`), nearest-neighbor RMS distance summary, near-duplicate rates at thresholds `(0.005, 0.01, 0.02, 0.05)`, position feature variance, and tolerance-guarded `_effective_rank` (`"DEFINED"` / `"UNDEFINED"`).
- **Limitations:** Only coupled to `TrainingObserver` during diagnostic ablation runs; not wired into live backend job evaluation.

### C. [timegan/acl_tsg/sequence_acf.py](file:///C:/Users/balaj/ACL-TSG/timegan/acl_tsg/sequence_acf.py)
- **Implemented capabilities:** `close_returns_from_ohlcv_sequences()` and `sequence_lag1_acf_numpy()` with explicit variance tolerance (`1e-12`), `zero_variance_sequence_count`, and `undefined_reason` reporting instead of dividing by zero.

### D. [timegan/metrics/visualization_metrics.py](file:///C:/Users/balaj/ACL-TSG/timegan/metrics/visualization_metrics.py)
- **Implemented capabilities:** `low_dimensional_representation()` (2D `PCA` fit on `data_ori` + joint `TSNE`, capped at `min(1000, len(ori), len(gen))`) and Matplotlib PNG export (`plot_distribution_estimate()`).
- **Critical limitations:**
  1. Averages directly across features (`np.mean(data_ori, axis=2)` at lines 42–43). On unscaled OHLCV arrays, `Volume` (e.g. `1e3–1e7`) overwhelms OHLC prices (`~100`), distorting both PCA and t-SNE unless standardized or computed in return space first.
  2. Outputs static Matplotlib PNGs and prints `TSNE(..., verbose=1)` to stdout rather than returning bounded JSON coordinates for interactive frontend charts.
  3. Fails with `ValueError` if fewer than 2 samples exist or sequence lengths differ.
  4. Backup duplicate file [timegan/metrics/visualization_metrics_backup.py](file:///C:/Users/balaj/ACL-TSG/timegan/metrics/visualization_metrics_backup.py) exists in `timegan/metrics/`.

### E. [timegan/metrics/discriminative_metrics.py](file:///C:/Users/balaj/ACL-TSG/timegan/metrics/discriminative_metrics.py) & [timegan/metrics/predictive_metrics.py](file:///C:/Users/balaj/ACL-TSG/timegan/metrics/predictive_metrics.py)
- **Implemented capabilities:** Post-hoc 1-layer PyTorch GRU discriminator (`abs(0.5 - acc)`, `2000` iterations) and predictor (`L1Loss`, `5000` iterations).
- **Critical limitations:**
  1. Unseeded (`train_test_split` and PyTorch optimizer/init have no seed parameter -> non-reproducible across runs).
  2. `2000`/`5000` iterations make CPU execution too slow for interactive web jobs.
  3. `Predictive.forward()` ends with `nn.Sigmoid()` and predicts only the last feature (`dim - 1`) — valid only for `[0, 1]` MinMax-scaled inputs, invalid for raw OHLCV or signed z-scored return transitions.
  4. `Discriminator.fit()` calls `train_test_split(x, x_hat, test_size=0.2)`, raising `ValueError` whenever `len(ori_data) != len(generated_data)`.

### F. [timegan/acl_tsg/return_preprocessing.py](file:///C:/Users/balaj/ACL-TSG/timegan/acl_tsg/return_preprocessing.py)
- Fits `StandardScaler` on chronological training split only (`prepare_return_splits`), reconstructing OHLCV from log returns anchored on sampled training `Close` prices (`inverse_generated_sequences`, `sample_initial_closes`).

### G. [timegan/scripts/evaluate_phase2_fidelity.py](file:///C:/Users/balaj/ACL-TSG/timegan/scripts/evaluate_phase2_fidelity.py) & [evaluate_statistical_fidelity.py](file:///C:/Users/balaj/ACL-TSG/timegan/scripts/evaluate_statistical_fidelity.py)
- `evaluate_phase2_fidelity.py` runs `evaluate_phase2_fidelity()` offline on disk artifacts and generates Matplotlib PNG plots; never invoked by `backend/app/job_runner.py`.
- `evaluate_statistical_fidelity.py` duplicates distribution distance, correlation, lag-1 autocorrelation, and validation calculations separately from `acl_tsg/fidelity.py`.

---

## 2. Generation Pipeline, Storage, Experiment History & Frontend Analytics Inspection

### A. Live Generation Pipeline ([backend/app/job_runner.py](file:///C:/Users/balaj/ACL-TSG/backend/app/job_runner.py))
- Invokes `run_acl_tsg(run_config)` (`timegan/acl_tsg/pipeline.py`), which computes:
  - Baseline & repaired generated CSVs (`baseline_generated.csv`, `repaired_generated.csv`), and optional ACL CSVs (`acl_generated.csv`, `acl_repaired.csv`) when `logical_loss_weights` has `>= 2` candidates including `0.0`.
  - Built-in OHLCV rule counts (`rule_counts_baseline`, `rule_counts_repaired`), repair delta impact (`repair_impact`), per-feature mean/std/min/max (`features`), soft rule summaries, and optional `logical_loss_selection.json` / `logical_loss_history.json`.
- Stage A added `evaluate_rules_on_csv()` and `constraint_breakdown` (built-in OHLCV, user hard, user soft, unsupported).
- **Gap:** Live jobs do **not** run `acl_tsg.fidelity`, diversity/mode-collapse diagnostics, TSTR/TRTR predictive utility, correlation/autocorrelation comparisons, PCA/t-SNE projections, or Baseline-vs-ACL comparison summaries.

### B. SQLite Storage & Reproducibility ([backend/app/db.py](file:///C:/Users/balaj/ACL-TSG/backend/app/db.py), [backend/app/main.py](file:///C:/Users/balaj/ACL-TSG/backend/app/main.py))
- `datasets` stores SHA-256, schema stats, and relative `stored_path`; `generation_jobs` stores `config_json`, `conflict_scan_id`, `output_dir`; `generation_results` stores CSV/JSON relative paths and `summary_json`; `experiment_history` stores `summary_metrics_json` and relative `artifact_dir`.
- **Gaps:**
  1. Evaluation metrics are not persisted in a dedicated evaluation artifact/record tied to `dataset_id + sha256`, `generation_config`, `seed`, `evaluation_config`, and `software_versions`.
  2. No side-by-side comparison endpoint (`same job baseline vs ACL`, or `two saved jobs` with strict compatibility metadata check).
  3. No UI/API workflow to reproduce/clone a past experiment's configuration into the Generator.
  4. **Path leak to fix:** `_collect_historical_research_phases()` in [backend/app/main.py](file:///C:/Users/balaj/ACL-TSG/backend/app/main.py#L251) exposes `str(p2_path)` (local Windows absolute paths like `C:\Users\balaj\ACL-TSG\timegan\results\...`) to `GET /api/research/phases` and [frontend/script.js](file:///C:/Users/balaj/ACL-TSG/frontend/script.js).

### C. Frontend Analytics Page ([frontend/index.html](file:///C:/Users/balaj/ACL-TSG/frontend/index.html), [frontend/script.js](file:///C:/Users/balaj/ACL-TSG/frontend/script.js))
- Displays live job summary cards (including Stage B constraint breakdown), per-feature `Mean Abs Change` bar chart (`#demoFeatureChart`), and hardcodes `"Return W1 / TSTR / Effective Rank: Not available"`, followed by static historical Phase 2 / 4.7 summaries.
- Missing all data-driven live charts required by Stage C Phase 3 & Phase 4 (distributions, correlation heatmaps, autocorrelation lag curves, PCA/t-SNE scatter plots, OHLCV sequence comparisons, mode-collapse diagnostics, and Baseline-vs-ACL comparison tables).

---

## 3. Duplicated Calculations Found

| Concept | Duplicated Locations | Behavioral Differences |
| --- | --- | --- |
| **Effective covariance rank** | `fidelity.py#L254-L261` vs `training_diagnostics.py#L44-L59` | `fidelity.py` checks `eigenvalues > 0` without variance tolerance (`1e-12`); `training_diagnostics.py` returns `DEFINED`/`UNDEFINED` using `variance_tolerance * 1e-3`. |
| **Within-sequence lag ACF** | `fidelity.py#L177-L195`, `sequence_acf.py#L64-L119`, `evaluate_statistical_fidelity.py#L112-L140`, `training_diagnostics.py#L152-L169` | `evaluate_statistical_fidelity.py` returns `0.0` on zero variance instead of `None`/`UNDEFINED`; `fidelity.py` & `sequence_acf.py` return `None`. |
| **Distribution distance / Correlation / Validation** | `fidelity.py` vs `evaluate_statistical_fidelity.py` | Pre-Phase-2 script `evaluate_statistical_fidelity.py` re-implements W1, KS, Pearson corr, and `evaluate_ohlcv` helpers independently of `fidelity.py`. |
| **Transition conversion** | `return_preprocessing.py#L29-L60` vs `fidelity.py#L47-L62` | Both compute log OHLC relative to prior `Close` + log volume, but `return_preprocessing.py` retains row 0 (self-referenced) for training splits while `fidelity.py` drops row 0 cleanly for saved sequence comparisons. |

---

## 4. Capability Mapping: Existing vs. Missing

| Stage C Requirement | Existing Capability | Missing Capability / Target Implementation |
| --- | --- | --- |
| **Marginal statistical fidelity** (mean, variance, quantiles, W1, KS) | `fidelity.feature_summary`, `compare_distributions` | Structured JSON output per candidate (`baseline`, `repaired`, `acl`, `acl_repaired`), histogram/ECDF bins for frontend plotting, NaN/short-series resilience. |
| **Temporal autocorrelation & rolling volatility** | `fidelity.autocorrelation_by_feature`, `rolling_volatility_groups`, `sequence_acf` | Exposed cleanly for lags `1..max_lag` with `None` + explicit reason when sequence length < lag+1 or zero variance. |
| **Cross-feature correlation** | `fidelity.correlation_matrix`, `correlation_difference` | Interactive frontend heatmap rendering + baseline vs ACL off-diagonal error deltas vs `real_test` / `real_training`. |
| **Sequence behavior & Diversity / Mode collapse** | `fidelity.temporal_diversity` + `training_diagnostics.cross_sequence_diversity` | Unified call combining `effective_covariance_rank`, `exact_unique_sequences`, pairwise/NN RMS distances, and near-duplicate threshold rates with `DEFINED`/`UNDEFINED` states. |
| **Predictive utility (TSTR / TRTR)** | `fidelity.ridge_predictive_utility`, `zero_return_predictive_utility` | Exposed to live evaluation with train-only scaling, TRTR/TSTR/Zero-return benchmark, and bounded insufficient-data handling (`unavailable` status instead of crash). |
| **Built-in & User rule compliance** | Stage A `evaluate_rules_on_csv` + `constraint_breakdown` | Integrated directly into unified Stage C evaluation report across `baseline`, `repaired`, `acl`, `acl_repaired`. |
| **PCA & t-SNE projections** | `metrics/visualization_metrics.py` (unscaled `np.mean(..., axis=2)`, PNGs only) | Leak-free standardized return-transition (or standardized flattened sequence) 2D PCA & joint t-SNE returning bounded JSON scatter coordinates for Chart.js. |
| **Baseline vs ACL-TSG comparison** | `run_acl_tsg` saves `acl_*` + `logical_loss_selection.json` | Automated side-by-side comparison metrics & deltas (`ACL - Baseline` / `Repaired - Baseline`) within a run AND across two compatible jobs with explicit compatibility checks. |
| **Experiment reproducibility** | `experiment_history` stores `summary_metrics_json` & `artifact_dir` | Evaluation config, dataset SHA-256 fingerprint, software versions, relative artifact references, persistent `evaluation_report.json`, and UI Reproduce/Inspect workflow. |
| **Path privacy in Research API** | `main.py` `_collect_historical_research_phases` uses `str(p2_path)` | Convert `artifact_path` in `/api/research/phases` to repo-relative POSIX paths (never leaking `C:\Users\...`). |

---

## 5. Safe CPU Architecture Plan for Stage C

1. **Preserve existing core files:** Keep `timegan/timegan.py`, `timegan/acl_tsg/pipeline.py`, `timegan/acl_tsg/logical_loss.py`, `timegan/acl_tsg/projection.py`, and `timegan/acl_tsg/fidelity.py` semantics unchanged (additive evaluation module in `backend/app/evaluator.py` + thin wrappers reusing `acl_tsg.fidelity`, `training_diagnostics.cross_sequence_diversity`, and `acl_tsg.rules`!).
2. **Bounded CPU runtime:** Evaluation runs post-generation using vectorized NumPy/SciPy/scikit-learn operations (`Ridge`, `PCA`, `TSNE` bounded at `<= 250` sequences per group on CPU in ~0.3–1.5s) — avoiding unseeded 2,000/5,000-epoch post-hoc PyTorch GRU training by default while documenting that predictive utility uses the fixed leak-free `Ridge` TSTR/TRTR protocol (`acl_tsg.fidelity`).
3. **Storage:** Save full evaluation JSON per job as `output/evaluation_report.json` (served via artifact key `evaluation` and evaluation endpoints) + lightweight reproducibility summary in SQLite (`evaluation_json` / `experiment_history`), avoiding storing large CSVs or coordinate blobs inside SQLite rows where possible or bounding coordinate points (`<= 250` points per series).
