# ACL-TSG Stage D1 — Read-Only Mode-Collapse Diagnosis Report

**Date:** 2026-12-09
**Scope:** Read-only root-cause investigation of Stage C diversity warnings (`near_duplicate_rate_001 = 1.0`, `effective_covariance_rank = 1.4239`, `mode_collapse_risk = "high"`, `sequence_acf1_mean = 0.9978`, `tstr_close_rmse = 0.01910`) across existing code, historical Phase 2–4.7 artifacts, Stage C run `job_2c6734ee9b81`, and isolated CPU diagnostic probes.

---

## 1. Executive Summary

The `100%` near-duplicate rate and `1.4239` effective covariance rank observed in Stage C run `job_2c6734ee9b81` are **genuine collapse in that configuration, not a metric bug** (`total_variance = 0.000173` vs `17.8921` on `real_test`, a `~103,000x` variance deficit; mean nearest-neighbor RMS distance `0.000249` vs `0.508361` on `real_test`).

However, controlled factorial probes prove this extreme collapse is **primarily an undertraining artifact of the `epochs=1, hidden_dim=4` demonstration setting**, compounded by **structural rank contraction** present even in longer baseline TimeGAN runs:

1. **Confirmed Primary Cause of `100%` Near-Duplicate Collapse (`epochs=1` Undertraining):** Leaving `epochs=1, hidden_dim=4` stops `Embedder/Recovery` after 81 batches (`loss_e = 10.0468 -> 9.8470`), yielding near-constant Recovery outputs (`pairwise_rms = 0.00269`). Training the exact same model for `5` epochs with `hidden_dim=8` lowers `near_duplicate_rate_001` from **`100.0%` -> `0.0%`**, raises `pairwise_rms_distance` from **`0.00269` -> `1.1069`** (matching `real_test = 0.9644`), improves `return_mean_w1` **`0.05506` -> `0.01124`** (`-79.6%`), and reproduces Phase 2's rank **`4.0928`**.
2. **Confirmed Secondary Structural Limitation (`rank ~4.09 vs 19.94`, `ACF(1) ~0.74 vs -0.003`):** Even at `epochs=5, hidden_dim=8` with zero near-duplicates (`0%`), covariance rank plateaus near `4.1` and lag-1 close return ACF stays near `0.74`. Phase 4.2, 4.3, and 4.6 already confirmed across seeds 17/42/73 (`epochs=10`) that TimeGAN's two-moment generator loss (`g_loss_v`) matches marginal diagonal std/mean without enforcing full multi-feature temporal covariance, and joint training contracts G/S/R rank while Recovery attenuates amplitude.
3. **Confirmed Non-Causes (Cleared by Evidence):** Chronological splitting, training-only `StandardScaler`, `sample_initial_closes` anchoring, `volume` clamping (`0` rows clamped across all inspected runs), and `repair_ohlcv` projection (`rank 4.1052 -> 4.0928`, fixing `654` built-in violations) do **not** cause collapse.

---

## 2. Verified Metric Definitions

Inspected `timegan/acl_tsg/training_diagnostics.py` (`cross_sequence_diversity`, `_effective_rank`, `_distance_summary`), `timegan/acl_tsg/sequence_acf.py` (`sequence_lag1_acf_numpy`), `timegan/acl_tsg/fidelity.py`, and `backend/app/evaluator.py`:

- **Flattened Return-Transition Vectors:** Each `(T, 5)` OHLCV sequence is converted independently via `transition_features()` into `(T - 1, 5)` log-return / log1p-volume steps (`35` dimensions when `T = 8`), standardized strictly by `real_training` `mean` and `scale`, and flattened to `(N, 35)`. No pair ever crosses a sequence boundary.
- **Pairwise & Nearest-Neighbor RMS Distance:** Euclidean `pdist` / `cdist` divided by `sqrt(dimensions)` (`sqrt(35)`), giving scale-normalized distance in training standard-deviation units. `near_duplicate_thresholds["0.01"]["near_neighbor_sequence_rate"]` is the fraction of sequences whose nearest neighbor is `<= 0.01` SD units away.
- **Effective Covariance Rank (`_effective_rank`):** `exp(-sum(p_i * log(p_i)))` over normalized non-negative eigenvalues `lambda_i` of the `(35, 35)` empirical covariance matrix (returns `UNDEFINED` if `total_variance <= 1e-12`). Maximum theoretical rank for `T = 8, F = 5` is `35`.
- **Missing-Value Handling:** `extract_candidate_summary` and `_assess_mode_collapse` preserve `None` (`"unavailable"`) when keys, variances, or counts are absent or non-finite, never substituting `0.0`.

---

## 3. Dataset and Preprocessing Findings (`stock_data.csv`)

- **Partitioning & Scaler Fit (`timegan/acl_tsg/return_preprocessing.py`):** `3,685` rows split chronologically into `2,579` training (`2,572` windows), `553` validation (`546` windows), and `553` test (`546` windows). `StandardScaler` is fit strictly on `train_raw`.
  - Training return mean: `[0.001341, 0.012218, -0.010503, 0.000926, -0.001362]`
  - Training return scale: `[0.012484, 0.016297, 0.017122, 0.020399, 0.389493]`
- **Non-Stationary Level Drift Explains Raw `level_mean_w1` (~1.56M):** Because `sample_initial_closes()` anchors prices strictly on training closes (`~283` USD) without leaking test closes (`~1,000+` USD in the final 15% of `stock_data.csv`), raw price level W1 is `~755` USD and raw share Volume W1 is `~7,806,920` shares on `ep5_h8_norules`. Averaging `(O, H, L, C, V)` makes `level_mean_w1` (`1,561,988`) 99.98% dominated by raw share volume units even when `return_mean_w1 = 0.01124` and `volume_log_change W1 = 0.0343`.
- **Inverse-Transform Volume Clamping (`inverse_generated_sequences`):** Across `ep1_h4_bs32`, `ep5_h4_bs32`, `ep5_h8_bs32`, and all `runs/` runs (`4,368` rows each), raw `expm1(Log_Volume) < 0` count was **`0 / 4,368`** (`zero_vol_raw = 0`, `zero_vol_rep = 0`). Volume clamping did not mask defects on `stock_data.csv`.

---

## 4. Real vs. Baseline vs. ACL Diversity Analysis

All controlled evaluations below used identical `stock_data.csv`, `seq_len=8`, `batch_size=32`, `seed=42`, `StandardScaler`, and linear Recovery:

| Collection / Run | `effective_rank` | `total_var` | `pairwise_rms` | `nearest_rms` | `near_dup @0.01` | `return_mean_w1` | `ACF(1)` | `TSTR Close RMSE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_training` (`N=2572`) | 18.7306 | 34.9465 | 1.2733 | 0.5759 | 0.0000 | — | 0.0024 | — |
| `real_validation` (`N=546`) | 17.3242 | 23.2564 | 1.0365 | 0.5211 | 0.0000 | — | 0.1244 | — |
| `real_test` (`N=546`) | 19.9368 | 17.8921 | 0.9644 | 0.5084 | 0.0000 | 0.0000 | -0.0033 | 0.01439 *(TRTR)* |
| `ep1_h4` (`job_2c6734ee9b81`, base=acl) | 1.4239 | 0.000173 | 0.00269 | 0.000249 | **1.0000 (100%)** | 0.05506 | 0.9978 | 0.01910 |
| `ep1_h8_norules` (baseline) | 2.0151 | — | 0.26260 | — | **0.5220 (52.2%)** | 0.03355 | 0.9444 | 0.01818 |
| `ep5_h4_norules` (baseline) | 1.9995 | — | 0.95312 | — | **0.0000 (0%)** | 0.03202 | 0.9389 | 0.03577 |
| `ep5_h8_norules` (repaired, Phase 2 parity) | **4.0928** | — | **1.10688** | — | **0.0000 (0%)** | **0.01124** | **0.7396** | 0.02173 |

Per-feature standardized variance on `job_2c6734ee9b81` (`ep1_h4`): `[0.000245, 0.001210, 0.000070, 0.000372, 0.004687]` vs `real_test` `[0.387346, 0.407479, 0.515360, 0.505217, 0.740627]`; top covariance eigenvalue share is **`90.94%`** (`top1_eig = 0.000158`). Notice also that `job_2c6734ee9b81` configured `rules=[]`, so `selected_weight = 0.0` yielded identical baseline and ACL outputs (`13/13` unchanged).

---

## 5. Raw vs. Repaired Output Analysis

| Run (`seed=42, seq=8`) | Raw Violations | Repaired Violations | Changed Rows | Raw Rank -> Repaired Rank | Raw `pairwise_rms` -> Repaired | Raw `TSTR Close` -> Repaired |
|---|---:|---:|---:|---|---|---|
| `ep1_h4` (`job_2c6734ee9b81`) | 0 | 0 | 0 | 1.4239 -> 1.4239 | 0.00269 -> 0.00269 | 0.01910 -> 0.01910 |
| `ep1_h8_norules` | 0 | 0 | 0 | 2.0151 -> 2.0151 | 0.26260 -> 0.26260 | 0.01818 -> 0.01818 |
| `ep5_h4_norules` | 0 | 0 | 0 | 1.9995 -> 1.9995 | 0.95312 -> 0.95312 | 0.03577 -> 0.03577 |
| `ep5_h8_norules` | **654** | **0** | 360 | 4.1052 -> 4.0928 (`-0.30%`) | 1.10214 -> 1.10688 | 0.02381 -> 0.02173 |

`repair_ohlcv` removes all `654` built-in OHLCV violations cleanly while preserving `99.7%` of effective rank and slightly improving predictive RMSE and pairwise distance. Projection/repair does **not** cause diversity collapse.

---

## 6. Training Stability Findings (`StageDiversityObserver`)

Trace on `probe_ep5_h4_bs32_s42` (`timegan.py`, `batch_size=32`, 81 batches/epoch):
- **Phase 1 Embedding/Recovery Loss:** `10.0468 -> 9.9261 -> 9.8093 -> 9.5618 -> 9.2757` (still dropping slowly at epoch 5; after 1 epoch it has barely moved from initialization `10.0468`).
- **Phase 2 Supervisor Loss:** `0.0898 -> 0.0785 -> 0.0604 -> 0.0398 -> 0.0297`.
- **Phase 3 Joint Loss:** Generator `117.89 -> 91.52 -> 72.04 -> 64.78 -> 61.11`; Embedder `9.00 -> 8.24 -> 7.48 -> 7.10 -> 6.86`; Discriminator `1.91 -> 1.86 -> 1.66 -> 1.54 -> 1.37` (`81/81` discriminator optimizer updates executed every epoch; `d_loss > 0.15` never gated out updates).
- **Stage-by-Stage Raw OHLCV Rank & `pairwise_rms` / `near_dup @0.01`:**
  - `initial_untrained`: `rank=1.487`, `pw_rms=0.00002`, `dup=1.0000`
  - `after_embedding_recovery`: `rank=2.365`, `pw_rms=0.00012`, `dup=1.0000`
  - `after_supervisor`: `rank=2.499`, `pw_rms=0.00099`, `dup=1.0000`
  - `joint_epoch_0001`: `rank=1.698`, `pw_rms=0.19842`, `dup=0.0696`
  - `joint_epoch_0002`: `rank=1.689`, `pw_rms=0.61870`, `dup=0.0165`
  - `joint_epoch_0005`: `rank=2.027`, `pw_rms=0.94806`, `dup=0.0000`
- **Historical Context (Phase 4.3 & 4.6, `epochs=10`, `MinMaxScaler` + `sigmoid`):** Mean G rank contracted from `5.090` (after Supervisor) to `1.383` (joint epoch 10), and Recovery attenuated perturbation amplitude (`gain ~0.00665` vs hidden `0.04700`).

---

## 7. Confirmed Defects vs. Suspected Causes & Hypotheses

### Confirmed Findings
- **D1-C1:** `job_2c6734ee9b81`'s `100%` near-duplicate rate and `1.4239` rank were caused by severe undertraining at `epochs=1, hidden_dim=4` (`frontend/index.html` also defaulted `#gen-epochs` to `1`!).
- **D1-C2:** `evaluator.py` previously grouped `near_dup=100%, pw_rms=0.00269` under the same flat `"high"`/`"elevated"` risk label without distinguishing amplitude collapse from structural low rank (`pw_rms=1.11, dup=0%, rank=4.09`).
- **D1-C3:** `level_mean_w1` (`~1.56M`) is 99.98% dominated by raw share Volume units (`7.8M`) rather than Close dollar fidelity (`755.25`).
- **D1-C4:** Inverse transforms, volume clamping (`0` rows clamped), and `repair_ohlcv` (`-0.30%` rank diff) are **not** causes of collapse.
- **D1-C5:** Structural rank plateau (`~4.1` vs `19.9`) and elevated `ACF(1)` (`0.74` vs `-0.003`) persist at `epochs=5, hidden_dim=8`.

### Suspected Causes & Unverified Hypotheses (Not Modified Without Dedicated Research Study)
- **Hypothesis D1-H1:** `TimeGAN`'s two-moment loss `g_loss_v` penalizes only marginal diagonal step-wise std/mean (`torch.std(x_hat, dim=0)`), leaving off-diagonal temporal and cross-feature covariance unconstrained; covariance matching or spectral/diversity regularization may improve rank beyond `4.1` (unverified in code changes).
- **Hypothesis D1-H2:** Embedding loss remaining at `6.86` at epoch 5 (`StandardScaler` return features vs MSE target) suggests `hidden_dim=8` and 5 epochs still under-fit autoencoding capacity on high-variance `Log_Volume` (unverified beyond epoch 5 for `StandardScaler` + `linear`).

---

## 8. Ranked Recommendations for Stage D2–D4

1. **Priority 1 (D2 — Implement):** Set Generator UI default `#gen-epochs` to `5` (paired with `hidden_dim=8`) and surface explicit low-epoch (`epochs < 5`) undertraining warnings in both `job_runner.py` and `evaluator.py`.
2. **Priority 2 (D2 — Implement):** Add `collapse_type` classification (`amplitude_collapse` vs `low_rank_structural` vs `severe_constant_collapse`), `total_variance`, `top1_eigenvalue_share`, `close_level_w1`, and `inverse_volume_zero_or_negative_count` diagnostics to `backend/app/evaluator.py` and the Analytics UI.
3. **Priority 3 (D3 — Evaluate Bounded):** Run controlled `epochs=5, hidden_dim=8` Baseline-vs-ACL comparisons with active soft constraints (`volume` & `close`) before deciding whether adaptive weighting is warranted.
4. **Priority 4 (Deferred Beyond Stage D):** Investigating covariance-matching or alternative latent architectures belongs in a dedicated research study outside Stage D's model-preservation scope.
