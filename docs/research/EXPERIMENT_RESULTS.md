# ACL-TSG Experiment Results Summary

All quantitative values below are compiled directly from saved reports in `timegan/results/`. Held-out test data (`stock_data.csv` rows `3132:3685`) was only evaluated in Stage 6, Stage 9, and Phase 2; **Phases 3.5 and 4.1–4.7 read zero held-out test rows** (`held_out_test_rows_read = 0`).

---

## 1. Stage 1–9: Price-Level TimeGAN & Coordinate vs. Joint OHLCV Repair

* **Artifact:** [FINAL_AUDIT.md](../../timegan/results/acl_tsg_final_audit_20261203_045306/FINAL_AUDIT.md), [stage9_joint_vs_coordinate_comparison.md](../../timegan/results/acl_tsg_joint_projection_evaluation_20261203/run_seed42_joint/stage9_joint_vs_coordinate_comparison.md)
* **Setup:** `stock_data.csv` (3,685 rows; 2,579 train / 553 val / 553 test), seed `42`, `1` epoch, `seq_len=8`, `hidden_dim=4`, `num_layers=2`, `batch_size=128`, CPU (1 thread), `4,368` generated timepoints (`546 × 8`).

| Metric | Raw Baseline | Coordinate-Wise Repair | Joint Least-Squares Projection |
|---|---:|---:|---:|
| Rule Violations (Total) | `14,196` | `0` | `0` |
| Changed Rows / Values | `—` | `4,368` / `5,460` | `4,368` / `14,742` |
| Total Squared OHLC Movement | `—` | `34,663,448.66` | `17,401,700.62` |
| Open / High / Low / Close MAE | `—` | `0` / `0.3791` / `88.2693` / `0` | `2.2448` / `0.7338` / `45.6239` / `42.6454` |
| Mean Abs. Off-Diag. Corr. Diff. | `0.9215` | `0.3619` | `0.3474` |
| Close W1 vs. Held-Out (source units) | `765.022` | `765.022` | `722.377` |
| Volume W1 vs. Held-Out | `28,701,158` | `28,701,158` | `28,701,158` |

*Note:* Both repairs eliminated all supported violations, but joint projection produced `Low = Open = Close` on all 4,368 rows for this input geometry and level `KS D = 1.0` across all price features.

---

## 2. Phase 2: Return-Feature Pipeline Fidelity Evaluation

* **Artifact:** [statistical_temporal_fidelity_report.json](../../timegan/results/phase2_fidelity_return_stock_seed42_20261203_145412_263274/statistical_temporal_fidelity_report.json) (run dir: `timegan/results/return_stock_seed42_20261203`)
* **Setup:** `5` epochs, `seq_len=8`, `hidden_dim=8`, `num_layers=2`, `batch_size=32`, seed `42`, `StandardScaler`, `linear` Recovery output, `0.0` logical loss.

| Metric | Real Reference | Synthetic Baseline | Synthetic Repaired |
|---|---:|---:|---:|
| OHLCV Rule Violations (`4,368` rows) | `0` (train/test) | `654` (`360` invalid rows) | `0` (`5.99%` values changed) |
| Level W1 (`Close` vs. `real_test`) | `0.0` | `754.836` (`KS D = 1.0`) | `754.819` (`KS D = 1.0`) |
| Return W1 (`close_log_return` vs. `real_test`) | `0.0` | `0.007081` (`KS D = 0.1819`) | `0.007121` (`KS D = 0.1819`) |
| Return Mean Abs. Corr. Diff. vs. `real_test` | `0.0655` (train vs. test) | `0.5559` | `0.5559` (approx. unchanged) |
| Predictive Utility Mean RMSE (Ridge, 3-step) | `0.07047` (TRTR) / `0.07708` (zero-ret) | `0.13013` (TSTR) | `0.12648` (TSTR) |
| Effective Covariance Rank (`35`-dim) | `18.731` (train) / `19.937` (test) | `4.105` | `4.093` |
| `close_log_return` Lag-1 ACF | `0.0025` (train) / `-0.0016` (test) | `0.7389` | `0.7396` |

---

## 3. Phase 3 & 3.5: Differentiable Logical Loss Effectiveness Study

* **Artifacts:** [run_20261203_153442_381404](../../timegan/results/acl_tsg_runs/run_20261203_153442_381404/logical_loss_selection.json), [phase35_effectiveness_report.md](../../timegan/results/phase35_effectiveness_20261203_155526_279340/phase35_effectiveness_report.md)
* **Setup:** Seeds `17, 42, 73`; fixed logical weights `0, 0.01, 0.1, 1`; `1` epoch; `seq_len=8`; `hidden_dim=4`; `batch_size=128`; train/val only.
* **Results:** Across all **12** runs (`3 seeds × 4 weights`), raw generated sequences already had **0** OHLCV violations, resulting in **0/42** active logical-loss steps, **0.0** logical loss components, and **0.0** generator logical-to-base gradient ratio. Validation selected weight `0.0` in every case.

---

## 4. Phase 4.1 & 4.2: Lag-1 ACF Calibration & Temporal Collapse Diagnosis

* **Artifacts:** [phase41_report.json](../../timegan/results/phase41_acf_calibration_20261203_164955_811237/phase41_report.json), [phase42_temporal_collapse_report.md](../../timegan/results/phase42_temporal_collapse_20261203_192555/phase42_temporal_collapse_report.md)
* **Setup:** `MinMaxScaler(0, 1)` on training return features, `sigmoid` Recovery, `10` epochs/stage, `seq_len=8`, `hidden_dim=4`, `num_layers=2`, `batch_size=128`, seeds `17, 42, 73`, Python `3.14.0` / PyTorch `2.13.0+cpu`.
* **Parity Gate:** **PASS** (`3/3` seeds, max difference `0.0` against git `HEAD`).

| Arm (Mean over Seeds 17, 42, 73) | Val. Matched ACF1 Error | Mean Return W1 | Corr. Discrepancy | TSTR Norm. RMSE | Flattened Rank (35-dim) | Near-Neighbor `< 0.01` Rate | Close-Return SD / Train SD | Raw Violations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real Training Chunks (`322`) | `—` | `—` | `—` | `—` | `16.854` | `0.0%` | `0.787` | `0` |
| Real Validation Chunks (`69`) | `—` (`target=0.1244`) | `—` | `—` | `—` | `12.506` | `0.0%` | `0.576` | `0` |
| Original Baseline (`w=0`) | `0.7599` | `0.05103` | `0.5365` | `2.757` | `1.502` | `99.1%` | `0.0227` | `0` |
| ACF Coeff `0.7182` | `0.7638` | `0.05105` | `0.5332` | `3.513` | `1.501` | `99.4%` | `0.0226` | `0` |
| ACF Coeff `7.1818` | `0.5374` | `0.05120` | `0.6368` | `4.415` | `1.590` | `99.7%` | `0.0195` | `0` |

*Decision:* **NO-GO** for further fixed ACF tuning; lag-1 alignment on seed 73 (`0.0019` error) occurred with `0.00158` within-sequence Close-return SD.

---

## 5. Phase 4.3, 4.5, and 4.6: Stage Diagnosis, Joint Ablation, and Noise Probe

* **Phase 4.3 ([report.md](../../timegan/results/phase43_training_stage_diversity_20261203_201257_689645/report.md)):** Tracked 7 checkpoints × 3 seeds (`21` total). Untrained initialization already exhibited `100.0%` near-neighbors `< 0.01`, output effective rank `1.630`, and Close-return SD ratio `0.0511`. During **joint training**, Generator projected rank contracted from `5.090` (post-Supervisor) to `3.726` (epoch 1), `2.744` (epoch 2), `1.600` (epoch 5), and `1.383` (epoch 10).
* **Phase 4.5 ([phase45_detailed_report.md](../../timegan/results/phase45_joint_objective_ablation_20261203_211026_151390/phase45_detailed_report.md)):** Tested 6 joint-objective arms (`A`: original; `B`: no G adversarial; `C`: no raw-latent adversarial; `D`: no mean match; `E`: no std match; `F`: no joint supervised) × 3 seeds (`846.74 s` total). Arm `A` passed exact parity with Phase 4.3. Mean final Recovery projected rank remained collapsed across all arms (`A: 1.384`, `B: 1.378`, `C: 1.382`, `D: 1.374`, `E: 1.032`, `F: 1.308`); Bank A flat sequence rank stayed between `1.002` and `1.921`.
* **Phase 4.6 ([phase46_latent_noise_diagnosis.md](../../timegan/results/phase46_latent_noise_diagnosis_20261203_214140_700323/phase46_latent_noise_diagnosis.md)):** Inference-only perturbation study confirmed Generator/Supervisor respond to noise perturbations (`0.0713` / `0.0465` normalized hidden change at epoch 10), ruled out endpoint sigmoid saturation (`0` samples `< 0.001` or `> 0.999`), and measured **Recovery output-head attenuation** (projected finite-difference gain `0.00665` on generated Supervisor states and `0.00643` on training Embedder states vs. recurrent hidden gain `~0.047`).

---

## 6. Phase 4.7: Final Recovery Input-Skip Experiment

* **Failed Initial Run (Environment Mismatch):** [phase47_baseline_parity_failure.md](../../timegan/results/phase47_recovery_input_skip_20261203_220744_972658/phase47_baseline_parity_failure.md) — ran under `.venv` (Python `3.11.9` / PyTorch `2.9.1+cpu` / NumPy `2.3.5`); halted on seed 17 due to a 1-ULP float32 difference in `adversarial_raw` at `batch_diagnostics[456]` (`joint_generator`, epoch 1).
* **Completed Matched-Runtime Run:** [phase47_comparison_report.md](../../timegan/results/phase47_recovery_input_skip_20261204_001703_234452/phase47_comparison_report.md) and [phase47_comparison_report.json](../../timegan/results/phase47_recovery_input_skip_20261204_001703_234452/phase47_comparison_report.json) — ran unchanged under Python `3.14.0` / PyTorch `2.13.0+cpu` / NumPy `2.5.0` (`328.20 s` wall, `315.38 s` CPU).
* **Gates:** Baseline-to-Phase-4.3 exact parity **PASS** (`3/3` seeds); zero-skip preflight & initialization parity **PASS** (`3/3` seeds); paired input/batch/noise hashes **PASS** (`3/3` seeds).

### Per-Seed Results (Bank A)

| Seed | Arm | Recovery Cov. Trace | Recovery Flat Rank | Close-Return SD Ratio | Close-Return W1 | Corr. Diff. | TSTR Mean RMSE | Raw Violations | Post-Repair Violations | Projected Recovery Gain |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | `baseline` | `9.000e-05` | `1.229` | `0.05447` | `0.008806` | `0.7805` | `0.1645` | `0` | `0` | `0.01065` |
| 17 | `recovery_input_skip` | `1.600e-04` | `1.235` | `0.05398` | `0.010718` | `0.5195` | `0.6897` | `2144` | `0` | `0.04429` |
| 42 | `baseline` | `1.962e-06` | `1.352` | `0.01370` | `0.009933` | `0.3676` | `0.1388` | `0` | `0` | `0.00480` |
| 42 | `recovery_input_skip` | `3.562e-05` | `1.286` | `0.03732` | `0.009667` | `0.5986` | `0.2114` | `4368` | `0` | `0.05905` |
| 73 | `baseline` | `1.101e-06` | `1.571` | `0.00166` | `0.010160` | `0.4656` | `0.5809` | `0` | `0` | `0.00463` |
| 73 | `recovery_input_skip` | `4.030e-04` | `1.216` | `0.01712` | `0.020062` | `0.7737` | `0.1986` | `0` | `0` | `0.06190` |

### Aggregate Comparison (`baseline` vs. `recovery_input_skip`, Mean ± SD)

| Metric | `baseline` | `recovery_input_skip` | Paired Diff. (Skip - Base) |
|---|---:|---:|---:|
| Recovery Output Cov. Trace | `3.102e-05 ± 5.108e-05` | `1.995e-04 ± 1.869e-04` | `+1.685e-04` |
| Recovery Flat Effective Rank | `1.384 ± 0.173` | `1.245 ± 0.037` | `-0.1385` |
| Close-Return SD Ratio | `0.02328 ± 0.02768` | `0.03614 ± 0.01846` | `+0.01286` |
| Close-Return W1 vs. Validation | `0.009633 ± 0.000725` | `0.013482 ± 0.005722` | `+0.003849` |
| Cross-Feature Corr. Diff. | `0.5379 ± 0.2158` | `0.6306 ± 0.1301` | `+0.0927` |
| Validation TSTR Mean RMSE | `0.2948 ± 0.2482` | `0.3666 ± 0.2799` | `+0.0718` |
| Close-Return Lag-1 ACF | `0.8812 ± 0.1415` | `0.9814 ± 0.0084` | `+0.1003` |
| Raw OHLCV Rule Violations | `0 ± 0` | `2170.67 ± 2184` | `+2170.67` |
| Post-Repair OHLCV Violations | `0 ± 0` | `0 ± 0` | `0` |
| Projected Recovery Gain | `0.006694 ± 0.003429` | `0.055076 ± 0.009453` | `+0.04838` |
