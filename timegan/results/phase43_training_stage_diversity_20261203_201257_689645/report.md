# Phase 4.3 - Training-Stage Diversity Diagnosis

**Status: completed, preliminary CPU diagnostic.** The run uses the original TimeGAN objective with logical and temporal regularizers disabled. It diagnoses where diversity changes; it does not attempt to improve generation.

## Executive summary

- **Low output diversity is already present before training.** At the untrained checkpoint, all three seeds have 100% of sequences with a nearest neighbor within 0.01 training-SD RMS, flattened-sequence effective ranks of 1.51-1.82, and mean within-sequence Close-return SD of 0.033-0.081 of the training SD.
- **The clearest training-associated decline occurs in joint training.** Generator projected-state effective rank falls in every seed from 4.65-5.44 after Supervisor pretraining to 1.35-1.44 by joint epoch 10. It is lower already at joint epoch 1 in all seeds and declines further by epochs 5-10.
- **The final output reproduces Phase 4.2 collapse measurements.** Final generated flattened-sequence ranks are 1.28-1.92 versus 16.87 for real training chunks and 12.55 for real validation chunks. Bank-A near-neighbor rates under 0.01 are 97.1-100%; exact sequence uniqueness is 546/546 per bank and seed.
- **Within-sequence variation remains much too small.** Final Close-return SD averages 0.0017-0.0545 of training SD across seeds; real validation averages 0.576. Standardized temporal covariance rank is 1.00-1.26 for generated data versus 2.11 for validation.
- These are stage associations, not proof that the adversarial loss alone causes collapse. Joint training simultaneously updates Generator, Supervisor, Embedder, Recovery, and Discriminator under the combined original objective.

## Experimental controls and reproducibility

| Setting | Value |
|---|---|
| Dataset | `data/stock_data.csv`; only first 3,132 chronological rows read |
| Split | 2,579 training rows; next 553 validation rows; 0 held-out test rows read |
| Features | Open, High, Low, Close, Volume; model inputs Open/High/Low/Close log returns and `log1p(Volume)` |
| Scaling | MinMaxScaler fit on training return features only |
| Windows/model | 2,572 stride-1 length-8 training windows; GRU; hidden dimension 4; configured layers 2 |
| Training | Seeds 17, 42, 73; 10 epochs in each of three phases; batch 128; Adam 0.001; CPU, one Torch thread |
| Objective | Original TimeGAN loss; logical weight 0; no ACF loss; no projection/repair of diagnostic samples |
| Samples per checkpoint | Two independent fixed noise banks, each 546 sequences - 8 - 5 |
| Snapshot schedule | Initial, post Embedder/Recovery, post Supervisor, joint epochs 1, 2, 5, and 10/final |
| Total | 21 snapshots; 1,470 batch diagnostic records per seed; approximately 67.1 seconds total wall time |

Noise banks and training-only Close anchors use private local generators. Diagnostic inference saves/restores model mode and checks Python, NumPy, Torch CPU, and initialized CUDA RNG states before and after each snapshot. Each checkpoint contains model state, all three optimizer states, current histories, configuration, and pre-diagnostic RNG state. Raw scaled outputs and inverse-scaled OHLCV are saved separately for both banks; no repair is applied.

The exact parity test compared observer-disabled and observer-enabled fits under identical seeds. Parameters, all optimizer states, phase histories, legacy losses, post-fit global RNG states, and public `transform()` outputs were exactly equal. It also checked that checkpoint capture did not mutate model or optimizer state.

## Real reference measurements

Real rows are partitioned into non-overlapping length-8 chunks. Training uses 322 chunks (3 tail rows omitted); validation uses 69 chunks (1 tail row omitted). Both use training-only feature means/scales for transition comparisons.

| Reference | Chunks | Flattened 35-coordinate effective rank | Within-sequence temporal rank | Mean Close-return SD / train SD | Lag-1 Close-return ACF |
|---|---:|---:|---:|---:|---:|
| Real training | 322 | 16.868 | 2.080 | 0.787 | 0.024 |
| Real validation | 69 | 12.552 | 2.111 | 0.576 | 0.124 |

## Diversity by checkpoint and seed

Cross-sequence distance is the Euclidean RMS over the 35 standardized within-sequence transition coordinates. The temporal covariance uses `C_time = Z Z^T / 5` for each seven-transition sequence after centering in time and standardizing all features by training-only transition mean/std. ACF pools only within-sequence pairs; no boundary transitions are included. Each generated bank has 546 sequences, 3,276 valid lag-1 pairs, and 148,785 within-bank sequence pairs.

| Seed | Checkpoint | Output effective rank | Sequences with nearest neighbor <0.01 | Close-return SD / train SD | Temporal covariance rank | ACF lag 1 | Generator / Supervisor / Recovery projected rank | Raw violations bank A / B |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 17 | Initial, untrained | 1.556 | 100.0% | 0.0401 | 1.043 | 0.973 | 5.187/2.801/1.542 | 0 / 0 |
| 17 | After embedder/recovery | 1.674 | 100.0% | 0.0510 | 1.077 | 0.954 | 5.187/2.801/1.608 | 0 / 0 |
| 17 | After Supervisor | 3.216 | 100.0% | 0.0628 | 1.082 | 0.964 | 5.187/4.802/2.304 | 0 / 0 |
| 17 | Joint epoch 1 | 3.170 | 100.0% | 0.0805 | 1.079 | 0.983 | 4.145/3.189/1.912 | 0 / 0 |
| 17 | Joint epoch 2 | 3.025 | 100.0% | 0.0813 | 1.078 | 0.989 | 3.227/2.850/1.924 | 0 / 0 |
| 17 | Joint epoch 5 | 1.569 | 100.0% | 0.0684 | 1.074 | 0.993 | 1.667/1.615/1.374 | 0 / 0 |
| 17 | Joint epoch 10 / final | 1.301 | 97.1% | 0.0545 | 1.127 | 0.960 | 1.347/1.375/1.229 | 0 / 0 |
| 42 | Initial, untrained | 1.512 | 100.0% | 0.0326 | 1.129 | 0.935 | 5.436/2.470/1.518 | 4368 / 4368 |
| 42 | After embedder/recovery | 1.412 | 100.0% | 0.1089 | 1.089 | 0.993 | 5.436/2.470/1.453 | 0 / 0 |
| 42 | After Supervisor | 1.808 | 100.0% | 0.1042 | 1.101 | 0.991 | 5.436/4.148/1.555 | 0 / 0 |
| 42 | Joint epoch 1 | 1.435 | 100.0% | 0.0701 | 1.110 | 0.982 | 4.075/2.472/1.265 | 0 / 0 |
| 42 | Joint epoch 2 | 1.357 | 100.0% | 0.0498 | 1.112 | 0.974 | 3.039/2.510/1.199 | 0 / 0 |
| 42 | Joint epoch 5 | 1.663 | 100.0% | 0.0184 | 1.046 | 0.953 | 1.805/1.641/1.689 | 0 / 0 |
| 42 | Joint epoch 10 / final | 1.281 | 100.0% | 0.0137 | 1.263 | 0.966 | 1.445/1.349/1.352 | 0 / 0 |
| 73 | Initial, untrained | 1.823 | 100.0% | 0.0806 | 1.189 | 0.991 | 4.647/2.334/1.458 | 3276 / 3276 |
| 73 | After embedder/recovery | 2.386 | 100.0% | 0.0539 | 1.008 | 0.998 | 4.647/2.334/1.857 | 0 / 0 |
| 73 | After Supervisor | 2.498 | 100.0% | 0.0564 | 1.008 | 0.998 | 4.647/2.383/1.929 | 0 / 0 |
| 73 | Joint epoch 1 | 2.600 | 100.0% | 0.0486 | 1.006 | 0.999 | 2.957/1.695/1.924 | 0 / 0 |
| 73 | Joint epoch 2 | 2.555 | 100.0% | 0.0388 | 1.005 | 0.999 | 1.967/1.547/1.932 | 0 / 0 |
| 73 | Joint epoch 5 | 1.961 | 100.0% | 0.0166 | 1.002 | 0.986 | 1.329/1.316/1.643 | 0 / 0 |
| 73 | Joint epoch 10 / final | 1.921 | 100.0% | 0.0017 | 1.001 | 0.718 | 1.356/1.312/1.571 | 0 / 0 |

### Cross-seed checkpoint summary

| Checkpoint | Output rank mean (range) | Near-neighbor rate <0.01, mean | Close-return SD ratio mean (range) | Temporal rank mean (range) | Generator projected rank mean (range) |
|---|---:|---:|---:|---:|---:|
| Initial, untrained | 1.630 (1.512-1.823) | 100.0% | 0.0511 (0.0326-0.0806) | 1.121 (1.043-1.189) | 5.090 (4.647-5.436) |
| After embedder/recovery | 1.824 (1.412-2.386) | 100.0% | 0.0713 (0.0510-0.1089) | 1.058 (1.008-1.089) | 5.090 (4.647-5.436) |
| After Supervisor | 2.508 (1.808-3.216) | 100.0% | 0.0745 (0.0564-0.1042) | 1.063 (1.008-1.101) | 5.090 (4.647-5.436) |
| Joint epoch 1 | 2.401 (1.435-3.170) | 100.0% | 0.0664 (0.0486-0.0805) | 1.065 (1.006-1.110) | 3.726 (2.957-4.145) |
| Joint epoch 2 | 2.312 (1.357-3.025) | 100.0% | 0.0567 (0.0388-0.0813) | 1.065 (1.005-1.112) | 2.744 (1.967-3.227) |
| Joint epoch 5 | 1.731 (1.569-1.961) | 100.0% | 0.0345 (0.0166-0.0684) | 1.041 (1.002-1.074) | 1.600 (1.329-1.805) |
| Joint epoch 10 / final | 1.501 (1.281-1.921) | 99.0% | 0.0233 (0.0017-0.0545) | 1.131 (1.001-1.263) | 1.383 (1.347-1.445) |

At the final joint checkpoint, the ACF values at lags 1-5 are:

| Seed | Lag 1 | Lag 2 | Lag 3 | Lag 4 | Lag 5 |
|---:|---:|---:|---:|---:|---:|
| 17 | 0.960 | 0.861 | 0.767 | 0.711 | 0.712 |
| 42 | 0.966 | 0.936 | 0.881 | 0.825 | 0.876 |
| 73 | 0.718 | 0.649 | 0.583 | 0.519 | 0.465 |

Real validation ACF at lags 1-5 is 0.124, 0.019, -0.037, 0.090, 0.058. Generated lag-1 ACF remains strongly positive for seeds 17 and 42 and is lower for seed 73, while the Close-return amplitude remains severely compressed in all seeds.

## Training losses and gradient diagnostics

Gradient values below are mean per-batch module gradient norms measured before that module's optimizer step. Stage 2 Generator gradients are `None`, because Generator is absent from the supervised-loss graph. Joint discriminator updates occurred 21/21 batches each epoch under the existing `d_loss > 0.15` rule.

| Seed | Stage | Loss, epoch 1 - 10 | Module gradient norms, epoch 1 - 10 | Updates per epoch |
|---:|---|---:|---|---:|
| 17 | embedding | 1.5709 - 0.6854 | embedder: 0.0351 - 0.0063; recovery: 1.3080 - 0.3404 | 21 |
| 17 | supervisor | 0.0533 - 0.0049 | generator: None (no parameter gradient); supervisor: 0.0696 - 0.0293 | 21 |
| 17 | joint_generator | 30.2301 - 22.1153 | generator: 0.4063 - 1.3336; supervisor: 13.8496 - 2.9243 | 42 |
| 17 | joint_autoencoder | 0.6705 - 0.6436 | embedder: 0.0029 - 0.0023; recovery: 0.1576 - 0.0918 | 42 |
| 17 | joint_discriminator | 1.9667 - 1.8195 | discriminator: 0.3770 - 0.2480 | 21 |
| 42 | embedding | 2.0362 - 0.8193 | embedder: 0.0169 - 0.0080; recovery: 1.3380 - 1.0599 | 21 |
| 42 | supervisor | 0.0842 - 0.0214 | generator: None (no parameter gradient); supervisor: 0.0961 - 0.0572 | 21 |
| 42 | joint_generator | 39.2126 - 25.8533 | generator: 0.2627 - 0.9564; supervisor: 18.2748 - 1.2276 | 42 |
| 42 | joint_autoencoder | 0.7488 - 0.6455 | embedder: 0.0056 - 0.0007; recovery: 0.8192 - 0.1233 | 42 |
| 42 | joint_discriminator | 1.9171 - 1.7307 | discriminator: 0.2692 - 0.3448 | 21 |
| 73 | embedding | 1.7943 - 0.6940 | embedder: 0.0120 - 0.0077; recovery: 1.3268 - 0.1689 | 21 |
| 73 | supervisor | 0.0320 - 0.0030 | generator: None (no parameter gradient); supervisor: 0.0668 - 0.0175 | 21 |
| 73 | joint_generator | 30.4904 - 26.0462 | generator: 0.2482 - 0.7470; supervisor: 10.6033 - 1.3157 | 42 |
| 73 | joint_autoencoder | 0.6912 - 0.6476 | embedder: 0.0063 - 0.0012; recovery: 0.1391 - 0.1068 | 42 |
| 73 | joint_discriminator | 1.8930 - 1.8525 | discriminator: 0.1123 - 0.1129 | 21 |

The joint Generator objective components (both adversarial BCE terms, supervised MSE, mean-match, standard-deviation-match, and total) are saved per batch and summarized by epoch. The joint autoencoder reconstruction and 0.1-weighted supervised terms and discriminator real/fake component losses are likewise recorded. Full batch traces and epoch summaries are in each seed's `training_diagnostics.json`; compact phase histories are also in `run_metadata.json`.

## Feasibility is separate from diversity

Initial random outputs had 0, 4,368, and 3,276 rule violations for seeds 17, 42, and 73 respectively in bank A. After Embedder/Recovery pretraining, both banks had zero supported OHLCV violations for all three seeds, and remained at zero in later snapshots. This shows the autoencoder stage learned outputs consistent with those row-wise rules; it does not show statistical or temporal fidelity. No projection was used to obtain these counts.

## Comparison with Phase 4.2

Phase 4.2 baseline runs reported flattened sequence covariance rank 1.29-1.89, near-neighbor rates 97.3-100%, mean Close-return SD ratio 0.0227, and within-sequence temporal rank 1.131. This the corrected diagnostic final baseline runs give ranks 1.281-1.921, near-neighbor rates 97.1-100%, mean Close-return SD ratio 0.0233 across seeds, and mean temporal rank 1.131. The estimates reproduce the earlier finding within small run/estimator differences. Real validation references remain far higher in cross-sequence rank (12.552) and Close-return variability (0.576 training SD).

A preliminary full run was created at `results/phase43_training_stage_diversity_20261203_200748_108485/`. Review found its temporal covariance metric had not applied training-only feature standardization. That directory is preserved unchanged, but its temporal-rank values are superseded. The corrected run and all claims in this report use this directory's standardized calculation.

## Root-cause assessment

| Finding | Classification | Evidence and limit |
|---|---|---|
| Low cross-sequence and within-sequence output diversity exists at the untrained initialization. | **CONFIRMED** | All seeds start with 100% near neighbors below 0.01, ranks 1.51-1.82, and Close-return SD ratios 0.033-0.081. This is a low-diversity initial mapping, not a training-stage onset. |
| Joint training is the first observed phase with consistent further contraction of Generator projected-state diversity. | **CONFIRMED as a stage association** | Generator projected effective rank drops between post-Supervisor and joint epoch 1 in all seeds and reaches 1.35-1.44 by epoch 10. |
| The adversarial loss alone causes the decline. | **SUPPORTED BUT INCONCLUSIVE** | The decline occurs during a joint phase that simultaneously updates G/S, E/R and D and includes adversarial, supervised, and moment terms; this experiment does not ablate those terms. |
| Embedder/Recovery pretraining is the primary cause. | **NOT SUPPORTED by this run** | Output diversity is already low before training, and pretraining effects on sequence rank/return amplitude vary by seed. It consistently removes the initial OHLCV violations. |
| Supervisor pretraining alone causes collapse. | **NOT SUPPORTED as a consistent pattern** | Supervisor projected-state rank rises after its pretraining in seeds 17 and 42 and modestly in seed 73; generated outputs remain low-diversity. |
| Generator ignores all noise. | **SUPPORTED BUT INCONCLUSIVE** | Independent noise banks yield distinct pair-distance distributions, so the network is not literally constant. However, low latent rank and many close neighbors remain; this was not a controlled noise-sensitivity intervention. |
| Recovery alone is the bottleneck. | **SUPPORTED BUT INCONCLUSIVE** | Initial Generator rank is higher than Supervisor/Recovery rank, but Generator rank itself falls substantially during joint training. Recovery probes show seed-dependent behavior and no single-cause isolation. |
| Sequence length 8 limits temporal learning. | **NOT TESTABLE HERE** | One sequence length was used; confirming this needs a controlled length comparison. |
| Discriminator feedback is ineffective. | **NOT TESTABLE** | Losses and gradients are recorded, but this run does not separately evaluate discriminator temporal discrimination quality or ablate it. |

## Limitations

- Three paired seeds and ten epochs per phase are preliminary; losses continue changing at the final epoch, so convergence is not established.
- The run diagnoses the existing configuration (hidden dimension 4, length 8, overlapping stride-1 training windows); it does not establish general behavior across architectures or horizons.
- Validation is only a descriptive reference; no held-out test row was loaded. No model-selection or final statistical-fidelity claim is made.
- The 0.01 near-duplicate threshold is a declared diagnostic threshold, not a domain standard. Exact uniqueness does not imply useful diversity.
- Latent effective ranks depend on activation scaling and are descriptive. They should be interpreted with raw variance and downstream output metrics, not as standalone quality scores.
- The per-sequence temporal rank summarizes a short seven-transition trajectory and is intrinsically noisy.

## Recommended next experiment

Run a paired-seed, one-factor ablation of the joint-phase objective while preserving preprocessing and architecture: isolate adversarial terms from supervised and two-moment terms, and capture the same fixed-bank stage diagnostics. Use validation only for diagnostics and leave test data untouched. This can test whether joint adversarial updates contribute to the observed contraction; it should not be framed as a fidelity improvement unless a separate multi-metric evaluation supports that conclusion.

## Artifacts and integrity

- Corrected output directory: `C:\Users\balaj\ACL-TSG\timegan\results\phase43_training_stage_diversity_20261203_201257_689645`
- Captured checkpoints: 7 per seed (21 total): initial, post Embedder/Recovery, post Supervisor, and joint epochs 1, 2, 5, 10/final.
- Per checkpoint: model/optimizer/history/RNG checkpoint, two banks of scaled and source-unit raw OHLCV samples, cross-sequence/within-sequence metrics, representation metrics, and raw rule-violation counts.
- Per seed: fixed noise/anchor banks, training-window probe, post-training RNG state, batch-level loss/gradient diagnostics, and run metadata.
- Held-out test rows read: **0**. Model architecture and objective were not changed. No ACF regularization or repair was used.
- Test command: `python -m unittest discover -s tests -v`; result after implementation: **72 passed**.
- Reproduction command: `python scripts/run_phase43_training_stage_diagnosis.py`.
