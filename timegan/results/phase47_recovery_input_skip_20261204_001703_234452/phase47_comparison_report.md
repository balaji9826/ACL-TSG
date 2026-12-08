# Phase 4.7 — Final Recovery Input-Skip Experiment

Status: **completed**. This is a three-seed CPU experiment with a fixed ten-epoch-per-stage training budget.

## Controls and parity gates

- Rows read: 3132 total: 2579 training and 553 validation. Held-out test rows read: **0**.
- Seeds [17, 42, 73]; sequence length 8; hidden dimension 4; layers 2; batch size 128; epochs per stage 10; CPU threads 1.
- MinMaxScaler fitted on training return features only. Fixed noise and batch-order hashes were checked across paired arms.
- Baseline-to-Phase-4.3 exact parity: **PASS**.
- Zero-skip initial state/RNG parity: **PASS**.
- Zero-skip preflight before intervention fitting: **PASS**.
- Matched data/batches/diagnostic banks: **PASS**.

## Per-seed final metrics (bank A)

Raw output statistics are before deterministic feasibility repair. Repair is applied identically to both arms and reported separately.

| Seed | Arm | Recovery covariance trace | Recovery flat rank | Close-return SD ratio | Close-return W1 | Corr. diff. | TSTR mean RMSE | Raw rule violations | Post-repair violations | Projected Recovery gain | Runtime (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | baseline | 8.999714e-05 | 1.2288687253280721 | 0.054467106207707686 | 0.00880636 | 0.7805287790728632 | 0.16452791902941372 | 0 | 0 | 0.0106516 | 41.30 |
| 17 | recovery_input_skip | 0.0001599686 | 1.2347004010647824 | 0.053983428524035156 | 0.01071753 | 0.5194837539024928 | 0.6896524196086837 | 2144 | 0 | 0.04428544 | 58.36 |
| 42 | baseline | 1.961594e-06 | 1.3518811791632193 | 0.013699372477546165 | 0.009932979 | 0.36759681577476244 | 0.13884668122375882 | 0 | 0 | 0.004799444 | 47.75 |
| 42 | recovery_input_skip | 3.561715e-05 | 1.2861606686958282 | 0.037316994038625526 | 0.009666813 | 0.5986100432761375 | 0.21142632488022017 | 4368 | 0 | 0.05904792 | 58.60 |
| 73 | baseline | 1.1006e-06 | 1.570968990020826 | 0.0016585025924960015 | 0.01015987 | 0.46558517741644884 | 0.5809345156215711 | 0 | 0 | 0.004629529 | 52.36 |
| 73 | recovery_input_skip | 0.0004030057 | 1.2155028759211763 | 0.017119192028629056 | 0.02006161 | 0.7736798008090194 | 0.19859097584723123 | 0 | 0 | 0.06189541 | 54.21 |

## Aggregate metrics

Means and sample standard deviations across the three seeds:

| Arm | Recovery output trace | Recovery flat rank | Close-return SD ratio | Close-return W1 | Corr. diff. | TSTR mean RMSE | Raw violations | Recovery gain | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 3.10198e-05 ± 5.108e-05 | 1.38391 ± 0.1733 | 0.023275 ± 0.02768 | 0.00963307 ± 0.0007249 | 0.537904 ± 0.2158 | 0.29477 ± 0.2482 | 0 ± 0 | 0.00669353 ± 0.003429 | 47.1376 ± 5.557 |
| recovery_input_skip | 0.00019953 ± 0.0001869 | 1.24545 ± 0.03654 | 0.0361399 ± 0.01846 | 0.013482 ± 0.005722 | 0.630591 ± 0.1301 | 0.366557 ± 0.2799 | 2170.67 ± 2184 | 0.0550763 ± 0.009453 | 57.0565 ± 2.468 |

### Paired differences (skip minus baseline)

| Metric | Seed 17 | Seed 42 | Seed 73 | Mean paired difference |
|---|---:|---:|---:|---:|
| recovery_output_mean_per_time_covariance_trace | 6.99715e-05 | 3.36556e-05 | 0.000401905 | 0.000168511 |
| recovery_output_flattened_effective_rank | 0.00583168 | -0.0657205 | -0.355466 | -0.138452 |
| close_return_std | -9.86675e-06 | 0.000481786 | 0.000315389 | 0.000262436 |
| close_return_std_ratio_to_training | -0.000483678 | 0.0236176 | 0.0154607 | 0.0128649 |
| close_return_wasserstein_vs_validation | 0.00191117 | -0.000266166 | 0.00990175 | 0.00384892 |
| tstr_mean_feature_rmse | 0.525125 | 0.0725796 | -0.382344 | 0.0717869 |
| cross_feature_correlation_mean_absolute_difference | -0.261045 | 0.231013 | 0.308095 | 0.0926876 |
| raw_rule_violations | 2144 | 4368 | 0 | 2170.67 |
| recovery_projected_perturbation_gain | 0.0336338 | 0.0542485 | 0.0572659 | 0.0483827 |
| wall_seconds | 17.0562 | 10.8512 | 1.84948 | 9.91895 |

## Required diagnostic details

- Full per-seed, per-checkpoint cross-sequence and within-sequence metrics include effective ranks, Close-return variation, ACF at lags 1–5, cross-feature correlations, distribution distances, validation-only TSTR, and raw hard-rule counts in the JSON report.
- Repaired outputs have separate validation, within-sequence, distributional-fidelity, movement, and changed-value metrics. Repair never alters the raw generated files.
- Training histories and batch-level loss/gradient diagnostics are saved for each seed and arm. Runtime and process CPU time are included.
- Recovery input perturbation gains are measured at fixed weights for both generated Supervisor states and training Embedder states, using a local NumPy generator.

## Interpretation and limitations

This is a small three-seed CPU experiment, not a convergence study. Validation diagnostics are not held-out test performance. An increase in Recovery output covariance trace alone can reflect increased amplitude; rank, temporal structure, distributional fidelity, utility, and feasibility must be considered together. No superiority claim follows from this experiment without a prespecified assessment of the complete evidence.

Output directory: `C:\Users\balaj\ACL-TSG\timegan\results\phase47_recovery_input_skip_20261204_001703_234452`
