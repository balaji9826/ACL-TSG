# ACL-TSG Phase 4.2 — Temporal Collapse Diagnosis

Read-only report prepared on 2026-12-03 from saved Phase 2, Phase 3.5, and Phase 4.1 artifacts and the original TimeGAN source.

## 1. Executive summary

The Phase 4.1 generated output shows **both cross-sequence and within-sequence diversity collapse**. The 546 generated sequences are numerically distinct, but nearly all have an extremely close neighbor. Their seven within-sequence Close returns vary far less than real training or validation chunks.

The previously reported “temporal effective rank” is the entropy rank of covariance across flattened sequence samples. It measures **cross-sequence covariance diversity**, not covariance along time within an individual sequence. I computed a separate within-sequence time-covariance rank for this diagnosis.

**Decision: NO-GO for further ACF coefficient tuning with the current fixed loss.** A high coefficient shifts lag-1 ACF toward the validation target for seed 73, but has little effect for seed 42, leaves return variation severely compressed, and worsens average cross-feature correlation difference and predictive utility.

- No training or retraining occurred.
- No held-out test rows were loaded.
- The stock CSV read was limited to its first 3,132 rows: 2,579 training and 553 validation rows.
- Existing source, test, dataset, configuration, checkpoint, and experiment files were not changed.

## 2. Data and comparison protocol

The Phase 4.1 saved arrays contain 546 independent sequences of length 8 and five source-unit features (Open, High, Low, Close, Volume). Each sequence supplies seven OHLCV transitions. All metrics below keep sequence boundaries intact.

For real references, I split the permitted training and validation rows into non-overlapping length-8 chunks. This yields 322 training sequences (3 trailing rows omitted) and 69 validation sequences (1 trailing row omitted). Their return features are standardized using mean and population standard deviation from training transitions only.

For pairwise distance and covariance, each 7×5 standardized return sequence is flattened to 35 coordinates. A near-duplicate is defined here as nearest-neighbor RMS distance below 0.01 training-standard-deviation units per coordinate. This is a declared diagnostic threshold, not a domain-defined equivalence test. Exact uniqueness is measured after rounding the standardized vector to 1e-12.

Lag 1–5 ACF pools only within-sequence return pairs and centers the pooled left and right values. No pair crosses a sequence boundary. Lag 5 has only two pairs per length-8 sequence. Rolling volatility is the population standard deviation of Close returns in within-sequence windows of five transitions, reported in training Close-return standard-deviation units.

## 3. Cross-sequence diversity

| Reference or arm | Mean pairwise RMS, training-SD units | Flattened-sequence covariance effective rank | Top covariance component share | Exact unique sequences | Sequences with nearest neighbor RMS < 0.01 |
|---|---:|---:|---:|---:|---:|
| Real training chunks | 1.292 | 16.854 | 14.3% | 322/322 | 0.0% |
| Real validation chunks | 1.022 | 12.506 | 22.5% | 69/69 | 0.0% |
| Baseline, mean over seeds | 0.0290 | 1.502 | 90.3% | 546/546 per seed | 99.1% |
| ACF coefficient 0.7182, mean | 0.0291 | 1.501 | 90.7% | 546/546 per seed | 99.4% |
| ACF coefficient 7.1818, mean | 0.0267 | 1.590 | 88.1% | 546/546 per seed | 99.7% |

The exact unique count rules out literal sequence copying. The near-neighbor and covariance results show that output variation is nevertheless concentrated in a small number of directions. Across individual Phase 4.1 runs, 97.3–100% of sequences have a nearest neighbor under the 0.01 threshold; the leading covariance component accounts for approximately 81–94% of variance.

Mean variance across generated sequences at each of the seven transition positions, averaged over features and seeds, is about 0.00052–0.00190 in standardized variance units for the baseline, 0.00052–0.00194 for coefficient 0.7182, and 0.00039–0.00150 for coefficient 7.1818. The corresponding real chunk values range from 0.35 to 1.25. This position-wise variance is also sharply compressed.

## 4. Within-sequence temporal diversity

| Reference or arm | Mean per-sequence Close-return SD / training SD | Mean within-sequence time-covariance rank | Close-return ACF, lags 1–5 | Mean rolling Close-return SD / training SD |
|---|---:|---:|---|---:|
| Real training chunks | 0.787 | 2.084 | 0.024, -0.003, -0.048, 0.036, 0.037 | 0.736 |
| Real validation chunks | 0.576 | 2.116 | 0.124, 0.019, -0.037, 0.090, 0.058 | 0.543 |
| Baseline, mean over seeds | 0.0227 | 1.131 | 0.884, 0.820, 0.748, 0.685, 0.676 | 0.0154 |
| ACF coefficient 0.7182, mean | 0.0226 | 1.131 | 0.888, 0.822, 0.747, 0.680, 0.664 | 0.0154 |
| ACF coefficient 7.1818, mean | 0.0195 | 1.132 | 0.662, 0.511, 0.398, 0.324, 0.338 | 0.0140 |

Every generated sequence has a Close-return standard deviation below 0.1 of the training standard deviation. Real validation sequences average 0.576. For generated samples, per-sequence time-covariance rank is close to one; real validation averages 2.116. This directly supports nearly deterministic, low-variation trajectories inside individual generated sequences.

### Per-seed matched ACF1 and within-sequence SD

| Seed | Arm | Matched ACF1 | Validation target error | Mean within-sequence Close-return SD / training SD |
|---:|---|---:|---:|---:|
| 17 | Baseline | 0.9613 | 0.8368 | 0.0528 |
| 17 | ACF 0.7182 | 0.9605 | 0.8361 | 0.0525 |
| 17 | ACF 7.1818 | 0.8958 | 0.7713 | 0.0431 |
| 42 | Baseline | 0.9654 | 0.8410 | 0.0137 |
| 42 | ACF 0.7182 | 0.9647 | 0.8402 | 0.0136 |
| 42 | ACF 7.1818 | 0.9635 | 0.8391 | 0.0137 |
| 73 | Baseline | 0.7263 | 0.6018 | 0.00163 |
| 73 | ACF 0.7182 | 0.7397 | 0.6152 | 0.00162 |
| 73 | ACF 7.1818 | 0.1263 | 0.0019 | 0.00158 |

Seed 73 moves close to the validation lag-1 target of 0.1244, but its output remains nearly constant within sequences. Its mean within-sequence Close-return SD is only 0.00158 training SD. Seed 42 barely responds to the high coefficient. Lag-1 matching does not restore temporal diversity.

## 5. Training-stage analysis

The Phase 4.1 configurations use ten epochs **per training phase**: embedding/recovery pretraining, Supervisor pretraining, and joint training. Training histories show the following:

- Embedding/recovery pretraining loss falls from 1.571–2.036 to 0.685–0.819 across seeds.
- Supervisor pretraining loss falls from 0.032–0.084 to 0.003–0.021.
- Joint generator loss generally decreases, including in the baseline. It is still changing at the end of the 10-epoch joint phase, so this is not evidence of convergence.
- The saved joint embedder loss combines reconstruction and 0.1× supervision; the reconstruction component is not separately recorded. Generator loss likewise combines adversarial, supervised, moment, and—where enabled—ACF terms.
- The high-coefficient ACF-component-to-total-generator-gradient norm ratio averaged 0.40, 0.72, and 1.07 for seeds 17, 42, and 73. The corresponding per-seed 95th percentile ratios were 1.90, 3.19, and 3.11. These norm ratios are descriptive and do not account for the angle between the component and total gradient vectors.
- Baseline per-epoch validation history contains ACF, Close-return Wasserstein, and rolling-volatility metrics. ACF arms have no per-epoch validation curve. No per-epoch pairwise distance, covariance rank, or within-sequence variance was saved.

Mean first-to-last joint-phase loss values averaged across the three paired seeds:

| Arm | Generator loss | Joint embedder loss | Discriminator loss | Training ACF estimate | ACF squared-error component |
|---|---:|---:|---:|---:|---:|
| Baseline | 33.311 → 24.672 | 0.704 → 0.646 | 1.926 → 1.801 | 0.987 → 0.823 | 0.928 → 0.675 (measured, weight 0) |
| ACF 0.7182 | 33.977 → 25.105 | 0.704 → 0.646 | 1.926 → 1.812 | 0.987 → 0.833 | 0.928 → 0.684 |
| ACF 7.1818 | 39.977 → 29.015 | 0.704 → 0.646 | 1.926 → 1.822 | 0.987 → 0.687 | 0.928 → 0.558 |

The unweighted ACF diagnostics were recorded for the baseline but did not contribute to its updates. Embedding and Supervisor pretraining histories are shared across arms within seed because the ACF term is applied only during joint generator training.

Only final checkpoints are available. There are no saved checkpoints or generated samples between embedding/recovery pretraining, Supervisor pretraining, and joint training. The artifacts therefore cannot identify the training stage where collapse first appears. The final checkpoints also lack saved latent activations, so they cannot show whether Generator, Supervisor, or Recovery removes the input noise variation.

Phase 3.5 is a separate one-epoch hard-rule study: it has 12 runs, no configured soft rules, zero active logical-loss steps, zero raw violations, and zero selected logical weights. It does not test temporal ACF regularization. Its report contains no generated arrays or checkpoints for an independent diversity re-analysis.

## 6. Architecture analysis

The original TimeGAN data path is:

1. Independent uniform noise with shape `(batch, time, 5)` enters a recurrent Generator.
2. The Generator emits a bounded latent sequence.
3. A recurrent Supervisor maps the generated latents to supervised latents.
4. A recurrent Recovery maps them to five scaled return features, using a final sigmoid.

With Phase 4.1 `num_layers=2`, Embedder and Recovery use two GRU layers; Supervisor and Discriminator each use one GRU layer. The Discriminator is unidirectional and emits logits at time positions. The Generator objective includes adversarial losses, one-step latent supervision and batch mean/std matching at each time position. It does not directly match the full covariance of flattened sequences or enforce a sequence-diversity objective.

Several architecture/training properties are plausible contributors, but none is proven causal: hidden dimension 4 is small for five features; the one-layer Supervisor may smooth latent transitions; sequence length 8 gives only seven within-sequence transitions; the training windows overlap at stride 1; and the 10-epoch-per-phase run remains in a changing-loss regime. Fresh per-time-step noise is present in source code, but no intermediate latent-state diagnostics were saved.

The Recovery sigmoid is not visibly saturated on the generated within-sequence price-return values: after applying the saved training-only MinMax parameters, observed values lie approximately between 0.322 and 0.445, with none within 0.01 of either boundary. This does not rule out saturation in internal hidden layers, whose activations were not saved. The sigmoid still bounds recovered features to the training MinMax range, limiting extrapolation.

The Discriminator’s architecture and loss history confirm recurrent adversarial feedback exists; its scalar loss alone cannot show whether the feedback captures temporal realism or encourages diverse outputs.

## 7. Experimental-arm comparison

The three Phase 4.1 arms share CPU settings, training data, preprocessing, architecture, and paired seeds. The validation evaluator labels its reference `real_test`, but the saved evaluation note explicitly states that this input contains validation rows only.

| Arm | Mean validation matched-ACF1 error | Mean return-feature Wasserstein distance | Close rolling-volatility Wasserstein | Return correlation discrepancy | TSTR normalized RMSE | Raw violations; repair changes |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.7599 | 0.05103 | 0.01093 | 0.5365 | 2.757 | 0; 0 |
| ACF 0.7182 | 0.7638 | 0.05105 | 0.01093 | 0.5332 | 3.513 | 0; 0 |
| ACF 7.1818 | 0.5374 | 0.05120 | 0.01096 | 0.6368 | 4.415 | 0; 0 |

The larger coefficient improves the mean lag-1 error through a large seed-73 effect, while the seed-42 error barely changes. Its return-correlation discrepancy and TSTR normalized RMSE are worse on average. Distribution and rolling-volatility distances change little or slightly worsen. Cross-sequence and within-sequence diversity remain far below the real references. All raw outputs already satisfy the supported OHLCV rules; repair changed no values, so feasibility repair does not explain the collapse.

## 8. Earlier artifact comparison

The saved Phase 2 seed-42 run used five epochs, hidden dimension 8, batch size 32, StandardScaler and linear Recovery. In its saved training-reference evaluation, flattened-window covariance effective rank was 18.731 for real training data, 4.105 for synthetic baseline, and 4.093 after repair. Repair did not restore sequence diversity. Those values use overlapping windows and a different model/preprocessing configuration, so they are corroborating context rather than a paired comparison with Phase 4.1.

## 9. Root-cause ranking

| Rank | Finding | Classification | Evidence |
|---:|---|---|---|
| 1 | Within-sequence Close-return amplitude is severely compressed. | **CONFIRMED** | Generated mean sequence SD is 0.00158–0.05280 training SD; validation mean is 0.576. Every generated sequence is below 0.1 training SD. |
| 2 | Cross-sequence output is near-duplicate and low-rank, though not exactly duplicated. | **CONFIRMED** | 546/546 exact-unique sequences, but 97.3–100% have a nearest neighbor below 0.01 RMS training-SD units; covariance rank is about 1.29–1.89 versus 12.51 for disjoint validation chunks. |
| 3 | A high fixed ACF coefficient changes lag structure but can coincide with lower diversity and worse utility. | **SUPPORTED BUT INCONCLUSIVE** | Seed 73 aligns lag 1, but still has near-zero within-sequence variance. Effects differ by seed; there are only three seeds. |
| 4 | Low width, short duration, recurrent smoothing, or overlapping windows may contribute. | **SUPPORTED BUT INCONCLUSIVE** | These settings are present and losses still move, but no intermediate outputs identify cause. |
| 5 | Final Recovery output sigmoid saturation causes collapse. | **NOT SUPPORTED as direct cause** | Saved price-return outputs are well inside sigmoid bounds. Bounded range remains a limitation. |
| 6 | Exact stage of onset, internal latent collapse, or weak Discriminator feedback. | **NOT TESTABLE** | No intermediate checkpoints, latent activation traces, or stage-specific diversity/discriminator evaluation. |

## 10. Limitations and missing artifacts

- Only three seeds and one run per seed/arm are available.
- Ten epochs per phase is a preliminary budget, not a convergence result.
- Real validation provides 69 disjoint length-8 chunks versus 546 generated sequences; summaries are descriptive.
- The 0.01 near-duplicate threshold is diagnostic rather than domain-defined.
- Lag 5 uses only two pairs per generated sequence and is noisy.
- The Phase 4.1 saved value 17.324 was computed over overlapping validation windows; this report’s matched disjoint-chunk value is 12.506. Both are cross-sequence flattened covariance ranks, not within-sequence time ranks.
- Phase 2 and Phase 4.1 use different scaling, Recovery activation, width, batch size and duration.
- Phase 3.5 is report-only; Phase 4.1 has no intermediate checkpoints or latent activations.
- No held-out test rows were loaded or used in this diagnosis. The historical Phase 2 report contains a prior evaluation section; its held-out entries are not used here.

## 11. Recommended next experiment

Keep the current architecture and preprocessing fixed. On paired seeds, save checkpoints and fixed-noise inference outputs after embedding/recovery pretraining, after Supervisor pretraining, and each joint epoch. On training and validation only, track per-position variance, within-sequence return SD, sequence pair distances, covariance ranks, latent-state covariance and discriminator scores. Use multiple fresh noise draws at each checkpoint to distinguish sensitivity to noise from a fixed output path. Select any longer training duration using validation curves. Leave the test partition untouched until a separately approved final evaluation.

This is a diagnostic experiment plan; no architecture changes are proposed here.

## 12. Decision and file integrity

**NO-GO for further ACF coefficient tuning with the current fixed ACF loss.** It targets one autocorrelation statistic while the baseline’s larger defect is near-deterministic output. Locate where diversity disappears before adding another regularizer.

- New report directory: `results/phase42_temporal_collapse_20261203_192555/`
- Files created: `phase42_temporal_collapse_report.md` and `phase42_temporal_collapse_metrics.json`.
- No existing source files, tests, datasets, configurations, checkpoints, or experiment outputs were modified or overwritten.
- No tests were run; the prior test status was not changed.
- No model training occurred.
- No raw held-out test rows were loaded.
