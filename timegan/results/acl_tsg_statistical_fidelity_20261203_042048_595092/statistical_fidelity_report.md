# Preliminary one-epoch statistical fidelity evaluation

## Scope and sample sizes

This is a preliminary descriptive evaluation of one fixed-seed, one-epoch TimeGAN run. It compares distributions and statistical properties; it does not calculate row-by-row prediction error against held-out observations.

- Real reference: **553** chronological held-out rows.
- Baseline generated: **4,368** timepoints (546 sequences × 8 steps).
- Repaired generated: **4,368** timepoints.
- Feature order and units: `Open, High, Low, Close, Volume`, original stock CSV units.
- Training: 1 epoch, seed 42; source file row order defines chronology.

The CSV has no date column; the held-out segment is selected by the saved chronological row split. Generated timepoints are grouped into sequences, so marginal distances and correlations are descriptive, not independent-sample inference.

## Feature statistics

| Feature | Real mean | Baseline mean | Repaired mean | Real SD | Baseline SD | Repaired SD | Real min–max | Baseline min–max | Repaired min–max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Open | 1037.5 | 313.22 | 313.22 | 115 | 2.8183 | 2.8183 | 793.8–1271 | 309.79–317.76 | 309.79–317.76 |
| High | 1046.8 | 321.88 | 322.26 | 116.82 | 14.674 | 14.336 | 801.19–1273.9 | 307.78–353.4 | 309.79–353.4 |
| Low | 1028.1 | 361.09 | 272.82 | 113.01 | 1.1229 | 11.068 | 790.52–1249 | 359.43–362.69 | 262.35–296.74 |
| Close | 1037.8 | 272.82 | 272.82 | 114.91 | 11.068 | 11.068 | 795.7–1268.3 | 262.35–296.74 | 262.35–296.74 |
| Volume | 1.5928e+06 | 3.0294e+07 | 3.0294e+07 | 6.7457e+05 | 1.0503e+05 | 1.0503e+05 | 5.37e+05–5.1677e+06 | 3.0135e+07–3.0422e+07 | 3.0135e+07–3.0422e+07 |

## Marginal distribution distances

Wasserstein-1 values are in source units. KS D is shown as a descriptive empirical-CDF distance; no p-values are used.

| Feature | W1 real↔baseline | W1 real↔repaired | W1 baseline↔repaired | KS D real↔baseline | KS D real↔repaired |
| --- | --- | --- | --- | --- | --- |
| Open | 724.26 | 724.26 | 0 | 1 | 1 |
| High | 724.9 | 724.52 | 0.37908 | 1 | 1 |
| Low | 667.05 | 755.32 | 88.269 | 1 | 1 |
| Close | 765.02 | 765.02 | 0 | 1 | 1 |
| Volume | 2.8701e+07 | 2.8701e+07 | 0 | 1 | 1 |

## Contemporaneous feature correlation

The JSON report contains all three Pearson correlation matrices and their element-wise difference matrices. The table summarizes off-diagonal differences:

| Comparison (left − right) | Mean absolute off-diagonal Δ | Maximum absolute off-diagonal Δ |
| --- | --- | --- |
| baseline minus real held out | 0.92152 | 1.9422 |
| repaired minus real held out | 0.36193 | 0.94409 |
| repaired minus baseline | 0.73744 | 1.8973 |

## Lag-1 temporal autocorrelation

Pearson correlation of adjacent feature levels. Generated pairs do not cross sequence boundaries.

| Feature | Real held-out | Baseline generated | Repaired generated |
| --- | --- | --- | --- |
| Open | 0.9897 | 0.98687 | 0.98687 |
| High | 0.99399 | 0.99923 | 0.99941 |
| Low | 0.99192 | 0.91998 | 0.99929 |
| Close | 0.99105 | 0.99929 | 0.99929 |
| Volume | 0.5291 | 0.98543 | 0.98543 |

## OHLCV feasibility

| Dataset | Rows | Invalid rows | Total rule violations | Status |
| --- | --- | --- | --- | --- |
| real held out | 553 | 0 | 0 | PASS |
| baseline generated | 4368 | 4368 | 14196 | FAIL |
| repaired generated | 4368 | 0 | 0 | PASS |

The feasibility repair changed 4,368 rows and 5,460 values. The Low-feature repair MAE was 88.269 source units; this impact is retained in the statistics above.

## Interpretation limits

Passing OHLCV rules establishes feasibility for the supported rules only. It does not establish statistical fidelity. Per-feature Wasserstein distances can move in different directions after repair; correlation and lag-1 changes are reported separately. This single one-epoch run does not support claims of overall improvement, superiority, or generalization.

Source experiment: `results/acl_tsg_real_stock_validation_20261203`. Baseline file: `results/acl_tsg_real_stock_validation_20261203/run_seed42_first/baseline_generated.csv`. Repaired file: `results/acl_tsg_real_stock_validation_20261203/run_seed42_first/repaired_generated.csv`.
