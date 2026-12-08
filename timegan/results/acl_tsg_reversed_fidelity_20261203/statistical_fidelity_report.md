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
| Open | 1037.5 | 671.77 | 671.9 | 115 | 6.4615 | 9.0791 | 793.8–1271 | 664.03–682.55 | 660.63–690.04 |
| High | 1046.8 | 687.82 | 688.63 | 116.82 | 31.51 | 30.796 | 801.19–1273.9 | 657.23–755.12 | 660.63–755.12 |
| Low | 1028.1 | 763.97 | 666.83 | 113.01 | 2.4893 | 10.777 | 790.52–1249 | 760.34–767.48 | 656.95–690.04 |
| Close | 1037.8 | 570.62 | 666.83 | 114.91 | 25.634 | 10.777 | 795.7–1268.3 | 546.42–626.09 | 656.95–690.04 |
| Volume | 1.5928e+06 | 1.0923e+07 | 1.0923e+07 | 6.7457e+05 | 44932 | 44932 | 5.37e+05–5.1677e+06 | 1.0856e+07–1.0979e+07 | 1.0856e+07–1.0979e+07 |

## Marginal distribution distances

Wasserstein-1 values are in source units. KS D is shown as a descriptive empirical-CDF distance; no p-values are used.

| Feature | W1 real↔baseline | W1 real↔repaired | W1 baseline↔repaired | KS D real↔baseline | KS D real↔repaired |
| --- | --- | --- | --- | --- | --- |
| Open | 365.71 | 365.58 | 1.7459 | 1 | 1 |
| High | 358.96 | 358.15 | 0.80883 | 1 | 1 |
| Low | 264.17 | 361.31 | 97.143 | 1 | 1 |
| Close | 467.22 | 371.01 | 96.206 | 1 | 1 |
| Volume | 9.3304e+06 | 9.3304e+06 | 0 | 1 | 1 |

## Contemporaneous feature correlation

The JSON report contains all three Pearson correlation matrices and their element-wise difference matrices. The table summarizes off-diagonal differences:

| Comparison (left − right) | Mean absolute off-diagonal Δ | Maximum absolute off-diagonal Δ |
| --- | --- | --- |
| baseline minus real held out | 0.92826 | 1.948 |
| repaired minus real held out | 0.35077 | 0.90698 |
| repaired minus baseline | 0.75436 | 1.9331 |

## Lag-1 temporal autocorrelation

Pearson correlation of adjacent feature levels. Generated pairs do not cross sequence boundaries.

| Feature | Real held-out | Baseline generated | Repaired generated |
| --- | --- | --- | --- |
| Open | 0.9897 | 0.99029 | 0.98748 |
| High | 0.99399 | 0.99932 | 0.99981 |
| Low | 0.99192 | 0.93529 | 0.99961 |
| Close | 0.99105 | 0.99928 | 0.99961 |
| Volume | 0.5291 | 0.98555 | 0.98555 |

## OHLCV feasibility

| Dataset | Rows | Invalid rows | Total rule violations | Status |
| --- | --- | --- | --- | --- |
| real held out | 553 | 0 | 0 | PASS |
| baseline generated | 4368 | 4368 | 14742 | FAIL |
| repaired generated | 4368 | 0 | 0 | PASS |

The feasibility repair changed 4,368 rows and 12,558 values. The Low-feature repair MAE was 97.143 source units; this impact is retained in the statistics above.

## Interpretation limits

Passing OHLCV rules establishes feasibility for the supported rules only. It does not establish statistical fidelity. Per-feature Wasserstein distances can move in different directions after repair; correlation and lag-1 changes are reported separately. This single one-epoch run does not support claims of overall improvement, superiority, or generalization.

Source experiment: `results/acl_tsg_reversed_eval_20261203`. Baseline file: `results/acl_tsg_reversed_eval_20261203/run_seed42_first/baseline_generated.csv`. Repaired file: `results/acl_tsg_reversed_eval_20261203/run_seed42_first/repaired_generated.csv`.
