# Stage 9 - Joint projection vs coordinate repair

Preliminary one-epoch, seed-42 comparison using identical baseline generation and the same 553-row chronological held-out reference. No row-by-row prediction error is computed.

- Samples: 553 held-out rows vs 4,368 generated timepoints.
- Feature order: Open, High, Low, Close, Volume.
- Baseline CSV identical to old run: True.

## Feasibility and repair impact

| Method | Baseline violations | Repaired violations | Changed rows | Changed values | Total squared OHLC movement |
|---|---:|---:|---:|---:|---:|
| Coordinate-wise | 14196 | 0 | 4368 | 5460 | 34663449 |
| Joint least-squares | 14196 | 0 | 4368 | 14742 | 17401701 |

## Per-feature repair MAE (source units)

| Feature | Coordinate-wise | Joint least-squares |
|---|---:|---:|
| Open | 0 | 2.2447515 |
| High | 0.37907859 | 0.73376222 |
| Low | 88.269319 | 45.623917 |
| Close | 0 | 42.645403 |
| Volume | 0 | 0 |

## Wasserstein-1 distance to held-out feature distributions

| Feature | Baseline | Coordinate repaired | Joint repaired |
|---|---:|---:|---:|
| Open | 724.25835 | 724.25835 | 722.0136 |
| High | 724.90298 | 724.5239 | 724.16921 |
| Low | 667.05287 | 755.32219 | 712.67679 |
| Close | 765.02222 | 765.02222 | 722.37682 |
| Volume | 28701158 | 28701158 | 28701158 |

## Correlation difference and lag-1 autocorrelation

Mean absolute off-diagonal Pearson correlation difference from real held-out data:

| Generated set | Mean abs. correlation difference | Max abs. difference |
|---|---:|---:|
| baseline | 0.92151815 | 1.9422176 |
| old coordinate repaired | 0.36193464 | 0.94409251 |
| new joint repaired | 0.34735556 | 0.90684053 |

Lag-1 autocorrelation by feature:

| Feature | Real held-out | Baseline | Coordinate repaired | Joint repaired |
|---|---:|---:|---:|---:|
| Open | 0.989701 | 0.986867 | 0.986867 | 0.997465 |
| High | 0.993993 | 0.999225 | 0.999414 | 0.999581 |
| Low | 0.991923 | 0.919979 | 0.999293 | 0.997465 |
| Close | 0.991046 | 0.999293 | 0.999293 | 0.997465 |
| Volume | 0.529099 | 0.985431 | 0.985431 | 0.985431 |

All outputs satisfy the supported OHLCV rules after repair. This establishes feasibility only. The run is preliminary, and this comparison does not establish improved statistical fidelity or generalization.


## Joint projection equality outcome on this baseline

The repaired output has Low = Open = Close on all 4,368 rows. This is the least-squares projection outcome for these generated tuples, not a hard-coded equality rule. The method can retain strict Low < Close for other inputs, as the repair unit test demonstrates.
