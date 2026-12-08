# Phase 3.5 Training Effectiveness Study

- Seeds: 17, 42, 73
- Fixed logical weights: 0, 0.01, 0.1, 1
- Data split: 2579 training rows; 553 validation rows; test rows not loaded.
- CPU: 63.698s wall, 61.719s process CPU, 1 Torch thread(s).
- No artificial corruption was applied.

| Seed | Weight | Train G loss | Logical components (order/floor/volume/soft) | Active steps | G logical/base grad | Validation score | Raw→repaired violations | Train seconds |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 17 | 0 | 126.621 | 0, 0, 0, 0 | 0/42 | 0 | 0.85064442 | 0 → 0 | 2.164 |
| 17 | 0.01 | 126.621 | 0, 0, 0, 0 | 0/42 | 0 | 0.85064442 | 0 → 0 | 2.381 |
| 17 | 0.1 | 126.621 | 0, 0, 0, 0 | 0/42 | 0 | 0.85064442 | 0 → 0 | 2.402 |
| 17 | 1 | 126.621 | 0, 0, 0, 0 | 0/42 | 0 | 0.85064442 | 0 → 0 | 2.390 |
| 42 | 0 | 124.121 | 0, 0, 0, 0 | 0/42 | 0 | 1.0555821 | 0 → 0 | 2.083 |
| 42 | 0.01 | 124.121 | 0, 0, 0, 0 | 0/42 | 0 | 1.0555821 | 0 → 0 | 2.393 |
| 42 | 0.1 | 124.121 | 0, 0, 0, 0 | 0/42 | 0 | 1.0555821 | 0 → 0 | 2.444 |
| 42 | 1 | 124.121 | 0, 0, 0, 0 | 0/42 | 0 | 1.0555821 | 0 → 0 | 2.432 |
| 73 | 0 | 122.505 | 0, 0, 0, 0 | 0/42 | 0 | 1.1004597 | 0 → 0 | 2.066 |
| 73 | 0.01 | 122.505 | 0, 0, 0, 0 | 0/42 | 0 | 1.1004597 | 0 → 0 | 2.434 |
| 73 | 0.1 | 122.505 | 0, 0, 0, 0 | 0/42 | 0 | 1.1004597 | 0 → 0 | 2.384 |
| 73 | 1 | 122.505 | 0, 0, 0, 0 | 0/42 | 0 | 1.1004597 | 0 → 0 | 2.364 |

Validation fidelity details, per-step gradient records, and every loss component are in `phase35_effectiveness_report.json`.

Statistical or temporal improvement is not claimed from this preliminary study.
