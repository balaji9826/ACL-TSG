# ACL-TSG Final Implementation Audit

Audit date: 2026-12-03
Repository: C:\Users\balaj\ACL-TSG
Code directory: C:\Users\balaj\ACL-TSG\timegan
Scope: read-only inspection of source, frontend, backend, tests, and saved experiment records. The only file created for this audit is this report.

## Overall status

The repository contains a working, CPU-compatible **TimeGAN baseline generation plus deterministic OHLCV validation and repair pipeline**. The original TimeGAN source is preserved. The ACL rules, conflict checker, repair, pipeline, evaluation scripts, and unit tests are separate modules.

This is not yet an adaptive logic-guided TimeGAN trainer or a complete research web application. The current experiment is one epoch, the generated distributions differ substantially from the held-out stock data, and the web dashboard mostly displays mock values. The saved zero-violation result establishes supported-rule feasibility only.

## 1. Architecture and data flow

The reproducible research path is:

1. Read the requested numeric CSV in source row order.
2. For the Stage 4 pipeline, split rows chronologically into train/validation/test partitions, then fit MinMax scaling on training rows only. Build windows within each partition; only training windows are shuffled.
3. Train the existing TimeGAN model on training windows and generate sequences shaped like the test windows.
4. Inverse-transform the generated arrays once with the training-fitted scaler, yielding source-unit output.
5. Validate the raw baseline with the ACL OHLCV validator.
6. Copy and repair generated rows with the OHLCV feasibility repair, then validate repaired output with the same validator.
7. Save the baseline and repaired CSVs separately, together with scaler metadata, configuration, per-rule reports, repair impact, and execution timing.
8. Separate scripts evaluate saved baseline arrays and compare baseline/repaired distributions against the held-out segment.

The frontend and FastAPI backend are separate from this research path. The frontend upload control calls the backend upload endpoint; the generation dashboard does not call the Python pipeline.

## 2. Implemented modules and responsibilities

| File | Responsibility |
| --- | --- |
| timegan/timegan.py | Original TimeGAN neural modules, losses, and three-phase training (Embedder, Recovery, Generator, Supervisor, Discriminator). |
| timegan/main_timegan.py | Original standalone TimeGAN experiment runner and baseline artifact/metric persistence. |
| timegan/data_loading.py | Reads an explicitly requested numeric CSV path; preserves row/column order and the stock benchmark's Adj_Close drop. Missing files raise errors rather than returning synthetic fallback data. |
| timegan/utils.py | Legacy preprocessing plus chronological preprocessing that splits before windowing and fits the scaler on training rows only. |
| timegan/acl_tsg/rules.py | Rule definitions, supported scalar-rule evaluation, OHLCV validity checks, and per-rule violation summaries. |
| timegan/acl_tsg/conflicts.py | Restricted rule feasibility/conflict analysis, resolution recommendations, and full-set rule-change verification. |
| timegan/acl_tsg/projection.py | Deterministic joint OHLC least-squares feasibility repair and separate Volume clamp. |
| timegan/acl_tsg/pipeline.py | CPU-friendly orchestration from CSV through TimeGAN, validation, repair, and saved experiment outputs. |
| timegan/scripts/run_acl_tsg.py | CLI for the reproducible end-to-end pipeline. |
| timegan/scripts/evaluate_saved_baseline_repair.py | Validates saved TimeGAN arrays/scaler metadata, repairs a separate copy, and writes a comparison report. |
| timegan/scripts/evaluate_repair_impact.py | Computes feature-level baseline-versus-repair impact and a plot. |
| timegan/scripts/evaluate_statistical_fidelity.py | Compares real held-out, baseline, and repaired distributions, correlations, lag-1 autocorrelation, and rule validity. |

The pipeline checks rule feasibility before training. Configured soft rules are evaluated and reported, but the report explicitly records that they do not affect generation or repair.

## 3. ACL rules and conflict detection

The shared canonical OHLCV schema is Open, High, Low, Close, Volume. The validator supports positive OHLC prices above a configurable price floor, nonnegative Volume, and these ordering relations:

- Low <= Open, Close, and High
- Open <= High
- Close <= High

Per-rule summaries include violation count/rate, invalid count, mean, maximum, percentiles, and empirical upper-tail CVaR. CVaR uses alpha in [0, 1): it averages the worst (1-alpha) fraction of samples, including fractional boundary mass. Non-finite values are counted as invalid/infinite violations by validation; repair rejects them rather than silently imputing them.

The Rule dataclass also supports enabled/disabled hard or soft scalar rules with ge, le, or inclusive between operators, priority, weight, and tolerance. The rule weight and kind are metadata/evaluation inputs; they are not used in a generator loss.

Conflict detection is an interval feasibility checker over these scalar bounds and the built-in OHLCV relations, not a general-purpose SMT solver. It distinguishes hard conflicts, soft trade-offs, and unsupported/unknown cases. A hard conflict or unknown rule blocks the pipeline; recommendations are ranked candidate rule changes, and verify_rule_change rechecks a proposed change against the complete rule set. The checker does not automatically apply recommendations. Frontend conflict severity charts and rows are mock content and are unrelated to this checker.

## 4. Joint least-squares OHLCV projection

For an original price tuple y = (O,H,L,C), the joint repair chooses x minimizing:

    minimize  (O-yO)^2 + (H-yH)^2 + (L-yL)^2 + (C-yC)^2

subject to:

    O,H,L,C >= price_floor
    L <= O, C, H
    O, C <= H

For each invalid row, the implementation enumerates the 15 equality-block partitions of four OHLC variables. Each block candidate uses the mean of its original values, bounded below by the price floor. Infeasible candidates are rejected; the feasible candidate with minimum squared displacement is selected. This is a deterministic rowwise Euclidean projection for the supported ordering cone. Already-feasible OHLC rows are copied exactly.

Volume is repaired independently as max(Volume, 0). This operator does not add a wick margin, does not require Low < Close, and has no temporal smoothness term. It is a deterministic feasibility-repair operator; its validity guarantee does not imply statistical fidelity.

## 5. FastAPI backend and endpoints

Only backend/app/main.py implements the backend. Current routes:

| Method and path | Behavior |
| --- | --- |
| GET / | Returns a static service identity/status object. |
| GET /api/health | Returns a static healthy status. |
| POST /api/datasets/upload | Accepts CSV/TSV, writes a UUID-prefixed file under relative storage/uploads, parses it with pandas, and returns row/column counts, missing-value counts, and a five-row preview. The upload limit is 500 MB. |

CORS permits the frontend development origins on localhost/127.0.0.1 port 5500. There is no SQLite code or database schema, and no API for listing datasets, rules, conflicts, generation, evaluations, or experiments. No backend requirements file or backend test suite was found. The FastAPI upload endpoint has not been included in the 37 Python unit tests.

## 6. Frontend: functional versus mock/static

The frontend is plain HTML/CSS/JavaScript. Navigation between sections, sidebar collapse/mobile toggle, theme toggle with local storage, settings tab selection, toasts, and modal visibility are client-side functional interactions.

Dataset upload is the one application action connected to the backend: CSV/TSV selection or drop sends a request to /api/datasets/upload and displays the returned summary in a toast/console. The page's sample preview is not replaced with the uploaded response.

The dashboard activity table, sample preview values, rule cards, conflict rows/heatmaps, analytics charts, experiment cards, and performance values are static or randomly generated. The generator simulates progress and metrics in JavaScript, plots a sine-plus-random sequence, and downloads newly randomized placeholder CSV/JSON. It does not call TimeGAN, ACL validation, conflict detection, repair, or experiment persistence. Chart.js 4.4.2 and fonts are loaded from CDNs.

## 7. Experiments and output locations

| Location | Contents / role |
| --- | --- |
| timegan/results/timegan_baseline_seed42_20261106_235043/ | Earlier TimeGAN baseline arrays, config, scaler, training history, and metrics. |
| timegan/results/timegan_baseline_seed42_20261107_012053/ | Later saved baseline arrays, scaler, history, and metrics used by the saved-array repair evaluation. |
| timegan/results/acl_ohlcv_repair_evaluation_20261203/ | Stage 2 repaired copies of saved baseline arrays and comparison reports. |
| timegan/results/acl_repair_impact_20261203_034600_953082/ | Stage 3 feature impact JSON and comparison plot. |
| timegan/results/acl_tsg_real_stock_validation_20261203/run_seed42_first/ | Coordinate-wise repair run: baseline/repaired CSVs, config, scaler, and report. |
| timegan/results/acl_tsg_real_stock_validation_20261203/run_seed42_repeat/ | Same-seed repeated coordinate-wise run; aggregate/independent validation reports are in the parent directory. |
| timegan/results/acl_tsg_statistical_fidelity_20261203_042048_595092/ | Complete Stage 6 JSON and Markdown fidelity report. |
| timegan/results/acl_tsg_joint_projection_evaluation_20261203/run_seed42_joint/ | Stage 9 baseline/repaired CSVs, config, scaler, pipeline report, and joint-versus-coordinate JSON/Markdown comparison. |

The two folders acl_tsg_statistical_fidelity_20261203_041957_633035 and acl_tsg_statistical_fidelity_20261203_042023_907059 contain partial JSON-only evaluation outputs. The final complete report is the _042048_595092 folder.

The Stage 9 run used data/stock_data.csv (3,685 rows), feature order Open, High, Low, Close, Volume, chronological 70%/15%/15% split (2,579 train, 553 validation, 553 held out), seed 42, CPU, one epoch, sequence length 8, hidden size 4, 2 layers, batch size 128, and one Torch thread. It generated 546 sequences / 4,368 timepoints. Saved config records learning rate 0.001. Both repair methods used the same baseline output; the Stage 9 report records the baseline CSV as byte-identical to the earlier run.

## 8. Coordinate repair versus joint projection

Both methods reduced the same baseline from 14,196 rule violations across 4,368 invalid rows to zero supported violations.

| Metric | Coordinate-wise repair | Joint least-squares projection |
| --- | ---: | ---: |
| Changed rows | 4,368 | 4,368 |
| Changed values | 5,460 | 14,742 |
| Total squared OHLC movement | 34,663,448.66 | 17,401,700.62 |
| Open repair MAE | 0 | 2.2448 |
| High repair MAE | 0.3791 | 0.7338 |
| Low repair MAE | 88.2693 | 45.6239 |
| Close repair MAE | 0 | 42.6454 |
| Volume repair MAE | 0 | 0 |

The joint result has lower total squared OHLC movement for this baseline and lower Low MAE, while changing more values and changing Open and Close. It yields Low = Open = Close at all 4,368 timepoints in this particular generated run. That equality follows from the least-squares solution for these input tuples; it is not hard-coded, and unit tests show strict Low < Close can remain for other inputs.

Wasserstein-1 distances to the same 553-row held-out segment (source units):

| Feature | Baseline | Coordinate repaired | Joint repaired |
| --- | ---: | ---: | ---: |
| Open | 724.258 | 724.258 | 722.014 |
| High | 724.903 | 724.524 | 724.169 |
| Low | 667.053 | 755.322 | 712.677 |
| Close | 765.022 | 765.022 | 722.377 |
| Volume | 28,701,158 | 28,701,158 | 28,701,158 |

Mean absolute off-diagonal correlation difference from held-out data was 0.9215 for baseline, 0.3619 for coordinate repair, and 0.3474 for joint repair. Lag-1 autocorrelation (real / baseline / coordinate / joint) was:

| Feature | Real | Baseline | Coordinate | Joint |
| --- | ---: | ---: | ---: | ---: |
| Open | 0.98970 | 0.98687 | 0.98687 | 0.99747 |
| High | 0.99399 | 0.99923 | 0.99941 | 0.99958 |
| Low | 0.99192 | 0.91998 | 0.99929 | 0.99747 |
| Close | 0.99105 | 0.99929 | 0.99929 | 0.99747 |
| Volume | 0.52910 | 0.98543 | 0.98543 | 0.98543 |

These are descriptive results from one one-epoch run. They do not establish overall fidelity improvement, predictive utility, superiority, or generalization. In particular, Low Wasserstein distance worsened under coordinate repair relative to baseline; joint repair is closer than coordinate repair but still farther than baseline for Low. Volume is unchanged by repair and remains badly mismatched.

## 9. Test results

Command run from the timegan directory:

    python -B -m unittest discover -s tests -v

Result: **Ran 37 tests in 3.004s — OK (all passed).** Breakdown:

| Test file | Passed |
| --- | ---: |
| tests/test_acl_conflicts.py | 8 |
| tests/test_acl_pipeline.py | 1 |
| tests/test_acl_rules.py | 9 |
| tests/test_data_loading.py | 4 |
| tests/test_ohlcv_projection.py | 15 |

The pipeline smoke test performs only a tiny CPU training run. No frontend JavaScript tests or FastAPI endpoint tests were found.

## 10. Known limitations

- **One epoch only:** the real-stock evidence is a preliminary one-epoch CPU run with a small hidden size, not a trained research model.
- **Large distribution mismatch:** held-out OHLC means are around 1,028–1,047 source units, while the generated baseline means are around 273–361. All five held-out and generated marginal distributions are reported as strongly separated in the Stage 6 evaluation; its empirical KS D values are 1 for each feature.
- **Low = Open = Close:** the current joint projection produced this equality on all 4,368 rows. It is an outcome of the input geometry and objective, but it is a material distortion in this run.
- **Volume mismatch:** held-out Volume mean is about 1.59 million; baseline and repaired means are about 30.29 million. The W1 distance is about 28.70 million. OHLC repair does not change Volume when it is already nonnegative.
- **No adaptive logic-guided training loss:** the TimeGAN training objective remains the original objective. There is no logical loss, adaptive multiplier update, lambda/rho scheduling, or gradient adjustment. Soft rules only receive conflict/evaluation reporting.
- The pipeline generates and evaluates a repaired version after baseline generation; it does not train TimeGAN to reduce violations.
- The current distribution evaluation is descriptive, from one dataset and one seed, without inferential tests or predictive/discriminative utility experiments. Generated timepoints are sequence-grouped; temporal autocorrelation excludes sequence boundaries.
- Conflict detection is intentionally limited to supported scalar bounds and known OHLCV relations. It is not a general constraint solver.
- The FastAPI backend has no SQLite database or experiment APIs. Most dashboard displays are mock/static.
- The saved experiment's recorded software versions (Python 3.14.0, NumPy 2.5.0, pandas 3.0.3, scikit-learn 1.9.0, Torch 2.13.0+cpu) differ from the pinned versions in timegan/requirements.txt. Reproducing the exact numerical run may therefore require matching the recorded environment as well as the seed/configuration.
- A fresh dependency installation and live backend startup were not run during this audit. The commands below are derived from the checked manifests/imports; they are not claimed as separately verified here.

No novelty or superiority claim is supported by the current implementation or experiments.

## 11. Commands

Commands below are for PowerShell on Windows. The repository has no separate backend requirements file; the backend needs FastAPI, Uvicorn, python-multipart, and pandas. The single install command installs both the timegan requirements and backend runtime packages.

~~~powershell
cd C:\Users\balaj\ACL-TSG
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r .\timegan\requirements.txt fastapi uvicorn python-multipart
~~~

Run the Python tests:

~~~powershell
cd C:\Users\balaj\ACL-TSG\timegan
python -B -m unittest discover -s tests -v
~~~

Start the backend:

~~~powershell
cd C:\Users\balaj\ACL-TSG
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
~~~

Optionally serve the static frontend in another terminal:

~~~powershell
cd C:\Users\balaj\ACL-TSG
python -m http.server 5500 --directory frontend
~~~

Run a small CPU-friendly stock experiment. Omitting --output-dir makes the CLI create a timestamped new directory under timegan/results/acl_tsg_runs; an explicitly supplied existing directory is refused.

~~~powershell
cd C:\Users\balaj\ACL-TSG\timegan
python -B scripts/run_acl_tsg.py --input-csv data/stock_data.csv --seed 42 --sequence-length 8 --train-ratio 0.70 --validation-ratio 0.15 --epochs 1 --hidden-dim 4 --num-layers 2 --batch-size 128 --torch-num-threads 1
~~~

## 12. Final submission file guidance

**Include** the original baseline source (timegan/timegan.py, timegan/main_timegan.py), shared preprocessing/data loading, timegan/acl_tsg/, the four ACL-TSG scripts, all five tests, and timegan/requirements.txt. Include source-data provenance and permission information if data/stock_data.csv or data/energy_data.csv are submitted. Include the backend and frontend only as a clearly labeled prototype; do not describe their mock screens as connected generation/analytics.

For reproducible evidence, include the coordinate run (acl_tsg_real_stock_validation_20261203/run_seed42_first/), its repeat/configuration and aggregate validation records, the complete joint run (acl_tsg_joint_projection_evaluation_20261203/run_seed42_joint/), the Stage 6 complete JSON/Markdown report, and the Stage 2/3 reports if their saved-array history is part of the submission. Keep the original TimeGAN baseline artifact folders when space and data licensing allow.

**Exclude** .venv/, __pycache__/, *.pyc, timegan_backup/, user-uploaded files under storage/uploads/, and temporary logs. Do not package the two partial Stage 6 JSON-only folders as completed evaluations. Treat results/generated_data.npy, results/pca.png, and results/tsne.png as unprovenanced artifacts unless their origin is documented. Avoid presenting the frontend's random metrics or sample values as experiment results. Preserve repository history separately if a source archive is prepared.

## Repository state observed

At audit time, git status --short showed modified ACL rule/conflict exports and data_loading.py, plus untracked ACL pipeline/projection modules, scripts, tests, and previous-stage result folders. git diff --name-only -- timegan.py main_timegan.py was empty, consistent with the original TimeGAN implementation remaining unchanged. No source or prior experiment output was modified by this audit.
