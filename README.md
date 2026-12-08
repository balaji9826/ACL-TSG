# ACL-TSG: Constraint-Aware OHLCV Time-Series Generation & TimeGAN Diagnostics

ACL-TSG extends a PyTorch 2 implementation of TimeGAN (Yoon et al., NeurIPS 2019) with explicit OHLCV rule validation, conservative interval-based conflict checking, deterministic least-squares feasibility repair, return-feature preprocessing, a fixed-weight differentiable smooth-hinge logical loss, mechanistic training-stage diversity diagnostics (Phases 2–4.7), and a local FastAPI + SQLite web application.

> **Research & Scope Note:** This repository implements rule validation, conflict detection, fixed-weight logical regularization, post-generation deterministic OHLCV repair, and a web application for dataset validation, rule/conflict inspection, and CPU demonstration runs. **Adaptive Lagrange multiplier scheduling is not implemented.** Live demonstration jobs run on **CPU** with short defaults (`epochs=1`, `sequence_length=8`, `hidden_dim=8`, `recovery_input_skip=False`) and display `Not available` for uncomputed offline statistical fidelity metrics (`Wasserstein-1`, `TSTR RMSE`, `Effective Covariance Rank`).

## Repository Structure

```text
ACL-TSG/
├── LICENSE                              # Root MIT license and third-party notices
├── README.md                            # Top-level project guide (this file)
├── PROJECT_REPORT.md                    # Technical architecture, methodology, and research conclusions
├── EXPERIMENT_RESULTS.md                # Quantitative results across Stages 1–9 and Phases 2–4.7
├── LIMITATIONS.md                       # Scope boundaries, negative results, and future work
├── FINALIZATION_SUMMARY.md              # Research finalization summary & test record
├── PRIORITY_2_IMPLEMENTATION_REPORT.md  # FastAPI & frontend integration report
├── PRIORITY_3_IMPLEMENTATION_REPORT.md  # Live CPU generation & CSV validation report
├── backend/                             # FastAPI backend, SQLite persistence, CSV validator, job runner & tests
│   ├── app/
│   │   ├── main.py                      # FastAPI routes & static frontend delivery at /
│   │   ├── db.py                        # Built-in sqlite3 persistence layer (schema v2)
│   │   ├── schemas.py                   # Pydantic v2 request/response schemas
│   │   ├── csv_processor.py             # Required OHLCV validation & optional Date/Timestamp ordering
│   │   └── job_runner.py                # Bounded single-worker CPU execution via acl_tsg.pipeline.run_acl_tsg
│   └── tests/                           # Backend unit & integration tests (20 tests)
├── frontend/                            # Offline-capable dashboard UI served by FastAPI
│   ├── index.html
│   ├── script.js
│   ├── style.css
│   └── vendor/
│       ├── chart.umd.min.js             # Local Chart.js v4.4.2 bundle
│       └── LICENSE.chartjs.txt          # Chart.js MIT license
└── timegan/
    ├── timegan.py                       # TimeGAN neural modules & 3-phase trainer (baseline default preserved)
    ├── main_timegan.py                  # Standalone TimeGAN CLI runner
    ├── data_loading.py                  # Numeric CSV dataset loader (drops duplicate Adj_Close for stock_data.csv)
    ├── utils.py                         # Legacy and chronological preprocessing utilities
    ├── requirements.txt                 # Core Python 3.11 runtime dependencies
    ├── requirements-dev.txt             # Test runner (pytest) and backend dependencies
    ├── acl_tsg/                         # ACL-TSG research modules (rules, conflicts, repair, pipeline, diagnostics)
    ├── scripts/                         # Reproducible experiment & evaluation drivers (Phases 2–4.7)
    ├── tests/                           # Automated unit and integration test suite (86 tests)
    ├── data/                            # Public Stock & Energy CSV datasets
    └── results/                         # Curated experiment reports, parity gates, configurations & plots
```

## Key Findings & Recommended Configuration

1. **Default Configuration Preserved:** `TimeGAN` defaults (`recovery_output_activation="sigmoid"`, `logical_loss_weight=0.0`, `joint_objective_arm="A"`, `recovery_input_skip=False`) remain the recommended configuration and preserve exact baseline parity.
2. **Deterministic Feasibility Repair:** Joint rowwise Euclidean OHLC projection (`acl_tsg.projection.repair_ohlcv`) + `max(Volume, 0)` reduces supported OHLCV violations to **0** across all evaluated baseline and intervention outputs, though feasibility alone does not imply statistical or temporal fidelity.
3. **Phase 4.7 Negative Intervention Result (Preserved):** Under the matched Python `3.14.0` / PyTorch `2.13.0+cpu` / NumPy `2.5.0` environment, Phase 4.7 baseline parity **passed** for all three paired seeds (`17`, `42`, `73`). The opt-in `recovery_input_skip` intervention increased Recovery perturbation gain (`0.0067 -> 0.0551`) and covariance trace (`3.10e-5 -> 2.00e-4`), **did not** restore effective sequence rank (`1.384 -> 1.245`), worsened several fidelity metrics, and introduced raw OHLCV violations in two seeds (`2,144` and `4,368`, removed by deterministic repair). `recovery_input_skip` remains **disabled by default**.

## Setup & Installation

### Option A: Core + Tests + Web Application (Python 3.11)

```powershell
py -3.11 -m venv .venv-project
.\.venv-project\Scripts\Activate.ps1
python -m pip install -r .\timegan\requirements-dev.txt
```

### Option B: Exact Phase 4.1–4.7 Parity Environment (Python 3.14.0)

Phases 4.1, 4.3, 4.5, and the final Phase 4.7 parity rerun used:
- Python `3.14.0`
- PyTorch `2.13.0+cpu`
- NumPy `2.5.0`
- pandas `3.0.3`, SciPy `1.18.0`, scikit-learn `1.9.0`, Matplotlib `3.11.0`

Running Phase 4.7 against saved Phase 4.3 checkpoints under PyTorch `2.9.1+cpu` triggers a 1-ULP float32 difference in `adversarial_raw` (`BCEWithLogitsLoss`) at joint epoch 1 batch 37 (`batch_diagnostics[456]`), causing bitwise parity rejection.

## Common Commands

Run the backend & integration test suite from the repository root:

```powershell
.\.venv-project\Scripts\python.exe -m pytest backend/tests -v
```

Run the TimeGAN & ACL-TSG test suite from `timegan/`:

```powershell
cd timegan
..\.venv-project\Scripts\python.exe -m pytest -q
```

Start the ACL-TSG FastAPI backend and web dashboard (serves the UI at `http://127.0.0.1:8000/` and stores local SQLite state in `storage/acl_tsg.db`):

```powershell
.\.venv-project\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Optionally serve `frontend/` separately on port `5500` during frontend development (CORS configured):

```powershell
python -m http.server 5500 --directory frontend
```

Run the ACL-TSG return-feature + repair CLI pipeline from `timegan/`:

```powershell
cd timegan
..\.venv-project\Scripts\python.exe scripts/run_acl_tsg.py --input-csv data/stock_data.csv --seed 42 --sequence-length 8 --epochs 5 --hidden-dim 8 --num-layers 2 --batch-size 32
```

Reproduce the Phase 4.7 paired experiment from `timegan/` (requires Python 3.14.0 / PyTorch 2.13.0+cpu):

```powershell
cd timegan
py -3.14 scripts/run_phase47_recovery_input_skip.py
```

## Documentation Index

* [PROJECT_REPORT.md](PROJECT_REPORT.md) — Architecture, methodology, mathematical formulations, and final research conclusions
* [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md) — Quantitative tables for Stages 1–9 and Phases 2–4.7
* [LIMITATIONS.md](LIMITATIONS.md) — Known limitations, negative results, non-claims, and future work
* [PRIORITY_2_IMPLEMENTATION_REPORT.md](PRIORITY_2_IMPLEMENTATION_REPORT.md) — FastAPI backend, SQLite, and offline frontend integration
* [PRIORITY_3_IMPLEMENTATION_REPORT.md](PRIORITY_3_IMPLEMENTATION_REPORT.md) — Live CPU generation jobs and CSV OHLCV/timestamp validation
* [timegan/README.md](timegan/README.md) — TimeGAN module guide and upstream attribution
* [FINALIZATION_SUMMARY.md](FINALIZATION_SUMMARY.md) — Research finalization summary and artifact index

## References & Licenses

1. Project License: [LICENSE](LICENSE) (MIT License).
2. Jinsung Yoon, Daniel Jarrett, and Mihaela van der Schaar. *Time-series Generative Adversarial Networks.* Neural Information Processing Systems (NeurIPS), 2019. Original codebase: https://github.com/jsyoon0823/TimeGAN.git
3. PyTorch 2 TimeGAN adaptation (`haufjan`, MIT License — see [timegan/LICENSE](timegan/LICENSE)).
4. Chart.js v4.4.2 (`frontend/vendor/chart.umd.min.js`, MIT License — see [frontend/vendor/LICENSE.chartjs.txt](frontend/vendor/LICENSE.chartjs.txt)).
5. Public Benchmark Datasets in `timegan/data/`:
   - `stock_data.csv`: Historical GOOG daily OHLCV dataset (Yahoo Finance reference via original TimeGAN benchmark: https://finance.yahoo.com/quote/GOOG/history?p=GOOG).
   - `energy_data.csv`: UCI Appliances Energy Prediction dataset (http://archive.ics.uci.edu/ml/datasets/Appliances+energy+prediction).
