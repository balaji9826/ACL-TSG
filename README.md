# ACL-TSG: Constraint-Aware, Conflict-Checked, and Logic-Guided Time-Series Generator

**ACL-TSG** extends a PyTorch 2 implementation of TimeGAN (Yoon et al., NeurIPS 2019) for synthetic financial OHLCV (`Open`, `High`, `Low`, `Close`, `Volume`) generation with conservative interval-based conflict detection, leak-free chronological return preprocessing, fixed-weight differentiable smooth-hinge logical regularization, exact deterministic 15-partition Euclidean OHLCV repair, multi-domain research evaluation diagnostics, and an integrated FastAPI + SQLite + Chart.js web workbench.

> **Research Positioning Notice:** ACL-TSG is accurately positioned as a **rule-aware, conflict-aware, fixed-weight logic-guided extension of TimeGAN**.
> - **Adaptive Lagrange multiplier scheduling is NOT implemented** (candidate penalty weights are fixed and selected once on chronological validation).
> - **Conflict checking is a conservative scalar interval propagator**, not a general SMT/SAT solver.
> - **Deterministic `repair_ohlcv` removes 100% of built-in OHLCV violations for both Baseline TimeGAN and ACL-TSG outputs**, while Stage E multi-seed validation (`N = 5` seeds on one financial dataset) found **no confirmed statistical advantage in marginal fidelity, sequence covariance rank (`3.99` vs `19.94` real), or `TSTR` utility** over Baseline TimeGAN.

---

## Research Contribution

1. **Pre-Training Conservative Conflict Engine (`timegan/acl_tsg/conflicts.py`):** Checks enabled scalar `ge`, `le`, and `between` bounds against built-in OHLC partial orders (`Low <= Open, Close <= High`), classifying rule sets as `SAT`, `UNSAT` (blocking training), or `UNKNOWN` (unsupported operators/features), with priority-ranked resolution previews and post-edit verification.
2. **Leak-Free Return Pipeline (`timegan/acl_tsg/return_preprocessing.py`, `pipeline.py`):** Uses chronological `70% / 15% / 15%` splits, training-only `StandardScaler`, log-return transformations, linear `Recovery` outputs, and training-only `Close` price anchoring.
3. **Fixed-Weight Differentiable Smooth Hinge (`timegan/acl_tsg/logical_loss.py`):** Evaluates $C^1$ smooth-hinge penalties (`tau = 0.1`) over normalized OHLC ordering, log price floor, volume domain, and enabled `SOFT` scalar constraints.
4. **Exact 15-Partition Euclidean OHLC Repair (`timegan/acl_tsg/projection.py`):** Projects each violating `(O, H, L, C)` tuple onto the global minimum squared-L2 point across all 15 equality-block partitions, plus independent `Volume >= 0` clamping.
5. **Reproducible Web Application & Evaluation (`backend/`, `frontend/`):** Full workflow covering dataset OHLCV/timestamp validation, rule tolerances, strict hard-rule rejection, cooperative cancellation, bounded preview pagination, 9 downloadable artifacts, Stage C/D diagnostics (`collapse_type`, `close_level_w1`, PCA/t-SNE, Ridge `TSTR/TRTR`), and Stage E multi-seed research views.

---

## Key Features

- **Datasets:** Async thread-pooled CSV/TSV upload (`<= 500 MB`), numeric OHLCV validation, optional `Date`/`Timestamp` chronological sorting, dependency-protected deletion (`ON DELETE RESTRICT` check).
- **Rules & Conflicts:** Hard/Soft rule CRUD, configurable tolerances, `SAT`/`UNSAT`/`UNKNOWN` conflict detection, non-mutating resolution preview/apply, strict enforcement mode rejecting unprojectable hard rules or unsupported operators.
- **Generator & Artifacts:** Single-worker CPU queue (`max_active_jobs = 1`), UI default `epochs=5, hidden_dim=8` (with low-budget warning for `epochs < 5`), cooperative phase-boundary cancellation, paginated CSV/sequence preview, and conditional downloads (`baseline`, `repaired`, `acl`, `acl_repaired`, `configuration`, `scaler_information`, `comparison_report`, `logical_loss_selection`, `logical_loss_history`).
- **Analytics & Research Validation:** Marginal distributions, lag ACF, 2D PCA & joint 2D t-SNE, return/level correlation heatmaps, `collapse_type` classification (`amplitude_collapse` vs `low_rank_structural`), within-run Baseline-vs-ACL comparison, cross-job compatibility checks, historical Phase 2–4.7 viewer, and Stage E multi-seed benchmark + `Reproduce E2 Config`.

---

## System Architecture

```text
ACL-TSG/
├── LICENSE                                      # MIT license
├── README.md                                    # Project overview & setup guide (this file)
├── docs/
│   ├── final/                                   # Final reports, paper, tech docs, slides & demo guide
│   ├── research/                                # Stage E multi-seed evidence, metrics & limitations
│   ├── archive/                                 # Historical stage audits, cleanup & dev reports
│   └── figures/                                 # Stage E experimental figures (fig1..fig4)
├── backend/
│   ├── app/
│   │   ├── main.py                              # FastAPI app (31 REST & static endpoints)
│   │   ├── db.py                                # sqlite3 schema v2 persistence (8 tables, relative paths)
│   │   ├── schemas.py                           # Pydantic v2 validation models
│   │   ├── csv_processor.py                     # Thread-pooled OHLCV & timestamp validation
│   │   ├── job_runner.py                        # Single-worker CPU execution & cooperative cancellation
│   │   └── evaluator.py                         # Out-of-sample fidelity, diversity, TSTR/TRTR & compare
│   └── tests/                                   # Automated backend & Stage A-E suite (43 tests)
├── frontend/
│   ├── index.html                               # Single-page dashboard (mobile responsive >= 390px)
│   ├── script.js                                # Interactive UI & Stage C/D/E Chart.js logic
│   ├── style.css                                # Theme & responsive styling
│   └── vendor/                                  # Local Chart.js v4.4.2 + MIT license
└── timegan/
    ├── timegan.py                               # Preserved PyTorch 2 TimeGAN trainer (GRU/LSTM)
    ├── acl_tsg/                                 # Rules, conflicts, repair, return preprocessing, loss, metrics
    ├── scripts/                                 # Phase 2-4.7 & Stage E validation runners
    ├── tests/                                   # Automated ML test suite (86 tests, 3 subtests)
    ├── data/                                    # stock_data.csv (OHLCV); energy_data.csv (non-OHLCV)
    └── results/                                 # Saved Phase 2-4.7 reports & Stage E summary manifest
```

---

## Technology Stack

- **ML / Scientific Python (`timegan/requirements.txt`):** Python `3.11.9`, `torch==2.9.1+cpu`, `numpy==2.3.5`, `pandas==2.3.3`, `scikit-learn==1.7.2`, `scipy==1.17.1`, `matplotlib==3.10.7`, `tqdm==4.67.1`
- **Backend (`timegan/requirements-dev.txt`):** `fastapi==0.162.7`, `uvicorn==0.54.0`, `python-multipart==0.0.33`, SQLite (`sqlite3`, WAL mode)
- **Frontend:** Vanilla HTML5 / CSS3 / ES6 JavaScript + bundled `Chart.js v4.4.2` (`frontend/vendor/chart.umd.min.js`)
- **Testing:** `pytest==9.2.0`, FastAPI `TestClient`, `node --check`

---

## Experimental Figures (Stage E Validation)

| Figure | Summary |
|---|---|
| ![Multi-Seed Fidelity and Diversity](docs/figures/fig1_multiseed_fidelity_diversity.png) | **Figure 1:** `N = 5` matched seeds (`17, 42, 73, 101, 202`): Return Mean W1 (`0.01913` vs `0.01913`), Effective Covariance Rank (`3.99` vs `3.99` against `19.94` real test), and Return Correlation MAE (`0.5101` vs `0.5099`). |
| ![Rule Compliance Before and After Repair](docs/figures/fig2_rule_compliance_raw_vs_repaired.png) | **Figure 2:** Raw built-in OHLCV violations (`407.0` Baseline vs `402.0` ACL) repaired to `0` across all `5` seeds; soft volume `< 2M` violations lowered on `4/4` active `w=0.1` seeds (`77.4 -> 74.6`). |
| ![TSTR Utility and Runtime](docs/figures/fig3_utility_and_runtime.png) | **Figure 3:** Downstream Close-return Ridge `TSTR` RMSE (`0.02293` vs `0.02293`, real `TRTR = 0.01439`) and CPU runtime (`35.91s` Baseline fit vs `38.39s` ACL fit, `+6.9%` overhead). |
| ![Stage E5 Robustness Sensitivity](docs/figures/fig4_e5_robustness_sensitivity.png) | **Figure 4:** Stage E5 probes (`seed = 42`) across `seq_len = 8, 12, 16`, `early_1500` / `late_1500` market regimes, and thresholds (`vol >= 5M`, `close >= 400`). |

---

## Installation

Clone the repository and create a Python 3.11 virtual environment:

```powershell
git clone https://github.com/balaji9826/ACL-TSG.git
cd ACL-TSG
py -3.11 -m venv .venv-project
.\.venv-project\Scripts\Activate.ps1
python -m pip install -r .\timegan\requirements-dev.txt
```

*(Note: Historical Phase 4.1–4.7 checkpoint bitwise parity used Python `3.14.0` / PyTorch `2.13.0+cpu` / NumPy `2.5.0`; all core workflows, Stage C–E analytics, and the 129 automated tests run cleanly on Python `3.11.9` / PyTorch `2.9.1+cpu`.)*

---

## Configuration

- **Web Generator Defaults:** `sequence_length = 8`, `epochs = 5`, `hidden_dim = 8`, `batch_size = 32` (UI recommendation: `~30–60s` per baseline fit on CPU; `epochs < 5` emits undertraining collapse warnings), `recovery_input_skip = False`, `strict_rule_enforcement = False`, `device = "cpu"`.
- **`ACLTSGConfig` Code Defaults (`timegan/acl_tsg/pipeline.py`):** `epochs = 1, hidden_dim = 4, num_layers = 2, batch_size = 128` preserved for fast CLI/unit smoke tests.
- **Storage:** Uploaded CSVs, generated artifacts, and local database are stored under `./storage/` using project-relative paths (excluded from Git via `.gitignore`).

---

## Running the Backend & Frontend

Start the FastAPI backend (which automatically initializes `./storage/acl_tsg.db` and serves the frontend static bundle at `/`):

```powershell
.\.venv-project\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` in your browser.

*(Optional standalone frontend dev server on port `5500` — CORS preconfigured):*
```powershell
python -m http.server 5500 --directory frontend
```

---

## Dataset Requirements

- **Required Columns:** Case-insensitive numeric OHLCV headers: `Open`, `High`, `Low`, `Close`, `Volume`. Duplicate/extra `Adj_Close` in `stock_data.csv` is dropped cleanly.
- **Value Rules:** Finite strictly positive OHLC prices (`> price_floor`), nonnegative Volume (`>= 0`), and sufficient rows (`>= 1,000` recommended to prevent singleton final batches during `70% / 15% / 15%` chronological splitting).
- **Timestamps:** Optional `Date`/`Timestamp` column is parsed and sorted chronologically when present.
- **Included Benchmark (`timegan/data/stock_data.csv`):** Historical daily GOOG OHLCV (`3,685` rows, `$49.68–$1,268.33`, no date column).
- **Out-of-Scope Dataset (`timegan/data/energy_data.csv`):** UCI Appliances Energy telemetry (`19,735` rows, `28` non-OHLCV columns) — intentionally rejected by the OHLCV schema validator.

---

## Experiment Reproduction & Tests

```powershell
# Frontend syntax check
node --check frontend/script.js

# Backend unit & integration tests (43 tests)
.\.venv-project\Scripts\python.exe -m pytest -v backend/tests

# TimeGAN & ACL-TSG ML tests (86 tests, 3 subtests)
cd timegan
..\.venv-project\Scripts\python.exe -m pytest -v

# Reproduce Stage E multi-seed + robustness validation (~13 min on CPU)
..\.venv-project\Scripts\python.exe scripts/run_stage_e_validation.py --mode all
```

---

## API Overview (`backend/app/main.py` — 31 Routes)

- **Health & Assets:** `GET /`, `GET /style.css`, `GET /script.js`, `GET /api/status`, `GET /api/health`
- **Datasets:** `POST /api/datasets/upload`, `POST /api/datasets/load-sample`, `GET /api/datasets`, `GET /api/datasets/{dataset_id}`, `GET /api/datasets/{dataset_id}/dependencies`, `DELETE /api/datasets/{dataset_id}`
- **Rules & Conflicts:** `GET /api/rules`, `POST /api/rules`, `DELETE /api/rules/{rule_id}`, `POST /api/conflicts/scan`, `GET /api/conflicts/scans`, `GET /api/conflicts/scans/{scan_id}`, `POST /api/conflicts/verify`
- **Generation, Preview & Artifacts:** `POST /api/jobs`, `GET /api/jobs`, `GET /api/jobs/{job_id}`, `POST /api/jobs/{job_id}/cancel`, `GET /api/jobs/{job_id}/preview`, `GET /api/jobs/{job_id}/artifacts/{artifact_key}`, `GET /api/jobs/{job_id}/evaluation`, `GET /api/compare`, `GET /api/compare/export`
- **History & Research Benchmarks:** `GET /api/experiments`, `GET /api/experiments/{experiment_id}`, `GET /api/research/phases`, `GET /api/research/stage-e`

---

## Actual Research Findings (Stage E, `N = 5` Paired Seeds)

Under identical `stock_data.csv` (`3,685` rows), `seeds = [17, 42, 73, 101, 202]`, `epochs = 5, hidden_dim = 8, seq_len = 8, batch_size = 32`, and soft constraint `volume >= 2,000,000` (`weights = [0.0, 0.1]`):

- **Validation Selection:** Validation chose `w = 0.1` on `4/5` seeds (`42, 73, 101, 202`) and reverted to `w = 0.0` on `seed = 17` (and `5/6` Stage E5 robustness probes).
- **Rule Compliance:** Deterministic `repair_ohlcv` removed 100% of built-in OHLCV violations (`407.0 -> 0.0` Baseline, `402.0 -> 0.0` ACL); soft volume `< 2M` violations declined modestly on `4/4` active seeds (`77.40 -> 74.60` mean, exploratory Wilcoxon `p = 0.125`, exploratory *t*-p `= 0.052`).
- **Fidelity, Diversity & Utility (Negative/Neutral Finding):** No confirmed advantage over Baseline TimeGAN on marginal `return_mean_w1` (`0.01913` vs `0.01913`), `effective_covariance_rank` (`3.988` vs `3.991`, well below real test `19.937`), `sequence_acf1` (`0.781` vs `-0.0033` real test), or Ridge `TSTR Close RMSE` (`0.02293` vs `0.02293`, real `TRTR = 0.01439`).
- **Compute Cost:** `+6.9%` per-fit runtime (`38.39s` ACL vs `35.91s` Baseline) and `~2.25x` total pipeline cost (`80.93s`) when training both candidates for validation selection.

---

## Limitations

- Single financial OHLCV dataset (`stock_data.csv` without calendar dates); multi-market generalization is untested.
- Small sample size (`N = 5` paired seeds) permits exploratory testing only (`exact Wilcoxon min p = 0.0625`).
- Raw share-unit volume violations inside `_validation_candidate_score` can dominate normalized moment discrepancy (`threshold_vol_5m`).
- CPU-only `5`-epoch budget leaves upstream TimeGAN covariance rank (`~4.0` vs `19.9`) unresolved without dedicated spectral/covariance regularizers.

---

## Documentation

### Final Project Deliverables (`docs/final/`)
- [Final Technical Documentation](docs/final/ACL-TSG_FINAL_TECHNICAL_DOCUMENTATION.md) — Architecture, equations, algorithms, API/DB design & test methodology
- [Research Paper (IEEE Format)](docs/final/ACL-TSG_RESEARCH_PAPER.md) — Formal manuscript with Stage E2–E5 data, statistical analysis & citations
- [Final Project Report](docs/final/ACL-TSG_FINAL_PROJECT_REPORT.md) — Complete academic engineering report
- [Final Presentation Deck (PPTX)](docs/final/ACL-TSG_FINAL_PRESENTATION.pptx) · [PDF](docs/final/ACL-TSG_FINAL_PRESENTATION.pdf) · [Outline (MD)](docs/final/ACL-TSG_FINAL_PRESENTATION.md) · [Speaker Notes](docs/final/ACL-TSG_PRESENTATION_SPEAKER_NOTES.md)
- [Final Live Demo Guide](docs/final/ACL-TSG_FINAL_DEMO_GUIDE.md) — 12-step reproducible local demonstration sequence

### Research Evidence (`docs/research/`)
- [Stage E Complete Validation Summary](docs/research/ACL-TSG_STAGE_E_COMPLETE_SUMMARY.md) ([E1 Protocol](docs/research/ACL-TSG_STAGE_E1_EXPERIMENTAL_PROTOCOL.md), [E2 Multi-Seed](docs/research/ACL-TSG_STAGE_E2_MULTI_SEED_RESULTS.md), [E3 Metrics](docs/research/ACL-TSG_STAGE_E3_METRIC_EVALUATION.md), [E4 Stats](docs/research/ACL-TSG_STAGE_E4_STATISTICAL_ANALYSIS.md), [E5 Robustness](docs/research/ACL-TSG_STAGE_E5_ROBUSTNESS_REPORT.md), [E6 Verification](docs/research/ACL-TSG_STAGE_E6_FINAL_VERIFICATION.md))
- [Phase 1–4.7 Experiment Results](docs/research/EXPERIMENT_RESULTS.md)
- [Limitations & Non-Claims](docs/research/LIMITATIONS.md)

### Historical Reports (`docs/archive/`)
- Prior stage development, acceptance, diagnosis, and cleanup audit reports are preserved in [docs/archive/](docs/archive/ACL-TSG_COMPLETION_AUDIT.md).

---

## Citation

If you reference this software or research findings:

```bibtex
@software{acl_tsg_2026,
  author       = {balaji9826},
  title        = {ACL-TSG: Constraint-Aware, Conflict-Checked, and Logic-Guided TimeGAN Workbench},
  year         = {2026},
  url          = {https://github.com/balaji9826/ACL-TSG}
}
```

Upstream TimeGAN citation:

```bibtex
@inproceedings{yoon2019time,
  title     = {Time-series Generative Adversarial Networks},
  author    = {Yoon, Jinsung and Jarrett, Daniel and van der Schaar, Mihaela},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2019}
}
```

---

## License

- Project Code & Documentation: MIT License ([LICENSE](LICENSE))
- TimeGAN-PyTorch Base (`haufjan`): MIT License ([timegan/LICENSE](timegan/LICENSE))
- Chart.js v4.4.2 Vendor Bundle: MIT License ([frontend/vendor/LICENSE.chartjs.txt](frontend/vendor/LICENSE.chartjs.txt))
