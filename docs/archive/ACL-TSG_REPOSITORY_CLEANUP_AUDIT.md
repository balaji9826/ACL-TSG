# ACL-TSG — Complete Repository Cleanup Audit Report

**Date:** 2026-12-09
**Baseline Commit:** `62d7c4e2531623097a0d1248effbce030cf13662` (`master`)
**Total Workspace Inventory (excl. `.git/` and `.venv*`):** `2,475` files (`375` Git-tracked) totaling `~722.4 MB` across source, data, research results, deliverables, local backups, and caches.

---

## 1. Classification Summary

### Category A: `KEEP — Essential Project Files`
| Path / Group | Scope & Evidence |
|---|---|
| `backend/app/` (`__init__.py`, `csv_processor.py`, `db.py`, `evaluator.py`, `job_runner.py`, `main.py`, `schemas.py`) | Core FastAPI v2 API (`31` routes), SQLite schema v2 persistence, thread-safe CSV validator, job runner, and Stage C/D evaluator. Imported and exercised by `backend/tests/`. |
| `backend/tests/` (`10` test modules) | `43` automated API, DB, CSV, job cancellation, Stage A–E integration tests. |
| `frontend/` (`index.html`, `script.js`, `style.css`, `vendor/chart.umd.min.js`, `vendor/LICENSE.chartjs.txt`) | Offline-capable SPA served at `/` with bundled Chart.js v4.4.2 and MIT license notice. |
| `timegan/timegan.py`, `main_timegan.py`, `data_loading.py`, `utils.py`, `metrics/*.py` *(excl. `visualization_metrics_backup.py`)*, `timegan.ipynb` | Preserved PyTorch 2 TimeGAN implementation, baseline CLI, loader, and upstream reference notebook cited in `timegan/README.md`. |
| `timegan/acl_tsg/` (`11` Python modules) | Core ACL-TSG research packages (`rules`, `conflicts`, `projection`, `return_preprocessing`, `logical_loss`, `pipeline`, `fidelity`, `sequence_acf`, `joint_objective`, `training_diagnostics`, `__init__`). |
| `timegan/scripts/` (`11` scripts) & `timegan/tests/` (`12` test files) | CLI pipelines, Phase 2–4.7 & Stage E validation drivers, and `86` TimeGAN/ACL-TSG tests (+ `3` subtests). |
| `.gitignore`, `LICENSE`, `timegan/LICENSE`, `timegan/requirements.txt`, `timegan/requirements-dev.txt`, `timegan/.gitignore` | Root/module licensing, dependency pins, and Git exclusion guardrails. |

### Category B: `KEEP — Academic & Research Deliverables`
| Path / Group | Scope & Evidence |
|---|---|
| Stage F Core Deliverables | `README.md`, `ACL-TSG_STAGE_F1_PROJECT_AUDIT.md`, `ACL-TSG_FINAL_TECHNICAL_DOCUMENTATION.md`, `ACL-TSG_RESEARCH_PAPER.md`, `ACL-TSG_FINAL_PROJECT_REPORT.md`, `ACL-TSG_FINAL_PRESENTATION.md`, `ACL-TSG_FINAL_DEMO_GUIDE.md`, `ACL-TSG_STAGE_F_FINAL_VERIFICATION.md`, `ACL-TSG_STAGE_F_COMPLETE_SUMMARY.md`, and `docs/figures/fig1..fig4.png`. |
| Stage A–E Milestone & Verification Reports (`18` root Markdown reports) | `ACL-TSG_COMPLETION_AUDIT.md`, `ACL-TSG_STAGE_A_*` (2), `ACL-TSG_STAGE_B_*` (2), `ACL-TSG_STAGE_C_*` (4), `ACL-TSG_STAGE_D*` (5), `ACL-TSG_STAGE_E*` (7). |
| Historical Phase 2–4.7 & Priority Reports (`6` root Markdown reports) | `PROJECT_REPORT.md`, `EXPERIMENT_RESULTS.md`, `LIMITATIONS.md`, `FINALIZATION_SUMMARY.md`, `PRIORITY_2_IMPLEMENTATION_REPORT.md`, `PRIORITY_3_IMPLEMENTATION_REPORT.md` (linked in `timegan/README.md` and `FINALIZATION_SUMMARY.md`). |

### Category C: `KEEP — Required Datasets, Experiment Results & Reproducibility Evidence`
| Path / Group | Scope & Evidence |
|---|---|
| `timegan/data/` (`stock_data.csv`, `energy_data.csv`) | Original public benchmark datasets (`3,685`-row OHLCV and schema-exclusion test dataset). Must never be deleted. |
| `timegan/results/` (Phases 2–4.7, `acl_*`, `timegan_baseline_*`, `stage_e_validation/`, root `.npy`/`.png`) | All historical experimental reports, checkpoints, plots, and Stage E multi-seed (`e2_multiseed/`, `e5_robustness/`, `stage_e_summary.json`) evidence. Note: intermediate `.csv`/`.npy`/`.pt` files remain safely excluded from Git via `.gitignore` while preserved locally on disk for reproducibility. |
| `storage/acl_tsg.db`, `storage/uploads/`, `storage/experiments/` | Live local SQLite DB (`datasets=1, rules=0, conflict_scans=3, generation_jobs=2, experiment_history=2`) and linked experiment folders (`job_332e491d4cd8`, `job_eebfd537bb27`), gitignored and preserved untouched. |

### Category D: `REVIEW — Potentially Unnecessary, Deliberately Preserved for Manual Decision`
| Path | Size / Tracking | Rationale for Conservative Retention (`REVIEW`, Not Auto-Deleted) |
|---|---|---|
| `ACL-TSG-Review.zip` | `183.96 MB` (Untracked, gitignored) | Large archive created offline prior to Stages A–F (`0` codebase references). Left on disk so the owner can delete or archive externally after review. |
| `timegan_backup/` (`123` files, nested `.git`) | `19.13 MB` (Untracked, gitignored) | Pre-Stage-A local snapshot backup of `timegan/`. Safely excluded from Git; preserved on disk for manual confirmation. |
| `timegan/metrics/timegan.ipynb` | `318.8 KB` (**Tracked**) | Upstream notebook copy differing from `timegan/timegan.ipynb` only in Jupyter JSON key ordering (`128`-line formatting diff). Retained conservatively to avoid altering upstream `timegan` baseline contents. |
| `.github/modernize/.runtime/agent-hooks/` (`5` files) | `18.7 KB` (Untracked, gitignored) | Runtime hook scripts injected by local IDE/tooling environment; must not be deleted automatically. |
| `timegan/.vscode/settings.json` | `68 B` (**Tracked**) | Small workspace Python environment setting (`"ms-python.python:system"`); harmless, left for manual preference. |

### Category E: `DELETE — Proven Redundant, Unused, Temporary or Safely Reproducible Clutter`
| Item | Size / Tracking | Evidence & Exact Deletion Reason |
|---|---|---|
| `git` (root file) | `31 B` (Untracked) | Malformed shell redirection artifact containing literal string `'ersbalajACL-TSG status --short\n'`. Zero references anywhere. |
| `ersbalajACL-TSG\uf03e git status --short` (root file) | `20,480 B` (Untracked) | Malformed terminal redirection capture containing ANSI-colored `git diff --stat` text from an earlier shell session. Zero references. |
| `frontend/index.html.backup` | `39,341 B` (Untracked, gitignored) | Pre-Priority-2 UI prototype backup (`0` references in code/docs/tests). Superseded by committed `frontend/index.html`. |
| `frontend/script.js.backup` | `65,767 B` (Untracked, gitignored) | Pre-Priority-2 JS prototype backup (`0` references). Superseded by committed `frontend/script.js`. |
| `frontend/style.css.backup` | `23,887 B` (Untracked, gitignored) | Pre-Priority-2 CSS prototype backup (`0` references). Superseded by committed `frontend/style.css`. |
| `timegan/metrics/visualization_metrics_backup.py` | `3,791 B` (**Tracked**) | Pre-fix copy of `timegan/metrics/visualization_metrics.py` (`150`-line diff; missing `random_state=42` & `output_dir` compatibility fix). `0` imports or runtime references anywhere (mentioned only in past Stage A/C audit inventories). Safely preserved in Git history upon `git rm`. |
| `__pycache__/` directories (`8` workspace dirs excl. `.venv*`, `110` `.pyc` files) | `2,412,959 B` (`2.30 MB`, Untracked, gitignored) | Auto-generated Python 3.11 bytecode caches; automatically regenerated on execution when needed. |
| `.pytest_cache/` & `timegan/.pytest_cache/` (`2` dirs, `10` files) | `16,910 B` (Untracked, gitignored) | Auto-generated pytest discovery/cache files; safely reproducible on any test run. |
