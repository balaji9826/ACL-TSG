# ACL-TSG — Complete Repository Cleanup & Optimization Final Report

**Date:** 2026-12-09
**Branch:** `master`
**Recoverable Checkpoint Tag:** `checkpoint-pre-cleanup` (at pre-cleanup commit `62d7c4e2531623097a0d1248effbce030cf13662`)

---

## 1. Before-and-After Repository Inventory

*(Measured across all workspace files excluding `.git/` and `.venv*` environments)*:

| Metric | Before Cleanup | After Cleanup *(incl. audit/report)* | Delta |
|---|---:|---:|---:|
| Total Workspace Files | `2,475` | `2,351` *(incl. 2 cleanup reports)* | `-126` deleted, `+2` reports |
| Total Workspace Size | `722.28 MB` | `719.83 MB` | `-2.46 MB` (`-2,583,166 B`) |
| Git-Tracked Files | `375` | `376` | `-1` deleted (`visualization_metrics_backup.py`), `+2` reports |
| Workspace `__pycache__` Dirs *(excl. `.venv*`, `timegan_backup`)* | `8` (`110` `.pyc` files) | `0` | `-8` dirs (`-110` files) |
| Workspace `.pytest_cache` Dirs | `2` (`10` files) | `0` | `-2` dirs (`-10` files) |
| Untracked `.backup` / Stray Root Junk | `5` files (`149,506 B`) | `0` | `-5` files |

---

## 2. Files Retained and Rationale

All essential application code, research modules, tests, datasets, persistence, experimental artifacts, and Stage A–F documentation deliverables were preserved intact:
- **Source & Assets (`backend/app/`, `frontend/`, `timegan/timegan.py`, `timegan/acl_tsg/`, `timegan/scripts/`):** All core runtime modules, offline bundled `Chart.js v4.4.2`, and research runners retained untouched.
- **Tests (`backend/tests/` — `43` tests; `timegan/tests/` — `86` tests + `3` subtests):** Complete test coverage preserved.
- **Data & Persistence (`timegan/data/`, `storage/acl_tsg.db`, `storage/uploads/`, `storage/experiments/`):** Original `stock_data.csv` and `energy_data.csv`, live SQLite DB (`datasets=1, rules=0, conflict_scans=3, generation_jobs=2, experiment_history=2`), and linked artifacts preserved untouched.
- **Historical & Stage E Evidence (`timegan/results/`):** All Phase 2–4.7 artifacts (`phase*`, `acl_*`, `timegan_baseline_*`) and Stage E multi-seed / robustness results (`stage_e_validation/`) preserved.
- **Documentation & Figures:** `README.md`, `LICENSE`, `timegan/LICENSE`, `timegan/requirements*.txt`, `docs/figures/fig1..fig4.png`, historical Phase 2–4.7 root Markdown reports, and all Stage A–F deliverables.

---

## 3. Files Deleted (`126` Files Total, `2,583,166` Bytes)

Every deletion was verified for zero live imports/references and recoverable safely via Git/regeneration:
1. **`git`** (`31 B`, untracked root file): Accidental shell fragment containing `'ersbalajACL-TSG status --short\n'`.
2. **`ersbalajACL-TSG\uf03e git status --short`** (`20,480 B`, untracked root file): Accidental terminal ANSI diff capture with zero references.
3. **`frontend/index.html.backup`** (`39,341 B`), **`frontend/script.js.backup`** (`65,767 B`), **`frontend/style.css.backup`** (`23,887 B`) (untracked, gitignored): Pre-Priority-2 prototype backups superseded by tracked UI code across Stages A–F (`0` references).
4. **`timegan/metrics/visualization_metrics_backup.py`** (`3,791 B`, **tracked — removed via `git rm`**): Pre-fix duplicate of `visualization_metrics.py` (`0` runtime imports/references; historical backup preserved in Git commit history prior to cleanup).
5. **`__pycache__/` (`8` dirs excl. `.venv*`/`timegan_backup`, `110` files, `2,412,959 B`):** Auto-generated Python bytecode caches.
6. **`.pytest_cache/` & `timegan/.pytest_cache/` (`2` dirs, `10` files, `16,910 B`):** Auto-generated pytest discovery caches.

---

## 4. Files Deliberately Left for Manual Review (`REVIEW`)

- **`ACL-TSG-Review.zip` (`183.96 MB`, untracked, gitignored):** Large pre-Stage-A archive excluded from Git; preserved on disk for manual archival/removal.
- **`timegan_backup/` (`19.13 MB`, `123` files, nested `.git`, untracked, gitignored):** Pre-Stage-A local snapshot of `timegan/`; safely excluded by `.gitignore` and kept for manual user confirmation.
- **`timegan/metrics/timegan.ipynb` (`318.8 KB`, tracked):** Upstream notebook duplicate differing from `timegan/timegan.ipynb` only by cell-output key order; retained conservatively to avoid altering upstream baseline files.
- **`.github/modernize/.runtime/agent-hooks/` (`18.7 KB`, untracked, gitignored):** External IDE/agent tooling directory preserved untouched.
- **`timegan/.vscode/settings.json` (`68 B`, tracked):** Minimal Python environment setting retained.

---

## 5. Tests & Verification Summary (Post-Cleanup)

| Check | Result | Details |
|---|---|---|
| `node --check frontend/script.js` | **PASS** (exit `0`) | Zero JS syntax errors |
| `pytest -v backend/tests` | **PASS** (`43 passed`, `1` warning, `46.49s`) | Executed with `-B -p no:cacheprovider` so no caches remained |
| `pytest -v` in `timegan/` | **PASS** (`86 passed`, `3 subtests`, `9.23s`) | Zero regressions after removing `visualization_metrics_backup.py` |
| CLI `--help` Smoke Checks | **PASS** (exit `0`) | Verified `run_acl_tsg.py`, `run_stage_e_validation.py`, `main_timegan.py` |
| `README.md` Link & Path Audit | **PASS** | `0` broken relative links, `0` local machine paths |
| DB & Historical Results Preservation | **PASS** | `storage/acl_tsg.db` counts identical; `phase*` & `stage_e_validation/` intact |
| Live Server Startup & Browser Smoke Test | **PASS** | Port `8789` `/api/health` HTTP `200`, `/api/research/stage-e` HTTP `200`, `15/15` HTTP `200` browser requests, `0` console/network errors, `10` Chart.js canvases rendered, server stopped cleanly afterward |

---

## 6. Git Changes & Commit Details

- **Checkpoint Tag Created:** `checkpoint-pre-cleanup` (`62d7c4e2531623097a0d1248effbce030cf13662`)
- **Curated Cleanup Commit Scope (`chore: clean and optimize ACL-TSG repository` on `master`):**
  - Deleted (`D`): `timegan/metrics/visualization_metrics_backup.py`
  - Added (`A`): `ACL-TSG_REPOSITORY_CLEANUP_AUDIT.md`, `ACL-TSG_REPOSITORY_CLEANUP_FINAL_REPORT.md`
  - `.venv*`, `storage/`, `ACL-TSG-Review.zip`, `timegan_backup/`, `timegan/results/stage_e_validation/e2_multiseed/`, `e5_robustness/`, and per-run caches remain excluded from Git.

---

## 7. Remaining Risks / Manual Action Items

- Standard `python`/`pytest` runs without `-B` / `-p no:cacheprovider` will naturally recreate `__pycache__/` and `.pytest_cache/` locally (already ignored cleanly by `.gitignore`).
- Manually delete or archive `ACL-TSG-Review.zip` (`183.96 MB`) and `timegan_backup/` (`19.13 MB`) locally if no longer needed (reclaims `~203 MB` local disk space with zero effect on Git or project functionality).
