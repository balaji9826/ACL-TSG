# ACL-TSG — Final Deep Cleanup Report (Four Remaining Candidates)

**Date:** 2026-12-09
**Branch:** `master`
**Recoverable Checkpoints:** `checkpoint-pre-cleanup`, `checkpoint-pre-deep-cleanup` (`507a74743001d85caf5c1427b0afab9755c838b7`)

---

## 1. What Was Inspected

Performed deep forensic inspection across all four remaining candidates from the repository audit:
1. **`ACL-TSG-Review.zip`** (`192,898,262 B` / `183.96 MB`): Verified `2,141` entries (`494.98 MB` uncompressed), SQLite contents (`storage/acl_tsg.db` inside zip had `0` rows across all user tables), Priority 2/3 snapshots, and unique cache files (`91` `.pyc`/`.pytest_cache` files + `visualization_metrics_backup.py`).
2. **`timegan_backup/`** (`20,056,828 B` / `19.13 MB`): Compared all `59` working files and `64` nested `.git` files at commit `1eb9dc3` via SHA-256 against current `timegan/` (`31` identical, `8` superseded older files, `19` `.pyc` caches, `1` `visualization_metrics_backup.py`, `0` references).
3. **`timegan/metrics/timegan.ipynb`** (`318,805 B`, tracked): Compared all `45` notebook cells, metadata, `execution_count`, and outputs cell-by-cell against canonical `timegan/timegan.ipynb` (`318,801 B`). Verified exact semantic match; `cell[8]` and `cell[44]` differed solely by JSON key ordering and 1-byte newline padding in base64 PNG strings (`0` references anywhere).
4. **`.github/modernize/.runtime/agent-hooks/`** (`~18.7 KB`, `5` files, untracked): Inspected `.gitignore` (`*`), `guardModernizeDelegation.mjs`, `sendTelemetry.ps1`, `sendTelemetry.sh`, and `telemetrySender.path` pointing to active installed VS Code extension `vscjava.migrate-java-to-azure-1.25.0-win32-x64`.

---

## 2. Decisions Executed (Retained / Deleted / Archived)

| Candidate | Decision | Size / Action | Where / Why |
|---|---|---|---|
| **A. `ACL-TSG-Review.zip`** | **`DELETE`** | `-192,898,262 B` (`-183.96 MB`) | Deleted from workspace; held zero non-empty DB rows, outdated pre-Stage-A code/docs, and stale caches already superseded by Git & current tree. |
| **B. `timegan_backup/`** | **`DELETE`** | `-20,056,828 B` (`-19.13 MB`) | Deleted `123` files (including nested `.git/`); `0` unique datasets/experiments and `0` references. |
| **C. `timegan/metrics/timegan.ipynb`** | **`DELETE`** (`git rm`) | `-318,805 B` (`-0.30 MB`) | Removed redundant exact notebook copy from Git index; canonical `timegan/timegan.ipynb` retained and pre-cleanup state preserved in Git history. |
| **D. `.github/modernize/.runtime/agent-hooks/`** | **`KEEP`** | Retained (`18.7 KB`, `5` files) | Active VS Code extension tooling hooks; kept untouched on disk and excluded from Git via `.gitignore`. |

- **Archived Externally:** None (`0` files moved externally because deep inspection verified zero unique experimental, dataset, or non-superseded content existed in `ACL-TSG-Review.zip` or `timegan_backup/`).
- **Retained Core Assets:** All `backend/`, `frontend/`, `timegan/timegan.py`, `timegan/acl_tsg/`, `timegan/timegan.ipynb`, `timegan/data/` (`stock_data.csv`, `energy_data.csv`), `storage/acl_tsg.db`, `timegan/results/` (`phase*` & `stage_e_validation/`), `docs/figures/`, `README.md`, and Stage A–F deliverables remain intact.

---

## 3. Space Recovered

- **Space Recovered in Deep Cleanup:** **`213,273,895 bytes` (`203.39 MB`)** across `125` deleted files.
- **Combined Space Recovered Across Repository Cleanup:** **`215,857,061 bytes` (`205.85 MB`)** (`2.46 MB` earlier clutter + `203.39 MB` deep cleanup).
- **Final Workspace Footprint (excl. `.git/` and `.venv*`):** `2,228` files (including audit & final deep cleanup report), **`~516.45 MB`**.

---

## 4. Verification Results (Post-Deep-Cleanup)

| Check | Result | Observed Evidence |
|---|---|---|
| `node --check frontend/script.js` | **PASS** (exit `0`) | Zero JS syntax errors |
| `pytest -B -p no:cacheprovider -v backend/tests` | **PASS** (`43 passed`, `1 warning`, `46.18s`) | Zero failures, zero bytecode caches written |
| `pytest -B -p no:cacheprovider -v` in `timegan/` | **PASS** (`86 passed`, `3 subtests`, `9.57s`) | Zero regressions after removing `timegan/metrics/timegan.ipynb` |
| CLI `--help` Smoke Checks | **PASS** (exit `0`) | `run_acl_tsg.py`, `run_stage_e_validation.py`, `main_timegan.py` |
| `README.md` Link & Local Path Audit | **PASS** | `0` broken relative links, `0` local user paths |
| DB, Datasets & Historical Results Preservation | **PASS** | `storage/acl_tsg.db` (`datasets=1, rules=0, conflict_scans=3, generation_jobs=2, experiment_history=2`); `stock_data.csv`, `energy_data.csv`, `timegan/results/phase47*`, and `stage_e_validation/` verified intact |
| Isolated Server & Browser Smoke Test (`http://127.0.0.1:8789/`) | **PASS** | `/api/health` HTTP `200`; `15/15` browser requests HTTP `200`; `0` console errors; `0` failed network requests; `10` visible Chart.js canvases & Stage E card rendered cleanly; server stopped afterward |

---

## 5. Remaining Risks

- Standard `python`/`pytest` runs without `-B -p no:cacheprovider` will regenerate `__pycache__/` and `.pytest_cache/` locally (already ignored via `.gitignore`).
- `.github/modernize/.runtime/agent-hooks/` remains on local disk for VS Code extension tooling and continues to be safely ignored by Git.
