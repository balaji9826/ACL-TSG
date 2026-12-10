# ACL-TSG Documentation Audit & Organization Report

- **Date:** 2026-12-10
- **Repository:** `ACL-TSG` (`master` branch)
- **Pre-Change Git Checkpoint:** Tag `checkpoint-pre-doc-reorg` at commit `45b9bfa` (`chore: finalize ACL-TSG repository cleanup`)
- **Commit / Push Status:** Organized locally and verified; curated commit prepared for `origin/master`.

---

## 1. Objective & Safety Guarantees

The repository root previously held 44 top-level documentation, presentation, audit, cleanup, and experimental files alongside `README.md`, `LICENSE`, and `.gitignore`. To make the repository clean, navigable, and academic-submission ready without discarding research evidence or altering scientific findings:

- Created structured subdirectories under `docs/`:
  - [`docs/final/`](docs/final/) — Final academic project deliverables, technical documentation, research paper, presentation deck, and demo guide.
  - [`docs/research/`](docs/research/) — Stage E multi-seed experimental evidence, Phase 1–4.7 consolidated experiment tables, and documented limitations.
  - [`docs/archive/`](docs/archive/) — Historical Stage A–D/F audits, intermediate verification reports, cleanup audits, and superseded initial drafts.
- Preserved [`README.md`](README.md) and [`LICENSE`](LICENSE) at the repository root.
- Preserved all source code (`backend/`, `frontend/`, `timegan/`), datasets (`timegan/data/`), SQLite database (`storage/`), tests, `docs/figures/`, upstream notebook (`timegan/timegan.ipynb`), and saved `timegan/results/` experimental artifacts untouched.
- Updated relative documentation and figure links cleanly without modifying experimental metrics, methodology, or conclusions.

---

## 2. Complete Inventory of Moved Files (`42` Files)

### A. Final Project Documents -> `docs/final/` (`8` files)

| Original Root Path | New Path | Git Tracking |
|---|---|---|
| `ACL-TSG_FINAL_TECHNICAL_DOCUMENTATION.md` | [`docs/final/ACL-TSG_FINAL_TECHNICAL_DOCUMENTATION.md`](docs/final/ACL-TSG_FINAL_TECHNICAL_DOCUMENTATION.md) | Tracked (`git mv`) |
| `ACL-TSG_RESEARCH_PAPER.md` | [`docs/final/ACL-TSG_RESEARCH_PAPER.md`](docs/final/ACL-TSG_RESEARCH_PAPER.md) | Tracked (`git mv`) |
| `ACL-TSG_FINAL_PROJECT_REPORT.md` | [`docs/final/ACL-TSG_FINAL_PROJECT_REPORT.md`](docs/final/ACL-TSG_FINAL_PROJECT_REPORT.md) | Tracked (`git mv`) |
| `ACL-TSG_FINAL_DEMO_GUIDE.md` | [`docs/final/ACL-TSG_FINAL_DEMO_GUIDE.md`](docs/final/ACL-TSG_FINAL_DEMO_GUIDE.md) | Tracked (`git mv`) |
| `ACL-TSG_FINAL_PRESENTATION.md` | [`docs/final/ACL-TSG_FINAL_PRESENTATION.md`](docs/final/ACL-TSG_FINAL_PRESENTATION.md) | Tracked (`git mv`) |
| `ACL-TSG_FINAL_PRESENTATION.pptx` | [`docs/final/ACL-TSG_FINAL_PRESENTATION.pptx`](docs/final/ACL-TSG_FINAL_PRESENTATION.pptx) | Untracked (`move`) |
| `ACL-TSG_FINAL_PRESENTATION.pdf` | [`docs/final/ACL-TSG_FINAL_PRESENTATION.pdf`](docs/final/ACL-TSG_FINAL_PRESENTATION.pdf) | Untracked (`move`) |
| `ACL-TSG_PRESENTATION_SPEAKER_NOTES.md` | [`docs/final/ACL-TSG_PRESENTATION_SPEAKER_NOTES.md`](docs/final/ACL-TSG_PRESENTATION_SPEAKER_NOTES.md) | Untracked (`move`) |

### B. Experimental Evidence & Limitations -> `docs/research/` (`9` files)

| Original Root Path | New Path | Scope |
|---|---|---|
| `ACL-TSG_STAGE_E1_EXPERIMENTAL_PROTOCOL.md` | [`docs/research/ACL-TSG_STAGE_E1_EXPERIMENTAL_PROTOCOL.md`](docs/research/ACL-TSG_STAGE_E1_EXPERIMENTAL_PROTOCOL.md) | Stage E experimental protocol |
| `ACL-TSG_STAGE_E2_MULTI_SEED_RESULTS.md` | [`docs/research/ACL-TSG_STAGE_E2_MULTI_SEED_RESULTS.md`](docs/research/ACL-TSG_STAGE_E2_MULTI_SEED_RESULTS.md) | `N = 5` paired multi-seed results |
| `ACL-TSG_STAGE_E3_METRIC_EVALUATION.md` | [`docs/research/ACL-TSG_STAGE_E3_METRIC_EVALUATION.md`](docs/research/ACL-TSG_STAGE_E3_METRIC_EVALUATION.md) | Multi-domain fidelity/diversity/compliance/TSTR |
| `ACL-TSG_STAGE_E4_STATISTICAL_ANALYSIS.md` | [`docs/research/ACL-TSG_STAGE_E4_STATISTICAL_ANALYSIS.md`](docs/research/ACL-TSG_STAGE_E4_STATISTICAL_ANALYSIS.md) | Exploratory statistical analysis |
| `ACL-TSG_STAGE_E5_ROBUSTNESS_REPORT.md` | [`docs/research/ACL-TSG_STAGE_E5_ROBUSTNESS_REPORT.md`](docs/research/ACL-TSG_STAGE_E5_ROBUSTNESS_REPORT.md) | Sequence length, regime & threshold probes |
| `ACL-TSG_STAGE_E6_FINAL_VERIFICATION.md` | [`docs/research/ACL-TSG_STAGE_E6_FINAL_VERIFICATION.md`](docs/research/ACL-TSG_STAGE_E6_FINAL_VERIFICATION.md) | Stage E final verification |
| `ACL-TSG_STAGE_E_COMPLETE_SUMMARY.md` | [`docs/research/ACL-TSG_STAGE_E_COMPLETE_SUMMARY.md`](docs/research/ACL-TSG_STAGE_E_COMPLETE_SUMMARY.md) | Consolidated Stage E summary |
| `EXPERIMENT_RESULTS.md` | [`docs/research/EXPERIMENT_RESULTS.md`](docs/research/EXPERIMENT_RESULTS.md) | Phase 1–4.7 baseline & diagnostic metrics |
| `LIMITATIONS.md` | [`docs/research/LIMITATIONS.md`](docs/research/LIMITATIONS.md) | Explicit limitations, non-claims & future work |

### C. Historical Audits, Stage Logs & Superseded Reports -> `docs/archive/` (`25` files)

- Initial Audits & Priority Reports: `ACL-TSG_COMPLETION_AUDIT.md`, `PRIORITY_2_IMPLEMENTATION_REPORT.md`, `PRIORITY_3_IMPLEMENTATION_REPORT.md`, `PROJECT_REPORT.md` *(superseded by `docs/final/ACL-TSG_FINAL_PROJECT_REPORT.md`)*, `FINALIZATION_SUMMARY.md`
- Stage A Reports: `ACL-TSG_STAGE_A_REPORT.md`, `ACL-TSG_STAGE_A_ACCEPTANCE_REPORT.md`
- Stage B Reports: `ACL-TSG_STAGE_B_REPORT.md`, `ACL-TSG_STAGE_B_FINAL_VERIFICATION.md`
- Stage C Reports: `ACL-TSG_STAGE_C_AUDIT.md`, `ACL-TSG_STAGE_C_CHECKPOINT.md`, `ACL-TSG_STAGE_C_METRIC_FIX_REPORT.md`, `ACL-TSG_STAGE_C_FINAL_VERIFICATION.md`
- Stage D Reports: `ACL-TSG_STAGE_D1_DIAGNOSIS_REPORT.md`, `ACL-TSG_STAGE_D2_IMPLEMENTATION_REPORT.md`, `ACL-TSG_STAGE_D3_EXPERIMENT_REPORT.md`, `ACL-TSG_STAGE_D4_FINAL_VERIFICATION.md`, `ACL-TSG_STAGE_D_COMPLETE_SUMMARY.md`
- Stage F Meta-Reports: `ACL-TSG_STAGE_F1_PROJECT_AUDIT.md`, `ACL-TSG_STAGE_F_FINAL_VERIFICATION.md`, `ACL-TSG_STAGE_F_COMPLETE_SUMMARY.md`
- Cleanup Reports: `ACL-TSG_REPOSITORY_CLEANUP_AUDIT.md`, `ACL-TSG_REPOSITORY_CLEANUP_FINAL_REPORT.md`, `ACL-TSG_FINAL_DEEP_CLEANUP_AUDIT.md`, `ACL-TSG_FINAL_DEEP_CLEANUP_REPORT.md`

---

## 3. Preserved & Untouched Files

- **Repository Root Files Remaining:** `.gitignore`, [`LICENSE`](LICENSE), [`README.md`](README.md), and this report (`ACL-TSG_DOCUMENTATION_ORGANIZATION_REPORT.md`).
- **Untouched Assets & Module Docs:**
  - [`docs/figures/`](docs/figures/) (`fig1_multiseed_fidelity_diversity.png` through `fig4_e5_robustness_sensitivity.png`)
  - [`timegan/timegan.ipynb`](timegan/timegan.ipynb) (upstream reference notebook cited in `timegan/README.md`)
  - [`timegan/LICENSE`](timegan/LICENSE) and [`frontend/vendor/LICENSE.chartjs.txt`](frontend/vendor/LICENSE.chartjs.txt)
  - [`timegan/results/`](timegan/results/) (including Stage E artifacts and Phase 2–4.7 per-run reports read by the API/tests)
  - All `backend/`, `frontend/`, `timegan/`, and `storage/` files (`0` code/test/data deletions).

---

## 4. Updated Relative Links & Navigation

- Updated [`README.md`](README.md): Added updated `docs/` folder structure diagram (`docs/final/`, `docs/research/`, `docs/archive/`, `docs/figures/`) and clean **Documentation** links pointing to all final and research documents.
- Updated [`timegan/README.md`](timegan/README.md): Updated top-level report links to `../docs/final/ACL-TSG_FINAL_PROJECT_REPORT.md`, `../docs/research/EXPERIMENT_RESULTS.md`, `../docs/research/LIMITATIONS.md`, and `../docs/archive/PROJECT_REPORT.md`.
- Updated `16` moved Markdown documents across `docs/final/`, `docs/research/`, and `docs/archive/` (`../figures/fig*.png`, `../../LICENSE`, `../../timegan/results/...`, `../../backend/...`, `../../frontend/...`, and cross-document links; replaced the single dead historical link to `visualization_metrics_backup.py` in `docs/archive/ACL-TSG_STAGE_C_AUDIT.md` with an inline historical note).

---

## 5. Verification Results (Post-Move)

| Check | Command / Scope | Result |
|---|---|---|
| Markdown & Figure Links | Regex & path verification across `42` Markdown docs (`README.md`, `timegan/README.md`, `docs/final/`, `docs/research/`, `docs/archive/`) | **PASS** — `166` links verified, **`0` broken links** (`12/12` embedded `fig1..fig4.png` paths verified) |
| Presentation & PDF Integrity | Open `docs/final/ACL-TSG_FINAL_PRESENTATION.pptx` & `ACL-TSG_FINAL_PRESENTATION.pdf` | **PASS** — `21` slides / `21` PDF pages |
| Frontend JS Syntax | `node --check frontend/script.js` | **PASS** — Exit code `0` |
| Backend Automated Tests | `.\.venv-project\Scripts\python.exe -m pytest -v backend/tests` | **PASS** — **`43 passed, 1 warning`** in `175.48s` |
| TimeGAN Automated Tests | `..\.venv-project\Scripts\python.exe -m pytest -v` (in `timegan/`) | **PASS** — **`86 passed, 3 subtests passed`** in `38.02s` |

---

## 6. Pending Git Actions (Awaiting User Approval)

Per safety instructions, **no commit or push was performed**. Working tree currently contains:
- `M README.md`, `M timegan/README.md`
- `39` `git mv` renames across `docs/archive/`, `docs/final/`, and `docs/research/` (with link adjustments reflected in `RM` status on modified docs)
- `3` moved untracked presentation files in `docs/final/` (`ACL-TSG_FINAL_PRESENTATION.pptx`, `ACL-TSG_FINAL_PRESENTATION.pdf`, `ACL-TSG_PRESENTATION_SPEAKER_NOTES.md`)
- `ACL-TSG_DOCUMENTATION_ORGANIZATION_REPORT.md` (this report)
- Existing untracked `timegan/results/stage_e_validation/` outputs (`e2_multiseed/`, `e5_robustness/`, summaries — left untouched)

Ready to stage and commit the organized documentation changes upon your confirmation.
