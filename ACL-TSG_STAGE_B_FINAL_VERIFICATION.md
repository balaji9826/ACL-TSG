# ACL-TSG — Stage B Final Risk Verification Report

**Verification Date:** 2026-12-08  
**Scope:** Focused verification of the four Stage B operational risk areas against an isolated copy of `storage/acl_tsg.db` (`timegan/` untouched: `git diff --name-only timegan` empty; original `storage/acl_tsg.db` untouched).

---

## Executive Scorecard

| Risk Area | Status | Notes |
| --- | --- | --- |
| **1. Running Job Cancellation** | **PASS** *(after 2 demonstrated concurrency fixes in `job_runner.py`)* | Real `run_acl_tsg` stops cooperatively at the next TimeGAN epoch/phase print checkpoint (`0.06s` latency observed during 15-epoch Embedder training), ends in `cancelled`, never records `completed`, and cannot be overwritten by late worker updates or post-pipeline races. |
| **2. Dataset Deletion Integrity** | **PASS** | Inspected all SQLite foreign-key constraints; blocked `409 Conflict` for jobs and `experiment_history` references; preserved sibling files and sample CSV; verified atomic transaction rollback on mid-delete SQLite trigger failure (`500` sanitized, DB row + disk file preserved). |
| **3. Artifact Download Integrity** | **PASS** | Verified all 9 artifacts (`baseline`, `repaired`, `acl`, `acl_repaired`, `report`, `config`, `scaler`, `logical_loss_selection`, `logical_loss_history`) on a live `[0.0, 0.1]` run, verified baseline-only runs expose only 5 artifacts and return `404` for the 4 absent keys, and confirmed deleting an artifact on disk removes it cleanly from `available_artifacts`. |
| **4. Conflict Recommendation Integrity** | **PASS** | Tested `Preview Fix` (`apply=False`) and `Apply Fix` (`apply=True`) for both solver-generated recommendation types (`adjust_bound`, `change_to_soft`); verified unrelated rules remain unchanged; re-ran full conflict scan (`SAT`); verified unsupported rules report `UNKNOWN` (`hard_conflicts=0`) rather than contradictions. |

---

## Defects Demonstrated & Fixed During Verification

Two real concurrency defects in [backend/app/job_runner.py](file:///C:/Users/balaj/ACL-TSG/backend/app/job_runner.py) were exposed during live testing and fixed strictly within scope:

1. **Cross-Thread `redirect_stdout` Exception Leakage (`_StageCaptureStream`):**  
   - **Defect Observed:** `contextlib.redirect_stdout(capture)` replaces process-wide `sys.stdout`. While a worker thread executed `run_acl_tsg`, calling `print()` from another thread after `cancel_event.set()` routed into `_StageCaptureStream.write()` and raised `_JobCancelledError` on the caller thread (`verify_stage_b_risks.py` failed at `print(...)`).  
   - **Fix Applied:** Recorded `self._owner_thread_id = threading.get_ident()` in `_StageCaptureStream.__init__()` and forwarded writes from non-owner threads straight to `passthrough_stream` (`sys.__stdout__`), bypassing buffer parsing and cancellation raising. Also avoided overwriting `"Cancellation requested..."` `progress_message` with stage labels once `cancel_event.is_set()` is true.

2. **Post-Pipeline Commit-vs-Cancel Boundary Race (`_execute_job` vs `cancel_job`):**  
   - **Defect Observed:** When `POST /api/jobs/{id}/cancel` arrived during post-pipeline evaluation (after `run_acl_tsg` returned and passed `_check_cancelled("post-pipeline before result commit")` but before DB completion), `cancel_job` returned HTTP `200` (`"Cancellation requested"`), yet `_execute_job` still committed `generation_results` and transitioned the job to `status="completed"` (`job_799b03735c54`).  
   - **Fix Applied:** Wrapped `_check_cancelled("final result commit")`, `self.db.record_generation_result(...)`, `self.db.record_experiment_history(...)`, and `self.db.update_generation_job(..., status="completed", ...)` inside `with self._submit_lock:` in `_execute_job()` so final completion and cancellation serialize atomically (`cancel_job` either wins before commit so the job becomes `cancelled` with `result=None`, or arrives after commit and receives HTTP `409 Conflict`).

---

## Detailed Verification Results

### 1. Running Job Cancellation — **PASS**

- **Live Training Interruption (`epochs=15`, `sequence_length=8`, `hidden_dim=8`, `batch_size=8`):**  
  - Polled `GET /api/jobs/job_d2816e09d2a4` until `status="running"`, `progress_message="Training Embedder"` (`1.77s`).  
  - Called `POST /api/jobs/job_d2816e09d2a4/cancel` -> HTTP `200` (`status="running"`, `cancellation_requested=True`, `progress_message="Cancellation requested (waiting for safe checkpoint)"`).  
  - Transitioned to `status="cancelled"`, `progress_message="Cancelled"` within `0.06s` (interrupting at the next TimeGAN log checkpoint before Embedder finished all 15 epochs or reached Supervisor/Joint phases).  
  - Re-queried after `1.0s` wait: `status="cancelled"`, `result=None`, `Completed` never appeared in logs or status.
- **Post-Pipeline Boundary Race (`epochs=1`, `slow_eval` gate during `evaluate_rules_on_csv`):**  
  - After applying the `_submit_lock` fix, cancelling `job_72e6075fb989` right before result persistence returned HTTP `200` (`cancellation_requested=True`), cleanly aborted via `_check_cancelled("final result commit")`, persisted `status="cancelled"` and `result=None`, and never reported `"completed"`.
- **Honest Limitation:**  
  - Cancellation of running CPU training is **cooperative at print/stage checkpoints** (`TimeGAN` prints every `max(1, epochs // 10)` epochs and at phase boundaries, plus pre/post-pipeline checkpoints), not pre-emptive mid-step inside `optimizer.step()`. When `epochs < 10`, Embedder prints only at phase start/end, so a cancel request during an active sub-phase finishes that phase before raising `_JobCancelledError` at the next log or final-commit checkpoint. This avoids abrupt thread termination and protects PyTorch/SQLite state.

### 2. Dataset Deletion Integrity — **PASS**

- **Inspected All Foreign-Key Constraints (`sqlite_master`):**
  - `dataset_metadata.dataset_id -> datasets(id) ON DELETE CASCADE`
  - `generation_jobs.dataset_id -> datasets(id) ON DELETE RESTRICT`
  - `generation_results.job_id -> generation_jobs(id) ON DELETE CASCADE`
  - `experiment_history.dataset_id -> datasets(id) ON DELETE SET NULL` (guarded explicitly in `ACLTSGDatabase.delete_dataset` & `get_dataset_dependencies`!)
- **Checks Executed:**
  - Dataset referenced by terminal/cancelled jobs (`job_72e6075fb989`, `job_d2816e09d2a4`): `can_delete=False`, `DELETE` returned **HTTP `409 Conflict`**, dataset and CSV remained intact.
  - Dataset referenced only by standalone `experiment_history` (`job_id=None`, `exp_6365296c3e37`): `can_delete=False`, `DELETE` returned **HTTP `409 Conflict`**.
  - Unreferenced uploaded dataset (`free_ds.csv`) alongside unrelated file (`unrelated_keep.csv`):  
    - **Rollback verification:** Added a SQLite `BEFORE DELETE ON dataset_metadata` trigger raising `ABORT` -> `DELETE /api/datasets/{id}` returned HTTP `500` (`{"detail": "Database operation failed."}`), SQLite transaction rolled back cleanly (`GET /api/datasets/{id}` still `200`), and `free_ds.csv` remained on disk.  
    - Dropped trigger -> `DELETE` returned `200` (`deleted_file=True`), `free_ds.csv` removed, `unrelated_keep.csv` preserved.

### 3. Artifact Download Integrity — **PASS**

- **Baseline-Only Run (`job_d808a5dcc90b`, `logical_loss_weights=[]`):**  
  - `available_artifacts`: `['baseline', 'repaired', 'report', 'config', 'scaler']`.  
  - Downloading `acl`, `acl_repaired`, `logical_loss_selection`, or `logical_loss_history` returned **HTTP `404`**.
- **ACL `[0.0, 0.1]` Run (`job_cd60dc8274eb`, all 9 artifacts):**  
  - `available_artifacts`: `['baseline', 'repaired', 'report', 'config', 'scaler', 'acl', 'acl_repaired', 'logical_loss_selection', 'logical_loss_history']`.  
  - Every artifact returned HTTP `200`, matching expected `Content-Disposition` filename, `text/csv` / `application/json` `Content-Type`, valid parsed CSV (`32` rows × `['sequence_id', 'time_step', 'open', 'high', 'low', 'close', 'volume']`) or valid parsed JSON matching expected artifact keys (`comparison_report`, `configuration`, `scaler_information`, `logical_loss_selection`, `logical_loss_history`).
  - Unlinking `logical_loss_history.json` on disk immediately removed `'logical_loss_history'` from `available_artifacts` and returned HTTP `404` on download.

### 4. Conflict Recommendation Integrity — **PASS**

- **Rule Set Tested:** Contradicting hard rules `rec_min` (`close >= 200`, priority `90`) and `rec_max` (`close <= 100`, priority `50`), plus unrelated `unrel_soft` (`volume >= 50`, tolerance `0.1`) and `unrel_hard` (`open >= 1.0`).
- **Recommendation Types Verified (`adjust_bound`, `change_to_soft`):**  
  - Initial `POST /api/conflicts/scan` returned `status="unsat"`, `can_train=False`, recommending both `adjust_bound` (`200.0`) and `change_to_soft`.  
  - **`adjust_bound`:** `Preview Fix` (`apply=False`) returned `status="sat"`, `can_train=True`, `applied=False` without mutating DB; `Apply Fix` (`apply=True`) updated `rec_max`, kept `unrel_soft` (`50.0`, `tol=0.1`), `unrel_hard` (`1.0`), and `rec_min` (`200.0`) unchanged, and follow-up `POST /api/conflicts/scan` confirmed `status="sat"`, `can_train=True`.  
  - **`change_to_soft`:** Restored `rec_max <= 100`, ran `Preview Fix` (`apply=False`) then `Apply Fix` (`apply=True`), confirmed unrelated rules untouched and follow-up `POST /api/conflicts/scan` returned `status="sat"`, `hard_conflicts=0`, `soft_tradeoffs=1`.
- **Unsupported Rules vs Contradictions:**  
  - Added `unsup_vwap` (`feature="vwap"`, `operator="ge"`). `POST /api/conflicts/scan` returned `status="unknown"`, `can_train=False`, `hard_conflicts=[]`, `unknown_rule_ids=["unsup_vwap"]` — unsupported rules are never misrepresented as contradictions.

---

## Exact Commands & Post-Fix Verification Results

Executed after the final edit using `C:\Users\balaj\ACL-TSG\.venv-project\Scripts\python.exe` and `node`:

1. **`python verify_stage_b_risks.py` (isolated DB copy harness covering Risks 1–4):** **Exit code 0** (`ALL 4 STAGE B RISK VERIFICATION CHECKS COMPLETED SUCCESSFULLY`).
2. **`python -m pytest -v backend/tests`:** **27 passed, 1 warning** (`0` failures in `10.77s`).
3. **`python -m pytest -v` (in `timegan/`):** **86 passed, 3 subtests passed** (`0` failures in `11.78s`).
4. **`node --check frontend/script.js`:** **Exit code 0**.
5. **Original DB & TimeGAN Preservation:** `git diff --name-only timegan` = `''`; `ACLTSGDatabase().get_table_counts()` on `storage/acl_tsg.db` = `{'datasets': 1, 'rules': 0, 'conflict_scans': 3, 'generation_jobs': 2, 'experiment_history': 2}`.

## Files Changed During Risk Verification

- Modified: [backend/app/job_runner.py](file:///C:/Users/balaj/ACL-TSG/backend/app/job_runner.py) (`_StageCaptureStream` worker-thread isolation + `_submit_lock` atomic wrap around final result persistence and `status="completed"`).
- Added: [ACL-TSG_STAGE_B_FINAL_VERIFICATION.md](file:///C:/Users/balaj/ACL-TSG/ACL-TSG_STAGE_B_FINAL_VERIFICATION.md).

---

## Final Recommendation

**ACCEPT**

All four Stage B operational risk areas passed verification on live isolated runs after resolving the two demonstrated concurrency edge cases in `backend/app/job_runner.py`. No regressions were introduced, and the repository is ready for review before Stage C.
