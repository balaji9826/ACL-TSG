# ACL-TSG — Stage A Final Acceptance Verification Report

**Verification Date:** 2026-12-08  
**Scope:** Non-mutating acceptance verification of Stage A implementation against the running application, isolated live execution traces, existing SQLite persistence (`storage/acl_tsg.db`), and automated test suites.  
**Repository Mutation Check:** Zero source files, SQLite records in `storage/acl_tsg.db`, or historical reports were modified during this verification (`git diff --name-only timegan` = empty; live UI/lifecycle tests executed against isolated temporary copies under the scratch directory).

---

## Summary Scorecard

| Area | Verification Item | Status | Summary |
| --- | --- | --- | --- |
| **1. Hard-Rule Lifecycle** | Supported-schema custom hard rule (creation → DB → job → generation → evaluation → repair → report → UI) | **PASS** | Created in SQLite, flagged `checked_post_generation_not_enforced` (`supported_for_training=false`, `supported_for_repair=false`), evaluated accurately post-repair (`32 → 32` violations), never reported as `0`. |
| **1. Hard-Rule Lifecycle** | Strict enforcement rejection (`strict_rule_enforcement=True` via API) | **PASS** | Blocked pre-flight with HTTP `400` naming the custom hard rule and explaining non-enforcement. |
| **1. Hard-Rule Lifecycle** | Unsupported custom hard rule (`feature="vwap"`, `operator="eq"`) | **PASS** | Saved via API (`POST /api/rules`), flagged `unknown` (`can_train=False`) by conflict scan, blocked HTTP `400` on job submission (`strict=False` and `strict=True`), and classified in `classify_rules_for_generation()`. (UI `+ Add Rule` modal restricts dropdowns to supported OHLCV features/operators.) |
| **1. Hard-Rule Lifecycle** | Frontend communication of enforcement status & breakdown | **PARTIAL** | Generator page displays `hard (check-only)`, `Constraint Enforcement Notice`, `Checked Hard Violations (Base → Repaired)`, and the 4 separated breakdown cards. However, **Analytics** still labels the combined total as `OHLCV Violations (Base → Repaired)` and there is no `strict_rule_enforcement` checkbox in the Generator form. |
| **2. Live UI Workflow** | Dashboard load (`http://127.0.0.1:8765/`) | **PASS** | HTTP `200`, 0 failed network requests on load; accurate SQLite counts (`1` dataset, `2` jobs, `0` rules, `3` scans, `2` demo runs, `8` research reports). Minor horizontal overflow at narrow viewport (`862x746`), clean at `1440x900`. |
| **2. Live UI Workflow** | Valid dataset upload (`valid_ohlcv.csv`, 72 rows) | **PASS** | `POST /api/datasets/upload` HTTP `200`; `72` rows, `6` columns, Quality `100`, `Generation Ready`. |
| **2. Live UI Workflow** | Invalid dataset upload (`invalid_dataset.csv`) | **PASS** | Rejected immediately with HTTP `400` and error toast (`Missing required OHLCV column(s): volume...`); invalid file not persisted to SQLite. |
| **2. Live UI Workflow** | Rule creation (`ui_hard_close`) | **PASS** | Modal submitted `POST /api/rules` HTTP `200`; rendered rule card cleanly. |
| **2. Live UI Workflow** | Job submission & live status updates | **PASS** | `POST /api/jobs` HTTP `202` (`job_5ae6877d249a`); UI polled transitions through `QUEUED` → `Preparing dataset input` → `Running acl_tsg.pipeline.run_acl_tsg` → `Joint Training` → `Finalizing outputs and OHLCV repair` → `COMPLETED`. |
| **2. Live UI Workflow** | Results display (Generator & Analytics) | **PARTIAL** | Generator breakdown matches CSV facts (`0 → 0` built-in OHLCV, `32 → 32` user hard, `0 → 0` user soft, `0` unsupported). Analytics shows accurate `32 → 32` value but retains the ambiguous `OHLCV Violations (Base → Repaired)` label. |
| **2. Live UI Workflow** | Artifact downloads | **PASS** | Downloaded `job_5ae6877d249a_repaired_generated.csv` (`3,221` bytes) and `job_5ae6877d249a_comparison_report.json` (`15,862` bytes) via `/api/jobs/{id}/artifacts/{key}`. |
| **3. Regression** | Baseline TimeGAN & OHLCV projection preservation | **PASS** | Zero modifications in `timegan/`; `timegan` pytest suite: `86 passed, 3 subtests passed`; `backend/tests` suite: `23 passed`. |
| **3. Regression** | Existing `storage/acl_tsg.db` & generated artifact downloads | **PASS** | Existing DB untouched (`datasets=1`, `rules=0`, `conflict_scans=3`, `generation_jobs=2`, `experiment_history=2`); all artifacts for `job_eebfd537bb27` and `job_332e491d4cd8` downloaded HTTP `200`. |

---

## 1. Hard-Rule Lifecycle Trace Evidence

Executed end-to-end against an isolated temporary SQLite database and temporary storage using real `acl_tsg.pipeline.run_acl_tsg` (`epochs=1`, `sequence_length=8`, `hidden_dim=4`, `batch_size=8`, 72-row OHLCV dataset):

### A. Supported-Schema Custom Hard Rule + Soft Rule
1. **Creation & DB Persistence:**  
   Created `hard_close_ge_999999` (`feature="close"`, `operator="ge"`, `threshold=999999.0`, `kind="hard"`) and `soft_vol_ge_500000` (`feature="volume"`, `operator="ge"`, `threshold=500000.0`, `kind="soft"`) via `POST /api/rules` (`200`). `ACLTSGDatabase.get_rule("hard_close_ge_999999")` confirmed `kind="hard"`, `enabled=True`.
2. **Strict Enforcement Check:**  
   `POST /api/jobs` with `"strict_rule_enforcement": true` returned **HTTP `400`**:  
   `"Strict rule enforcement blocked job: custom hard rule(s) ['hard_close_ge_999999'] cannot be enforced during TimeGAN logical training or OHLCV projection repair..."`
3. **Configuration & Generation (`strict_rule_enforcement=False`):**  
   `POST /api/jobs` returned **HTTP `202`** with job config recording `"custom_hard_rule_ids_checked": ["hard_close_ge_999999"]`, `"custom_hard_rules_enforced": false`, `"soft_rule_ids": ["soft_vol_ge_500000"]`, `"unsupported_rule_ids": []`, `"recovery_input_skip": false`.
4. **Evaluation, Repair & Final Report:**  
   - Generated CSV columns (`baseline_generated.csv` and `repaired_generated.csv`): `['sequence_id', 'time_step', 'open', 'high', 'low', 'close', 'volume']` (`32` rows).  
   - `repair_ohlcv` enforced built-in OHLCV invariants (`builtin_ohlcv`: `0 -> 0`) but did **not** alter `close` to satisfy `>= 999999.0` (custom hard rule was **checked only**, not enforced).  
   - `comparison_report.json` (`constraint_breakdown`):  
     - `builtin_ohlcv`: `before_repair_violations=0`, `after_repair_violations=0` (`enforced_by: "ohlcv_projection_repair"`).  
     - `user_hard_rules`: `checked_count=1`, `enforced_count=0`, `enforcement_status="checked_post_generation_not_enforced"`, `before_repair_violations=32`, `after_repair_violations=32`, `failing_after_ids=["hard_close_ge_999999"]`.  
     - `user_soft_rules`: `checked_count=1`, `used_in_logical_training=false`, `before_repair_violations=32`, `after_repair_violations=32`.  
     - `totals`: `pre_repair_hard_violations=32`, `post_repair_hard_violations=32`, `post_repair_all_checked_violations=64`.  
     - `warnings`: Explicitly noted both post-generation-only checking and the 32 post-repair violations.  
   - Independent Pandas check of `baseline_generated.csv` and `repaired_generated.csv` matched `constraint_breakdown` exactly (`32` failing rows before/after for both rules), and `generation_results.repaired_violations` recorded `32` (never falsely `0`).

### B. Unsupported Custom Hard Rules
1. **Creation & DB Persistence:**  
   Created `hard_vwap_min` (`feature="vwap"`, `operator="ge"`, `threshold=50.0`, `kind="hard"`) and `hard_close_eq` (`feature="close"`, `operator="eq"`, `threshold=100.0`, `kind="hard"`) via `POST /api/rules` (`200`).
2. **Conflict Scan & Pre-Flight Block:**  
   - `POST /api/conflicts/scan` returned `status="unknown"`, `can_train=False`, `unknown_rule_ids=["hard_close_eq", "hard_vwap_min"]`.  
   - `POST /api/jobs` returned **HTTP `400`** under both `strict_rule_enforcement=False` and `strict_rule_enforcement=True`:  
     `"Active rules failed conflict detection (status=unknown, hard_conflicts=0, unknown_rules=['hard_close_eq', 'hard_vwap_min'])."`
   - Direct unit check on `classify_rules_for_generation()` in `backend/app/job_runner.py` confirmed both rules are placed into `unsupported_rules` with clear reasons.

### C. Frontend Communication Findings (`frontend/index.html`, `frontend/script.js`)
- **Accurate in Generator (`frontend/script.js` lines 1353–1476):**  
  - Active rules badge shows `hard (check-only)`.  
  - Completed job renders `Constraint Enforcement Notice`, `Checked Hard Violations (Base → Repaired): 32 → 32`, and 4 separate breakdown tiles (`Built-in OHLCV (Enforced)`, `User Hard Rules (Checked Only)`, `User Soft Rules`, `Unsupported Rules`).
- **Discrepancy / Gap 1 — Analytics Label (`frontend/script.js` line 1537):**  
  - `renderAnalyticsPage()` displays `res.baseline_violations → res.repaired_violations` (`32 → 32`) under the heading `OHLCV Violations (Base → Repaired)` rather than `Checked Hard Violations`, and omits the 4-category breakdown. While it does **not** report a false zero, the label conflates built-in OHLCV with checked user hard rules when custom hard rules exist.
- **Discrepancy / Gap 2 — Missing UI Control for `strict_rule_enforcement` (`frontend/index.html` lines 523–574, `frontend/script.js` lines 1248–1262):**  
  - `GenerationJobRequest.strict_rule_enforcement` exists and works in the API, but the Generator form does not expose a checkbox/toggle for it (browser submissions default to `false`).

---

## 2. Live UI Workflow Verification Evidence (`http://127.0.0.1:8765/`)

Verified via headless browser automation against an isolated Uvicorn instance serving a copy of `storage/acl_tsg.db`:

1. **Dashboard Load:** HTTP `200`, 0 failed requests. Initial counts: `1` dataset, `2` jobs, `0` rules, `3` scans (`Latest: SAT`), `2` demo runs, `8` research reports.
2. **Valid Upload (`valid_ohlcv.csv`):** `POST /api/datasets/upload` HTTP `200`; toast `"valid_ohlcv.csv: 72 rows, 6 columns saved to SQLite"`; Validation card: `Generation Ready`, `original_chronological`, `0` duplicate timestamps, `0` invalid OHLCV rows.
3. **Invalid Upload (`invalid_dataset.csv`):** Rejected at `POST /api/datasets/upload` with HTTP `400` (`"Missing required OHLCV column(s): volume..."`); not added to SQLite saved datasets. *(Note: secondary non-numeric check `"abc"` in `Open` was masked because missing required column validation fails first, as expected.)*
4. **Rule Creation (`ui_hard_close`):** Added via `+ Add Rule` modal (`close ge 999999`, `hard`); `POST /api/rules` returned HTTP `200` and card rendered.
5. **Job Submission & Polling (`job_5ae6877d249a`):** Submitted on `valid_ohlcv.csv` (`epochs=1`, `sequence_length=8`, `hidden_dim=4`, `batch_size=8`), returned HTTP `202`, transitioned cleanly through `QUEUED` → `Preparing dataset input` → `Running acl_tsg.pipeline.run_acl_tsg` → `Joint Training` → `Finalizing outputs and OHLCV repair` → `COMPLETED` (`1.85s train / 6.03s total`).
6. **Results Display:** `Checked Hard Violations (Base → Repaired): 32 → 32`; `Built-in OHLCV (Enforced): 0 → 0`; `User Hard Rules (Checked Only): 32 → 32 (1 rule(s) · not enforced)`; `User Soft Rules: 0 → 0`; `Unsupported Rules: 0`; `Constraint Enforcement Notice` displayed verbatim.
7. **Artifact Downloads:** Clicked `Download Repaired CSV` (`3,221` bytes) and `Comparison Report JSON` (`15,862` bytes); both downloaded cleanly.
8. **Analytics Page:** Rendered `job_5ae6877d249a · Completed` with `32 → 32` under `OHLCV Violations (Base → Repaired)` (see Gap 1 above).

---

## 3. Regression & Legacy Data Verification Evidence

1. **Automated Test Suites (`C:\Users\balaj\ACL-TSG\.venv-project\Scripts\python.exe`):**
   - `timegan/`: **86 passed, 3 subtests passed** (baseline TimeGAN parity, logical loss, projection, diversity, phase diagnostics unchanged).
   - `backend/tests/`: **23 passed** (includes [test_stage_a.py](file:///C:/Users/balaj/ACL-TSG/backend/tests/test_stage_a.py), [test_api.py](file:///C:/Users/balaj/ACL-TSG/backend/tests/test_api.py), [test_db.py](file:///C:/Users/balaj/ACL-TSG/backend/tests/test_db.py), [test_csv_validation.py](file:///C:/Users/balaj/ACL-TSG/backend/tests/test_csv_validation.py), [test_generation_jobs.py](file:///C:/Users/balaj/ACL-TSG/backend/tests/test_generation_jobs.py)).
   - `node --check frontend/script.js`: **exit 0**.
2. **Real Database & Artifact Read-Only Verification (`storage/acl_tsg.db`):**
   - Counts untouched: `{'datasets': 1, 'rules': 0, 'conflict_scans': 3, 'generation_jobs': 2, 'experiment_history': 2}`.
   - `/api/jobs/job_eebfd537bb27`: artifacts `['baseline', 'repaired', 'report', 'config', 'scaler']` all downloaded HTTP `200` (`442,277`, `442,277`, `12,435`, `1,114`, `751` bytes).
   - `/api/jobs/job_332e491d4cd8`: artifacts `['baseline', 'repaired', 'report', 'config', 'scaler']` all downloaded HTTP `200` (`442,277`, `442,277`, `12,436`, `1,114`, `751` bytes).
   - `/api/experiments`: both existing `demonstration_run` entries (`exp_82003c577988`, `exp_670ba7ff9fa0`) reported `artifact_dir_exists: True`.
   - `/api/research/phases`: `8` historical Phase 2–4.7 reports returned (`readonly: True`).

---

## Known Limitations & Non-Critical Observations

1. **Custom Hard Rules Are Check-Only (`timegan/acl_tsg/` Scope):** By design in Stage A (preserving baseline TimeGAN & `repair_ohlcv`), custom scalar `hard` rules are verified by conflict detection and checked post-generation before and after repair, not projected or trained directly.
2. **Analytics Card Label ([frontend/script.js](file:///C:/Users/balaj/ACL-TSG/frontend/script.js#L1537)):** Still reads `OHLCV Violations (Base → Repaired)` for `res.baseline_violations → res.repaired_violations` when user hard rules are active.
3. **Missing `strict_rule_enforcement` UI Toggle ([frontend/index.html](file:///C:/Users/balaj/ACL-TSG/frontend/index.html#L525-L567)):** Available in `POST /api/jobs` API (`GenerationJobRequest.strict_rule_enforcement`), not yet exposed as a form input in the Generator UI.
4. **Responsive Layout Polish:** Minor horizontal overflow of header actions at narrow viewport width (`862x746`) and un-spaced metric row label/value flex in Data Quality Analysis (`Completeness100%`).

## Remaining Critical Issues

**None.** All P0 correctness, custom hard-rule honesty, non-blocking CSV upload, path safety, error sanitization, and regression checks passed without data loss or fabricated zero-violation results.

---

## Final Recommendation

**ACCEPT**

Stage A satisfies all P0 correctness, data integrity, and security acceptance criteria while preserving the TimeGAN baseline, historical research artifacts, and existing SQLite database. The two minor frontend polish items noted above (updating the Analytics violation label and adding a `strict_rule_enforcement` checkbox to Generator Configuration) are non-blocking and can either be addressed cleanly as part of Stage B UI work or patched prior to Stage B if desired.
