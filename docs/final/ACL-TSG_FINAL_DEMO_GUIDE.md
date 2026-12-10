# ACL-TSG — Final Application Demonstration Guide

This walkthrough provides a reproducible 12-step demonstration of the complete ACL-TSG web workbench on local CPU hardware (`Windows 10`, `Python 3.11.9`, `PyTorch 2.9.1+cpu`), noting exact expected outputs and feature boundaries honestly.

---

## Pre-Flight Reliability & Demo Boundaries

Before starting a live demonstration:
- **CPU Runtime Budget:** With the recommended generator settings (`epochs = 5, hidden_dim = 8, batch_size = 32, sequence_length = 8`), a **Baseline-only** run (`weights = empty`) finishes in **`~35–40s`**, while a **Baseline + ACL validation** run (`weights = 0.0, 0.1`) finishes in **`~75–90s`**. Avoid setting `epochs > 10` during a live demo unless time permits (`epochs=1` takes `~12s` as a fast smoke test but intentionally triggers Stage D undertraining warnings).
- **Concurrency Limit:** `max_active_jobs = 1` enforces one active training job at a time to protect CPU stability (`HTTP 409` on concurrent submissions).
- **Rule Enforcement Behavior:** Checking **"Strict rule enforcement"** blocks runs whenever custom hard rules or unsupported operators exist (since `repair_ohlcv` only enforces built-in OHLCV + domain invariants).
- **Cancellation Behavior:** Cancelling a **queued** job transitions immediately to `cancelled`; cancelling a **running** job stops safely at the next pipeline phase checkpoint (between Baseline fit, ACL fit, or post-processing), rather than interrupting mid-PyTorch batch.

---

## 12-Step Reproducible Demonstration Sequence

### 1. Start the Application
```powershell
.\.venv-project\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000/`. Confirm `/api/health` returns healthy status in the sidebar badge (`API Connected`).

### 2. Load a Dataset
Navigate to **Dataset Studio**:
- Click **"Load Sample stock_data.csv"** (or drag-and-drop a compliant OHLCV CSV via the upload box).
- *(Optional boundary check: uploading `timegan/data/energy_data.csv` demonstrates clean error rejection for missing OHLCV columns).*

### 3. Inspect and Validate the Dataset
- Verify dataset summary cards display `3,685` rows, `6` columns (`Adj_Close` handled cleanly), `OHLCV Compatible`, zero missing values, and the 5-row data preview table.

### 4. Configure Rules
Navigate to **Rules Manager**:
- Click **"+ Add Rule"** and create a soft rule: Name `soft_vol_2m`, Feature `volume`, Operator `ge`, Threshold `2000000`, Kind `soft`, Weight `1.0`, Tolerance `0.0`.
- Demonstrate editing rule tolerance or adding a conflicting hard rule temporarily (e.g., `low >= 500` combined with `high <= 400`).

### 5. Verify Rule Conflicts
Navigate to **Conflict Checker**:
- Click **"Run Conflict Scan"** / **"Verify Rules"**:
  - When contradictory hard rules exist, verify status reads **`UNSAT`**, conflicting provenance (`low <= high` partial order) appears, `can_train` reads **Blocked**, and **"Preview Fix"** / **"Apply Fix"** offers ranked bound/softening repairs.
  - Apply or delete the artificial contradiction and re-scan to confirm status updates cleanly to **`SAT`** (`Generation Permitted`).

### 6. Generate Baseline Data
Navigate to **Time-Series Generator**:
- Select the loaded `stock_data.csv`, keep recommended defaults (`seq_len = 8`, `epochs = 5`, `hidden_dim = 8`, `batch_size = 32`, `seed = 42`), leave **Logical Loss Candidate Weights** on Baseline-only (`""`), and click **"Start Generation Job"**.
- Observe progress transitions cleanly through Embedder -> Supervisor -> Joint Training -> Finalizing -> `completed` (`~35–40s`).

### 7. Generate ACL-TSG Data
In **Time-Series Generator**:
- Keep the exact same dataset and hyperparameters (`seq_len = 8`, `epochs = 5`, `hidden_dim = 8`, `batch_size = 32`, `seed = 42`), select **Logical Loss Candidate Weights** = `Compare [0.0, 0.1] on Validation Split`, and click **"Start Generation Job"** (`~75–90s`).
- Confirm completion shows `selected_logical_loss_weight` (`0.1` at `seed=42`) alongside separated pre-repair vs post-repair violation counts.

### 8. Inspect Raw and Repaired Outputs
Inside **Selected Job Status & Outputs**:
- Open the **Generated Data Preview** panel, switch between `baseline`, `repaired`, `acl`, and `acl_repaired`, page through rows via Next/Prev pagination, and inspect individual sequence OHLCV trajectories without loading the full file into memory.
- Confirm `baseline` raw built-in violations drop to **`0`** in `repaired` and `acl_repaired`.

### 9. Evaluate Fidelity and Diversity
Navigate to **Analytics & Research Evaluation**:
- Select the completed ACL-TSG run and click **"Load Evaluation"**:
  - Inspect Stage C/D summary cards (`Return Mean W1`, `Close Lvl W1` vs `Close Ret W1`, `Effective Rank` vs real test `19.94`, `Near-Dup @0.01`, `Collapse Type: low_rank_structural`, `TSTR Close RMSE` vs `TRTR = 0.01439`).
  - Inspect all `6` diagnostic Chart.js visualizations (`Distributions`, `ACF Lag Curve`, `2D PCA`, `2D t-SNE`, `OHLCV Close Sequence`, `Diversity Diagnostics`) and the `Return Correlation Heatmaps`.

### 10. Compare Baseline versus ACL
- Inspect **Within-Run Baseline vs ACL-TSG Comparison** right inside Analytics (or select two runs in **Side-by-Side Cross-Job Comparison** and click **"Compare Runs"**).
- Observe honest side-by-side deltas (`soft_vol_2m` slightly improved `109 -> 107`; statistical rank `4.0928 -> 4.1130`; marginal fidelity near-identical; `improved / worsened / equal` counts displayed openly).

### 11. Inspect Experiment History
Navigate to **Experiments**:
- Locate saved demonstration runs showing Dataset SHA-256, seed/model configuration, software stack, and summary metrics.
- Click **"Reproduce Config"** on a saved experiment (or **"Reproduce E2 Config in Generator"** on Analytics Stage E card) to verify parameters populate cleanly back into the Generator form.

### 12. Export Results
- From **Generator** Artifact Downloads, download `baseline_generated.csv`, `repaired_generated.csv`, `acl_generated.csv`, `acl_repaired.csv`, `comparison_report.json`, `configuration.json`, `scaler_information.json`, and `logical_loss_selection.json`.
- From **Analytics -> Side-by-Side Cross-Job Comparison**, click **"Export Comparison JSON"** to save the full compatibility-checked comparison artifact.
