"""FastAPI application for ACL-TSG (Priority 3: Live Generation & CSV Integration)."""

from __future__ import annotations

from contextlib import asynccontextmanager
import csv
from dataclasses import asdict
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import sys
from typing import Any
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

REPO_ROOT = Path(__file__).resolve().parents[2]
TIMEGAN_DIR = REPO_ROOT / "timegan"
if str(TIMEGAN_DIR) not in sys.path:
    sys.path.insert(0, str(TIMEGAN_DIR))

from acl_tsg.conflicts import detect_conflicts, recommend_resolutions, verify_rule_change  # noqa: E402
from acl_tsg.rules import Rule, RuleKind  # noqa: E402
from backend.app.csv_processor import analyze_ohlcv_dataframe  # noqa: E402
from backend.app.db import (  # noqa: E402
    ACLTSGDatabase,
    DEFAULT_DB_PATH,
    DatabaseArtifactMissingError,
    DatabaseConflictError,
    DatabaseError,
    DatabaseNotFoundError,
)
from backend.app.evaluator import (  # noqa: E402
    EvaluationConfig,
    compare_generation_runs,
    evaluate_generation_outputs,
    sanitize_json,
)
from backend.app.job_runner import (  # noqa: E402
    DEFAULT_EXPERIMENTS_DIR,
    JobExecutionManager,
    _rules_signature,
    serialize_rule,
    to_acl_rule,
)
from backend.app.schemas import (  # noqa: E402
    ConflictScanListResponse,
    ConflictScanRecord,
    ConflictScanRequest,
    DatasetDeleteResponse,
    DatasetDependenciesResponse,
    DatasetListResponse,
    DatasetRecord,
    DatasetUploadResponse,
    ExperimentHistoryListResponse,
    ExperimentHistoryRecord,
    GeneratedPreviewResponse,
    GenerationJobDetailResponse,
    GenerationJobListResponse,
    GenerationJobRecord,
    GenerationJobRequest,
    HealthCounts,
    HealthResponse,
    HistoricalPhaseSummary,
    HistoricalResearchResponse,
    JobCancelResponse,
    RuleDeleteResponse,
    RuleInput,
    RuleListResponse,
    RuleRecord,
    ServiceStatusResponse,
    VerifyRuleChangeRequest,
    VerifyRuleChangeResponse,
)

DEFAULT_UPLOAD_DIR = REPO_ROOT / "storage" / "uploads"
FRONTEND_DIR = REPO_ROOT / "frontend"
SAMPLE_STOCK_CSV = TIMEGAN_DIR / "data" / "stock_data.csv"
MAX_FILE_SIZE = 500 * 1024 * 1024
logger = logging.getLogger("acl_tsg.api")


def _sanitize_client_message(message: str) -> str:
    """Strip local repository and OS filesystem paths from error details."""
    cleaned = str(message).replace(str(REPO_ROOT), "<workspace>")
    cleaned = re.sub(r"[A-Za-z]:\\[^\s'\";]+", "<path>", cleaned)
    cleaned = re.sub(r"/(?:Users|home|tmp|var|etc|opt|srv)/[^\s'\";]+", "<path>", cleaned)
    return cleaned


def _read_bounded_generated_preview_sync(
    *,
    csv_path: Path,
    job_id: str,
    artifact: str,
    available_preview_artifacts: list[str],
    offset: int,
    limit: int,
    sequence_id: int | None,
) -> dict[str, Any]:
    """Stream generated CSV rows in bounded memory for table pagination and sequence plotting."""
    rows: list[dict[str, Any]] = []
    sequence_ids: list[int] = []
    seen_sequences: set[int] = set()
    selected_seq: int | None = sequence_id
    chart_series: list[dict[str, Any]] = []
    columns: list[str] = []
    total_rows = 0

    def _parse_cell(val: str | None) -> Any:
        if val is None or val == "":
            return None
        try:
            num = float(val)
            if not math.isfinite(num):
                return None
            if float(int(num)) == num and ("." not in val and "e" not in val.lower()):
                return int(num)
            return num
        except ValueError:
            return val

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        seq_col = next((c for c in columns if c.strip().lower() == "sequence_id"), None)
        step_col = next((c for c in columns if c.strip().lower() == "time_step"), None)

        for idx, raw_row in enumerate(reader):
            total_rows += 1
            parsed_row = {col: _parse_cell(raw_row.get(col)) for col in columns}
            row_seq: int | None = None
            if seq_col is not None and parsed_row.get(seq_col) is not None:
                try:
                    row_seq = int(parsed_row[seq_col])
                    if row_seq not in seen_sequences and len(sequence_ids) < 500:
                        seen_sequences.add(row_seq)
                        sequence_ids.append(row_seq)
                    if selected_seq is None:
                        selected_seq = row_seq
                except (TypeError, ValueError):
                    row_seq = None

            if offset <= idx < offset + limit:
                rows.append(parsed_row)

            matches_seq = (
                row_seq == selected_seq
                if seq_col is not None and selected_seq is not None
                else idx < 256
            )
            if matches_seq and len(chart_series) < 256:
                chart_series.append(
                    {
                        "time_step": parsed_row.get(step_col) if step_col else idx,
                        "open": parsed_row.get("open", parsed_row.get("Open")),
                        "high": parsed_row.get("high", parsed_row.get("High")),
                        "low": parsed_row.get("low", parsed_row.get("Low")),
                        "close": parsed_row.get("close", parsed_row.get("Close")),
                        "volume": parsed_row.get("volume", parsed_row.get("Volume")),
                    }
                )

    return {
        "job_id": job_id,
        "artifact": artifact,
        "available_preview_artifacts": available_preview_artifacts,
        "total_rows": total_rows,
        "offset": offset,
        "limit": limit,
        "columns": columns,
        "rows": rows,
        "sequence_ids": sequence_ids,
        "selected_sequence_id": selected_seq,
        "chart_series": chart_series,
    }


def _process_uploaded_dataset_sync(
    *,
    db: ACLTSGDatabase,
    saved_path: Path,
    safe_name: str,
    total_size: int,
) -> dict[str, Any]:
    """Parse, validate, hash, and persist an uploaded dataset synchronously."""
    separator = "\t" if saved_path.suffix.lower() == ".tsv" else ","
    frame = pd.read_csv(saved_path, sep=separator)
    if frame.empty or len(frame.columns) == 0:
        raise ValueError("The dataset contains no data.")

    analysis = analyze_ohlcv_dataframe(frame, is_sample_stock=False)
    file_hash = _sha256_file(saved_path)
    return db.create_dataset(
        filename=safe_name,
        stored_path=saved_path,
        source_type="upload",
        file_size_bytes=total_size,
        sha256=file_hash,
        row_count=analysis["row_count"],
        column_count=analysis["column_count"],
        ohlcv_compatible=analysis["ohlcv_compatible"],
        missing_values=analysis["missing_values"],
        missing_percentage=analysis["missing_percentage"],
        has_timestamp=analysis["has_timestamp"],
        timestamp_column=analysis["timestamp_column"],
        columns=analysis["columns"],
        column_stats=analysis["column_stats"],
        preview=analysis["preview"],
        quality=analysis["quality"],
        ohlcv_mapping=analysis["ohlcv_mapping"],
        validation=analysis["validation"],
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json_if_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _collect_historical_research_phases() -> list[dict[str, Any]]:
    results_dir = TIMEGAN_DIR / "results"
    phases: list[dict[str, Any]] = []

    # Phase 2
    p2_path = results_dir / "phase2_fidelity_return_stock_seed42_20261203_145412_263274" / "statistical_temporal_fidelity_report.json"
    p2 = _read_json_if_file(p2_path)
    if p2 is not None:
        m = p2.get("metrics", {})
        tstr = m.get("predictive_utility", {}).get("metrics", {})
        td = m.get("temporal_diversity", {}).get("statistics", {})
        ret_w1 = m.get("return_distribution_distances", {}).get("synthetic_baseline", {}).get("real_test", {})
        phases.append({
            "phase": "Phase 2",
            "title": "Return-Feature Pipeline Statistical & Temporal Fidelity",
            "status": "completed",
            "artifact_path": p2_path.relative_to(REPO_ROOT).as_posix(),
            "available": True,
            "summary": {
                "baseline_violations": p2.get("rule_validation", {}).get("synthetic_baseline", {}).get("total_rule_violations"),
                "repaired_violations": p2.get("rule_validation", {}).get("synthetic_repaired", {}).get("total_rule_violations"),
                "close_return_w1_vs_test": ret_w1.get("close_log_return", {}).get("wasserstein_1"),
                "tstr_repaired_mean_rmse": tstr.get("tstr_synthetic_repaired", {}).get("mean_feature_rmse"),
                "trtr_mean_rmse": tstr.get("trtr_real_training", {}).get("mean_feature_rmse"),
                "synthetic_effective_rank": td.get("synthetic_baseline", {}).get("effective_covariance_rank"),
                "real_test_effective_rank": td.get("real_test", {}).get("effective_covariance_rank"),
            },
        })

    # Phase 3.5
    p35_path = results_dir / "phase35_effectiveness_20261203_155526_279340" / "phase35_effectiveness_report.json"
    p35 = _read_json_if_file(p35_path)
    if p35 is not None:
        phases.append({
            "phase": "Phase 3.5",
            "title": "Differentiable Logical Loss Effectiveness Study",
            "status": "completed",
            "artifact_path": p35_path.relative_to(REPO_ROOT).as_posix(),
            "available": True,
            "summary": {
                "seeds": [17, 42, 73],
                "candidate_weights": [0, 0.01, 0.1, 1],
                "active_logical_steps": 0,
                "raw_violations": 0,
                "held_out_test_rows_read": 0,
                "finding": "Zero raw OHLCV violations at weight 0 yielded zero active logical-loss steps.",
            },
        })

    # Phase 4.1
    p41_path = results_dir / "phase41_acf_calibration_20261203_164955_811237" / "phase41_report.json"
    p41 = _read_json_if_file(p41_path)
    if p41 is not None:
        phases.append({
            "phase": "Phase 4.1",
            "title": "Baseline Parity & Fixed Lag-1 ACF Calibration",
            "status": "completed",
            "artifact_path": p41_path.relative_to(REPO_ROOT).as_posix(),
            "available": True,
            "summary": {
                "overall_parity_pass": p41.get("parity", {}).get("overall_parity_pass"),
                "selected_coefficient": p41.get("selected_coefficient"),
                "selected_validation_mean_acf_error": p41.get("selected_validation_mean_acf_error"),
                "held_out_test_rows_read": 0,
            },
        })

    # Phase 4.2
    p42_path = results_dir / "phase42_temporal_collapse_20261203_192555" / "phase42_temporal_collapse_metrics.json"
    p42 = _read_json_if_file(p42_path)
    if p42 is not None:
        phases.append({
            "phase": "Phase 4.2",
            "title": "Temporal Collapse Diagnosis (Read-Only)",
            "status": "completed_no_go",
            "artifact_path": p42_path.relative_to(REPO_ROOT).as_posix(),
            "available": True,
            "summary": {
                "decision": "NO-GO for fixed ACF tuning",
                "held_out_test_rows_read": 0,
                "finding": "Confirmed both cross-sequence near-duplicate collapse and within-sequence amplitude compression.",
            },
        })

    # Phase 4.3
    p43_path = results_dir / "phase43_training_stage_diversity_20261203_201257_689645" / "experiment_summary.json"
    p43 = _read_json_if_file(p43_path)
    if p43 is not None:
        phases.append({
            "phase": "Phase 4.3",
            "title": "Training-Stage Diversity Diagnosis",
            "status": p43.get("status", "completed"),
            "artifact_path": p43_path.relative_to(REPO_ROOT).as_posix(),
            "available": True,
            "summary": {
                "total_wall_seconds": p43.get("total_wall_seconds"),
                "held_out_test_rows_read": p43.get("held_out_test_rows_read", 0),
                "finding": "Low diversity exists at init; Generator rank contracts from 5.090 to 1.383 during joint training.",
            },
        })

    # Phase 4.5
    p45_path = results_dir / "phase45_joint_objective_ablation_20261203_211026_151390" / "arm_a_parity_gate.json"
    p45 = _read_json_if_file(p45_path)
    if p45 is not None:
        phases.append({
            "phase": "Phase 4.5",
            "title": "Reduced Joint-Objective Ablation (Arms A-F)",
            "status": "completed",
            "artifact_path": p45_path.relative_to(REPO_ROOT).as_posix(),
            "available": True,
            "summary": {
                "arm_a_parity_passed": p45.get("all_passed"),
                "arms": ["A", "B", "C", "D", "E", "F"],
                "held_out_test_rows_read": 0,
                "finding": "Single-term joint objective ablations did not restore effective sequence rank.",
            },
        })

    # Phase 4.6
    p46_path = results_dir / "phase46_latent_noise_diagnosis_20261203_214140_700323" / "phase46_latent_noise_diagnosis.md"
    if p46_path.is_file():
        phases.append({
            "phase": "Phase 4.6",
            "title": "Latent Noise Utilization & Recovery Probe",
            "status": "completed",
            "artifact_path": p46_path.relative_to(REPO_ROOT).as_posix(),
            "available": True,
            "summary": {
                "held_out_test_rows_read": 0,
                "finding": "Ruled out endpoint sigmoid saturation; isolated Recovery output-head amplitude attenuation.",
            },
        })

    # Phase 4.7 (completed under Python 3.14.0 / PyTorch 2.13.0+cpu)
    p47_path = results_dir / "phase47_recovery_input_skip_20261204_001703_234452" / "phase47_comparison_report.json"
    p47 = _read_json_if_file(p47_path)
    if p47 is not None:
        agg = p47.get("aggregate_results", {})
        base = agg.get("baseline", {})
        skip = agg.get("recovery_input_skip", {})
        phases.append({
            "phase": "Phase 4.7",
            "title": "Final Recovery Input-Skip Experiment (Matched Runtime)",
            "status": p47.get("status", "completed"),
            "artifact_path": p47_path.relative_to(REPO_ROOT).as_posix(),
            "available": True,
            "summary": {
                "baseline_parity_passed": p47.get("baseline_parity", {}).get("all_passed"),
                "total_wall_seconds": p47.get("total_wall_seconds"),
                "held_out_test_rows_read": p47.get("configuration", {}).get("held_out_test_rows_read", 0),
                "baseline_recovery_gain_mean": base.get("recovery_projected_perturbation_gain", {}).get("mean"),
                "skip_recovery_gain_mean": skip.get("recovery_projected_perturbation_gain", {}).get("mean"),
                "baseline_flat_rank_mean": base.get("recovery_output_flattened_effective_rank", {}).get("mean"),
                "skip_flat_rank_mean": skip.get("recovery_output_flattened_effective_rank", {}).get("mean"),
                "baseline_raw_violations_mean": base.get("raw_rule_violations", {}).get("mean"),
                "skip_raw_violations_mean": skip.get("raw_rule_violations", {}).get("mean"),
                "decision": "Keep recovery_input_skip=False by default; preserve original TimeGAN baseline.",
            },
        })

    # Stage E (Multi-Seed & Robustness Validation)
    se_path = results_dir / "stage_e_validation" / "stage_e_summary.json"
    se = _read_json_if_file(se_path)
    if se is not None:
        e2 = se.get("e2_multiseed", {})
        e2_stats = e2.get("statistics", {}).get("metrics", {})
        e2_eff = e2.get("statistics", {}).get("efficiency", {})
        phases.append({
            "phase": "Stage E",
            "title": "Multi-Seed & Robustness Research Validation (N=5 Paired Seeds)",
            "status": "completed",
            "artifact_path": se_path.relative_to(REPO_ROOT).as_posix(),
            "available": True,
            "summary": {
                "seeds": e2.get("seeds"),
                "soft_rule": e2.get("rule"),
                "selected_weights_per_seed": [
                    (r.get("config") or {}).get("selected_logical_loss_weight")
                    for r in e2.get("runs", [])
                ],
                "exploratory_note": "N=5 paired seeds (two-sided exact Wilcoxon min p=0.0625 > 0.05; inferential p-values are exploratory only).",
                "soft_rule_violations_baseline_mean": (e2_stats.get("soft_rule_violations") or {}).get("baseline_summary", {}).get("mean"),
                "soft_rule_violations_acl_mean": (e2_stats.get("soft_rule_violations") or {}).get("acl_summary", {}).get("mean"),
                "effective_rank_baseline_mean": (e2_stats.get("effective_covariance_rank") or {}).get("baseline_summary", {}).get("mean"),
                "effective_rank_acl_mean": (e2_stats.get("effective_covariance_rank") or {}).get("acl_summary", {}).get("mean"),
                "tstr_close_rmse_baseline_mean": (e2_stats.get("tstr_close_rmse") or {}).get("baseline_summary", {}).get("mean"),
                "tstr_close_rmse_acl_mean": (e2_stats.get("tstr_close_rmse") or {}).get("acl_summary", {}).get("mean"),
                "total_pipeline_seconds_mean": (e2_eff.get("total_pipeline_seconds") or {}).get("mean"),
            },
        })

    return phases


def create_app(
    *,
    db_path: str | Path | None = None,
    upload_dir: str | Path | None = None,
    experiments_dir: str | Path | None = None,
    max_active_jobs: int = 1,
) -> FastAPI:
    """Create the FastAPI app with explicit database and storage injection for tests."""

    resolved_db = ACLTSGDatabase(db_path if db_path is not None else DEFAULT_DB_PATH)
    resolved_uploads = Path(upload_dir) if upload_dir is not None else DEFAULT_UPLOAD_DIR
    if experiments_dir is not None:
        resolved_experiments = Path(experiments_dir)
    elif upload_dir is not None:
        resolved_experiments = resolved_uploads.parent / "experiments"
    else:
        resolved_experiments = DEFAULT_EXPERIMENTS_DIR
    job_manager = JobExecutionManager(
        resolved_db,
        resolved_experiments,
        max_active_jobs=max_active_jobs,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        resolved_uploads.mkdir(parents=True, exist_ok=True)
        resolved_experiments.mkdir(parents=True, exist_ok=True)
        resolved_db.init_db()
        resolved_db.mark_stale_active_jobs_failed()
        try:
            yield
        finally:
            job_manager.shutdown(wait=True)

    application = FastAPI(
        title="ACL-TSG API",
        description="Adaptive Conflict-Aware Logic-Guided Time-Series Generator",
        version="3.0.0",
        lifespan=lifespan,
    )
    application.state.db = resolved_db
    application.state.upload_dir = resolved_uploads
    application.state.experiments_dir = resolved_experiments
    application.state.job_manager = job_manager

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5500",
            "http://localhost:5500",
            "http://127.0.0.1:8000",
            "http://localhost:8000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(DatabaseNotFoundError)
    async def handle_not_found(_request: Request, exc: DatabaseNotFoundError):
        return JSONResponse(status_code=404, content={"detail": _sanitize_client_message(str(exc))})

    @application.exception_handler(DatabaseArtifactMissingError)
    async def handle_artifact_missing(_request: Request, exc: DatabaseArtifactMissingError):
        logger.warning("Requested artifact missing: %s", exc)
        return JSONResponse(status_code=404, content={"detail": _sanitize_client_message(str(exc))})

    @application.exception_handler(DatabaseConflictError)
    async def handle_conflict(_request: Request, exc: DatabaseConflictError):
        return JSONResponse(status_code=409, content={"detail": _sanitize_client_message(str(exc))})

    @application.exception_handler(DatabaseError)
    async def handle_db_error(_request: Request, exc: DatabaseError):
        logger.exception("Database operation failed: %s", exc)
        return JSONResponse(status_code=500, content={"detail": "Database operation failed."})

    @application.exception_handler(ValueError)
    async def handle_value_error(_request: Request, exc: ValueError):
        logger.warning("Request validation error: %s", exc)
        return JSONResponse(status_code=400, content={"detail": _sanitize_client_message(str(exc))})

    @application.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception):
        logger.exception("Unhandled application error: %s", exc)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    def get_db(request: Request) -> ACLTSGDatabase:
        return request.app.state.db

    def get_job_manager(request: Request) -> JobExecutionManager:
        return request.app.state.job_manager

    def get_upload_dir(request: Request) -> Path:
        path: Path = request.app.state.upload_dir
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ------------------------------------------------------------------
    # Frontend Static Delivery
    # ------------------------------------------------------------------

    vendor_dir = FRONTEND_DIR / "vendor"
    if vendor_dir.is_dir():
        application.mount("/vendor", StaticFiles(directory=str(vendor_dir)), name="vendor")

    @application.get("/", include_in_schema=False)
    def serve_frontend_index():
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_path)

    @application.get("/style.css", include_in_schema=False)
    def serve_frontend_css():
        css_path = FRONTEND_DIR / "style.css"
        if not css_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend style.css not found.")
        return FileResponse(css_path, media_type="text/css")

    @application.get("/script.js", include_in_schema=False)
    def serve_frontend_js():
        js_path = FRONTEND_DIR / "script.js"
        if not js_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend script.js not found.")
        return FileResponse(js_path, media_type="application/javascript")

    # ------------------------------------------------------------------
    # Health & Status
    # ------------------------------------------------------------------

    @application.get("/api/status", response_model=ServiceStatusResponse)
    def service_status() -> ServiceStatusResponse:
        return ServiceStatusResponse(
            application="ACL-TSG",
            status="running",
            message="Backend API operational (Priority 3: Live ACL-TSG generation & CSV preprocessing)",
            generation_implemented=True,
        )

    @application.get("/api/health", response_model=HealthResponse)
    def health_check(request: Request) -> HealthResponse:
        db = get_db(request)
        version = db.get_schema_version()
        counts = HealthCounts(**db.get_table_counts())
        return HealthResponse(
            status="healthy",
            service="ACL-TSG Backend",
            database="connected",
            schema_version=version,
            counts=counts,
        )

    # ------------------------------------------------------------------
    # Datasets
    # ------------------------------------------------------------------

    @application.post("/api/datasets/upload", response_model=DatasetUploadResponse)
    async def upload_dataset(request: Request, file: UploadFile = File(...)):
        db = get_db(request)
        target_dir = get_upload_dir(request)
        filename = file.filename or ""

        if Path(filename).suffix.lower() not in {".csv", ".tsv"}:
            raise HTTPException(
                status_code=400,
                detail="Only CSV and TSV files are supported.",
            )

        safe_name = Path(filename).name
        saved_path = target_dir / f"{uuid4().hex}_{safe_name}"
        total_size = 0

        try:
            with saved_path.open("wb") as output:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    total_size += len(chunk)
                    if total_size > MAX_FILE_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail="File exceeds the 500 MB limit.",
                        )
                    await run_in_threadpool(output.write, chunk)

            if total_size == 0:
                raise HTTPException(status_code=400, detail="The uploaded file is empty.")

            record = await run_in_threadpool(
                _process_uploaded_dataset_sync,
                db=db,
                saved_path=saved_path,
                safe_name=safe_name,
                total_size=total_size,
            )
            return DatasetUploadResponse(
                **record,
                status="success",
                rows=record["row_count"],
                columns_count=record["column_count"],
                stored_file=saved_path.name,
            )
        except HTTPException:
            saved_path.unlink(missing_ok=True)
            raise
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as error:
            saved_path.unlink(missing_ok=True)
            logger.warning("Dataset upload validation failed for %s: %s", safe_name, error)
            raise HTTPException(
                status_code=400,
                detail=_sanitize_client_message(f"Could not process dataset: {error}"),
            )
        except DatabaseError as error:
            saved_path.unlink(missing_ok=True)
            logger.exception("Database failure while saving uploaded dataset %s: %s", safe_name, error)
            raise HTTPException(
                status_code=500,
                detail="Database operation failed while saving dataset.",
            )
        except Exception as error:
            saved_path.unlink(missing_ok=True)
            logger.exception("Unexpected error processing dataset upload %s: %s", safe_name, error)
            raise HTTPException(
                status_code=500,
                detail="Dataset upload failed due to an internal server error.",
            )
        finally:
            await file.close()

    @application.post("/api/datasets/load-sample", response_model=DatasetRecord)
    def load_sample_dataset(request: Request) -> DatasetRecord:
        db = get_db(request)
        if not SAMPLE_STOCK_CSV.is_file():
            raise HTTPException(status_code=404, detail="Sample stock_data.csv was not found.")
        existing = db.get_dataset_by_path(SAMPLE_STOCK_CSV)
        if existing is not None:
            return DatasetRecord(**existing)

        frame = pd.read_csv(SAMPLE_STOCK_CSV)
        analysis = analyze_ohlcv_dataframe(frame, is_sample_stock=True)
        record = db.create_dataset(
            filename="stock_data.csv",
            stored_path=SAMPLE_STOCK_CSV,
            source_type="sample",
            file_size_bytes=SAMPLE_STOCK_CSV.stat().st_size,
            sha256=_sha256_file(SAMPLE_STOCK_CSV),
            row_count=analysis["row_count"],
            column_count=analysis["column_count"],
            ohlcv_compatible=analysis["ohlcv_compatible"],
            missing_values=analysis["missing_values"],
            missing_percentage=analysis["missing_percentage"],
            has_timestamp=analysis["has_timestamp"],
            timestamp_column=analysis["timestamp_column"],
            columns=analysis["columns"],
            column_stats=analysis["column_stats"],
            preview=analysis["preview"],
            quality=analysis["quality"],
            ohlcv_mapping=analysis["ohlcv_mapping"],
            validation=analysis["validation"],
        )
        return DatasetRecord(**record)

    @application.get("/api/datasets", response_model=DatasetListResponse)
    def list_datasets(request: Request) -> DatasetListResponse:
        rows = get_db(request).list_datasets()
        return DatasetListResponse(
            datasets=[DatasetRecord(**row) for row in rows],
            total=len(rows),
        )

    @application.get("/api/datasets/{dataset_id}", response_model=DatasetRecord)
    def get_dataset(request: Request, dataset_id: str) -> DatasetRecord:
        row = get_db(request).get_dataset(dataset_id)
        return DatasetRecord(**row)

    @application.get("/api/datasets/{dataset_id}/dependencies", response_model=DatasetDependenciesResponse)
    def get_dataset_dependencies(request: Request, dataset_id: str) -> DatasetDependenciesResponse:
        deps = get_db(request).get_dataset_dependencies(dataset_id)
        return DatasetDependenciesResponse(**deps)

    @application.delete("/api/datasets/{dataset_id}", response_model=DatasetDeleteResponse)
    def delete_dataset(request: Request, dataset_id: str) -> DatasetDeleteResponse:
        deleted = get_db(request).delete_dataset(
            dataset_id,
            allowed_upload_dir=request.app.state.upload_dir,
        )
        return DatasetDeleteResponse(**deleted)

    # ------------------------------------------------------------------
    # Rules & Conflict Scans
    # ------------------------------------------------------------------

    @application.get("/api/rules", response_model=RuleListResponse)
    def list_rules(request: Request, enabled_only: bool = False) -> RuleListResponse:
        rows = get_db(request).list_rules(enabled_only=enabled_only)
        return RuleListResponse(
            rules=[RuleRecord(**row) for row in rows],
            total=len(rows),
        )

    @application.post("/api/rules", response_model=RuleRecord)
    def upsert_rule(request: Request, payload: RuleInput) -> RuleRecord:
        threshold_val: float | tuple[float, float] = (
            (float(payload.threshold[0]), float(payload.threshold[1]))
            if isinstance(payload.threshold, (list, tuple))
            else float(payload.threshold)
        )
        validated = Rule(
            id=payload.id.strip(),
            name=payload.name.strip(),
            feature=payload.feature.strip().casefold(),
            operator=payload.operator.strip().casefold(),
            threshold=threshold_val,
            kind=RuleKind(payload.kind),
            priority=payload.priority,
            weight=payload.weight,
            tolerance=payload.tolerance,
            enabled=payload.enabled,
        )
        saved = get_db(request).upsert_rule(
            rule_id=validated.id,
            name=validated.name,
            feature=validated.feature,
            operator=validated.operator,
            threshold=validated.threshold,
            kind=validated.kind.value,
            priority=validated.priority,
            weight=validated.weight,
            tolerance=validated.tolerance,
            enabled=validated.enabled,
            description=payload.description.strip(),
        )
        return RuleRecord(**saved)

    @application.delete("/api/rules/{rule_id}", response_model=RuleDeleteResponse)
    def delete_rule(request: Request, rule_id: str) -> RuleDeleteResponse:
        deleted = get_db(request).delete_rule(rule_id)
        if not deleted:
            raise DatabaseNotFoundError(f"Rule not found: {rule_id}")
        return RuleDeleteResponse(deleted=True, rule_id=rule_id)

    @application.post("/api/conflicts/scan", response_model=ConflictScanRecord)
    def scan_conflicts(request: Request, payload: ConflictScanRequest | None = None) -> ConflictScanRecord:
        db = get_db(request)
        price_floor = payload.price_floor if payload is not None else 1e-12
        stored_rows = db.list_rules()
        acl_rules = [to_acl_rule(row) for row in stored_rows]
        report = detect_conflicts(acl_rules, price_floor=price_floor)
        recommendations = recommend_resolutions(acl_rules, report, price_floor=price_floor)
        saved = db.record_conflict_scan(
            status=report.status.value,
            can_train=report.can_train,
            hard_conflicts=[asdict(item) for item in report.hard_conflicts],
            soft_tradeoffs=[asdict(item) for item in report.soft_tradeoffs],
            unknown_rule_ids=list(report.unknown_rule_ids),
            recommendations=[asdict(item) for item in recommendations],
            rules_snapshot=[serialize_rule(rule) for rule in acl_rules],
            price_floor=price_floor,
        )
        return ConflictScanRecord(**saved)

    @application.get("/api/conflicts/scans", response_model=ConflictScanListResponse)
    def list_conflict_scans(request: Request, limit: int = 50) -> ConflictScanListResponse:
        rows = get_db(request).list_conflict_scans(limit=limit)
        return ConflictScanListResponse(
            scans=[ConflictScanRecord(**row) for row in rows],
            total=len(rows),
        )

    @application.get("/api/conflicts/scans/{scan_id}", response_model=ConflictScanRecord)
    def get_conflict_scan(request: Request, scan_id: str) -> ConflictScanRecord:
        row = get_db(request).get_conflict_scan(scan_id)
        return ConflictScanRecord(**row)

    @application.post("/api/conflicts/verify", response_model=VerifyRuleChangeResponse)
    def verify_rule_edit(request: Request, payload: VerifyRuleChangeRequest) -> VerifyRuleChangeResponse:
        db = get_db(request)
        existing_rows = db.list_rules()
        acl_rules = [to_acl_rule(row) for row in existing_rows]
        changed_threshold: float | tuple[float, float] = (
            (float(payload.changed_rule.threshold[0]), float(payload.changed_rule.threshold[1]))
            if isinstance(payload.changed_rule.threshold, (list, tuple))
            else float(payload.changed_rule.threshold)
        )
        candidate = Rule(
            id=payload.changed_rule.id.strip(),
            name=payload.changed_rule.name.strip(),
            feature=payload.changed_rule.feature.strip().casefold(),
            operator=payload.changed_rule.operator.strip().casefold(),
            threshold=changed_threshold,
            kind=RuleKind(payload.changed_rule.kind),
            priority=payload.changed_rule.priority,
            weight=payload.changed_rule.weight,
            tolerance=payload.changed_rule.tolerance,
            enabled=payload.changed_rule.enabled,
        )
        updated_rules, report = verify_rule_change(
            acl_rules,
            candidate,
            price_floor=payload.price_floor,
        )
        recommendations = recommend_resolutions(
            updated_rules,
            report,
            price_floor=payload.price_floor,
        )
        applied = False
        if payload.apply:
            db.upsert_rule(
                rule_id=candidate.id,
                name=candidate.name,
                feature=candidate.feature,
                operator=candidate.operator,
                threshold=candidate.threshold,
                kind=candidate.kind.value,
                priority=candidate.priority,
                weight=candidate.weight,
                tolerance=candidate.tolerance,
                enabled=candidate.enabled,
                description=payload.changed_rule.description.strip(),
            )
            db.record_conflict_scan(
                status=report.status.value,
                can_train=report.can_train,
                hard_conflicts=[asdict(item) for item in report.hard_conflicts],
                soft_tradeoffs=[asdict(item) for item in report.soft_tradeoffs],
                unknown_rule_ids=list(report.unknown_rule_ids),
                recommendations=[asdict(item) for item in recommendations],
                rules_snapshot=[serialize_rule(rule) for rule in updated_rules],
                price_floor=payload.price_floor,
            )
            applied = True
        return VerifyRuleChangeResponse(
            verified=True,
            applied=applied,
            status=report.status.value,
            can_train=report.can_train,
            hard_conflicts=[asdict(item) for item in report.hard_conflicts],
            soft_tradeoffs=[asdict(item) for item in report.soft_tradeoffs],
            unknown_rule_ids=list(report.unknown_rule_ids),
            recommendations=[asdict(item) for item in recommendations],
            rules=[serialize_rule(rule) for rule in updated_rules],
        )

    # ------------------------------------------------------------------
    # Live Generation Jobs & Artifacts (Priority 3)
    # ------------------------------------------------------------------

    @application.post("/api/jobs", response_model=GenerationJobRecord, status_code=202)
    def submit_generation_job(
        request: Request,
        payload: GenerationJobRequest,
    ) -> GenerationJobRecord:
        job = get_job_manager(request).submit_job(payload)
        return GenerationJobRecord(**job)

    @application.get("/api/jobs", response_model=GenerationJobListResponse)
    def list_generation_jobs(request: Request, limit: int = 50) -> GenerationJobListResponse:
        rows = get_db(request).list_generation_jobs(limit=limit)
        manager = get_job_manager(request)
        return GenerationJobListResponse(
            jobs=[
                GenerationJobDetailResponse(
                    **row,
                    cancellation_requested=manager.is_cancellation_requested(row["id"]),
                )
                for row in rows
            ],
            total=len(rows),
        )

    @application.get("/api/jobs/{job_id}", response_model=GenerationJobDetailResponse)
    def get_generation_job(request: Request, job_id: str) -> GenerationJobDetailResponse:
        db = get_db(request)
        manager = get_job_manager(request)
        job = db.get_generation_job(job_id)
        available_artifacts: list[str] = []
        report_payload: dict[str, Any] | None = None
        try:
            result = db.get_generation_result_by_job(job_id)
            available_artifacts = db.available_result_artifacts(job_id)
            if "report" in available_artifacts:
                report_payload = db.read_result_report(job_id)
        except DatabaseNotFoundError:
            result = None
        return GenerationJobDetailResponse(
            **job,
            cancellation_requested=manager.is_cancellation_requested(job_id),
            result=result,
            report=report_payload,
            available_artifacts=available_artifacts,
        )

    @application.post("/api/jobs/{job_id}/cancel", response_model=JobCancelResponse)
    def cancel_generation_job(request: Request, job_id: str) -> JobCancelResponse:
        cancelled = get_job_manager(request).cancel_job(job_id)
        return JobCancelResponse(**cancelled)

    @application.get("/api/jobs/{job_id}/preview", response_model=GeneratedPreviewResponse)
    async def preview_generation_artifact(
        request: Request,
        job_id: str,
        artifact: str = Query("repaired"),
        offset: int = Query(0, ge=0),
        limit: int = Query(25, ge=1, le=100),
        sequence_id: int | None = Query(None, ge=0),
    ) -> GeneratedPreviewResponse:
        preview_keys = ("baseline", "repaired", "acl", "acl_repaired")
        if artifact not in preview_keys:
            raise HTTPException(
                status_code=400,
                detail=f"Preview artifact must be one of {list(preview_keys)}.",
            )
        db = get_db(request)
        all_avail = db.available_result_artifacts(job_id)
        available_preview = [key for key in preview_keys if key in all_avail]
        csv_path = db.resolve_result_artifact(job_id, artifact)
        payload = await run_in_threadpool(
            _read_bounded_generated_preview_sync,
            csv_path=csv_path,
            job_id=job_id,
            artifact=artifact,
            available_preview_artifacts=available_preview,
            offset=offset,
            limit=limit,
            sequence_id=sequence_id,
        )
        return GeneratedPreviewResponse(**payload)

    @application.get("/api/jobs/{job_id}/artifacts/{artifact_key}", include_in_schema=True)
    def download_job_artifact(request: Request, job_id: str, artifact_key: str):
        path = get_db(request).resolve_result_artifact(job_id, artifact_key)
        media_type = "text/csv" if path.suffix.lower() == ".csv" else "application/json"
        return FileResponse(
            path=path,
            media_type=media_type,
            filename=f"{job_id}_{path.name}",
        )

    def _load_or_compute_evaluation_sync(db: ACLTSGDatabase, job_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        job = db.get_generation_job(job_id)
        if job["status"] != "completed":
            raise HTTPException(
                status_code=409,
                detail=f"Job '{job_id}' is in status '{job['status']}'; evaluation requires a completed job.",
            )
        available = db.available_result_artifacts(job_id)
        if "evaluation" in available:
            eval_path = db.resolve_result_artifact(job_id, "evaluation")
            return job, json.loads(eval_path.read_text(encoding="utf-8"))

        # Compute read-only on-demand for earlier jobs created prior to Stage C.
        report_path = db.resolve_result_artifact(job_id, "report")
        output_dir = report_path.parent
        prepared_csv = output_dir.parent / "input" / "prepared_ohlcv.csv"
        dataset = db.get_dataset(job["dataset_id"])
        dataset_csv = prepared_csv if prepared_csv.is_file() else db.verify_dataset_file(job["dataset_id"])

        cfg_raw = dict(job.get("config") or {})
        cfg_file = output_dir / "configuration.json"
        if cfg_file.is_file():
            file_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            for key in ("sequence_length", "train_ratio", "validation_ratio", "epochs", "hidden_dim", "num_layers", "batch_size", "seed", "selected_logical_loss_weight", "logical_loss_candidates"):
                if key in file_cfg and key not in cfg_raw:
                    cfg_raw[key] = file_cfg[key]

        current_rules = [to_acl_rule(row) for row in db.list_rules() if row["enabled"]]
        cfg_snapshot = {
            "sequence_length": int(cfg_raw.get("sequence_length", 8)),
            "train_ratio": float(cfg_raw.get("train_ratio", 0.70)),
            "validation_ratio": float(cfg_raw.get("validation_ratio", 0.15)),
            "epochs": int(cfg_raw.get("epochs", 1)),
            "hidden_dim": int(cfg_raw.get("hidden_dim", 4)),
            "num_layers": int(cfg_raw.get("num_layers", 2)),
            "batch_size": int(cfg_raw.get("batch_size", 128)),
            "seed": int(cfg_raw.get("seed", 42)),
            "price_floor": float(cfg_raw.get("price_floor", 1e-12)),
            "recovery_input_skip": False,
            "logical_loss_weights": list(cfg_raw.get("logical_loss_weights") or cfg_raw.get("logical_loss_candidates") or []),
            "selected_logical_loss_weight": cfg_raw.get("selected_logical_loss_weight", 0.0),
            "rules_signature": _rules_signature(current_rules),
        }
        eval_cfg = EvaluationConfig(
            sequence_length=cfg_snapshot["sequence_length"],
            train_ratio=cfg_snapshot["train_ratio"],
            validation_ratio=cfg_snapshot["validation_ratio"],
            seed=cfg_snapshot["seed"],
            price_floor=cfg_snapshot["price_floor"],
        )
        evaluation = evaluate_generation_outputs(
            dataset_csv=dataset_csv,
            output_dir=output_dir,
            dataset_id=str(dataset["id"]),
            dataset_filename=str(dataset["filename"]),
            dataset_sha256=str(dataset.get("sha256") or ""),
            generation_config=cfg_snapshot,
            rules=current_rules,
            eval_config=eval_cfg,
        )
        eval_out = output_dir / "evaluation_report.json"
        eval_out.write_text(
            json.dumps(sanitize_json(evaluation), indent=2, sort_keys=False, allow_nan=False),
            encoding="utf-8",
        )
        return job, evaluation

    @application.get("/api/jobs/{job_id}/evaluation")
    async def get_job_evaluation(request: Request, job_id: str) -> JSONResponse:
        db = get_db(request)
        _, payload = await run_in_threadpool(_load_or_compute_evaluation_sync, db, job_id)
        return JSONResponse(content=sanitize_json(payload))

    @application.get("/api/compare")
    async def compare_jobs(
        request: Request,
        baseline_job_id: str = Query(..., min_length=1),
        candidate_job_id: str = Query(..., min_length=1),
        baseline_candidate: str | None = Query(None),
        candidate_candidate: str | None = Query(None),
    ) -> JSONResponse:
        db = get_db(request)

        def _compute_compare() -> dict[str, Any]:
            base_job, base_eval = _load_or_compute_evaluation_sync(db, baseline_job_id)
            cand_job, cand_eval = _load_or_compute_evaluation_sync(db, candidate_job_id)
            return compare_generation_runs(
                base_eval,
                cand_eval,
                baseline_job_meta={
                    "id": base_job["id"],
                    "job_type": "acl_tsg" if base_job["config"].get("logical_loss_weights") else "baseline",
                },
                candidate_job_meta={
                    "id": cand_job["id"],
                    "job_type": "acl_tsg" if cand_job["config"].get("logical_loss_weights") else "baseline",
                },
                baseline_candidate_key=baseline_candidate,
                candidate_candidate_key=candidate_candidate,
            )

        try:
            comparison = await run_in_threadpool(_compute_compare)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_sanitize_client_message(str(exc))) from exc
        return JSONResponse(content=comparison)

    @application.get("/api/compare/export")
    async def export_compare_jobs(
        request: Request,
        baseline_job_id: str = Query(..., min_length=1),
        candidate_job_id: str = Query(..., min_length=1),
        baseline_candidate: str | None = Query(None),
        candidate_candidate: str | None = Query(None),
    ) -> JSONResponse:
        db = get_db(request)

        def _compute_export() -> dict[str, Any]:
            base_job, base_eval = _load_or_compute_evaluation_sync(db, baseline_job_id)
            cand_job, cand_eval = _load_or_compute_evaluation_sync(db, candidate_job_id)
            return compare_generation_runs(
                base_eval,
                cand_eval,
                baseline_job_meta={
                    "id": base_job["id"],
                    "job_type": "acl_tsg" if base_job["config"].get("logical_loss_weights") else "baseline",
                },
                candidate_job_meta={
                    "id": cand_job["id"],
                    "job_type": "acl_tsg" if cand_job["config"].get("logical_loss_weights") else "baseline",
                },
                baseline_candidate_key=baseline_candidate,
                candidate_candidate_key=candidate_candidate,
            )

        try:
            comparison = await run_in_threadpool(_compute_export)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_sanitize_client_message(str(exc))) from exc
        safe_b = re.sub(r"[^A-Za-z0-9_-]", "_", baseline_job_id)
        safe_c = re.sub(r"[^A-Za-z0-9_-]", "_", candidate_job_id)
        return JSONResponse(
            content=comparison,
            headers={
                "Content-Disposition": f'attachment; filename="acl_tsg_compare_{safe_b}_vs_{safe_c}.json"'
            },
        )

    # ------------------------------------------------------------------
    # Experiment History & Read-Only Historical Research Reports
    # ------------------------------------------------------------------

    @application.get("/api/experiments", response_model=ExperimentHistoryListResponse)
    def list_experiments(
        request: Request,
        category: str | None = None,
        limit: int = 100,
    ) -> ExperimentHistoryListResponse:
        rows = get_db(request).list_experiment_history(category=category, limit=limit)
        return ExperimentHistoryListResponse(
            experiments=[ExperimentHistoryRecord(**row) for row in rows],
            total=len(rows),
        )

    @application.get("/api/experiments/{experiment_id}", response_model=ExperimentHistoryRecord)
    def get_experiment(request: Request, experiment_id: str) -> ExperimentHistoryRecord:
        row = get_db(request).get_experiment_history(experiment_id)
        return ExperimentHistoryRecord(**row)

    @application.get("/api/research/phases", response_model=HistoricalResearchResponse)
    def list_historical_research_phases() -> HistoricalResearchResponse:
        phases = _collect_historical_research_phases()
        return HistoricalResearchResponse(
            readonly=True,
            phases=[HistoricalPhaseSummary(**item) for item in phases],
            total=len(phases),
        )

    @application.get("/api/research/stage-e")
    def get_stage_e_research_summary() -> JSONResponse:
        se_path = TIMEGAN_DIR / "results" / "stage_e_validation" / "stage_e_summary.json"
        try:
            rel_path = se_path.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            rel_path = "timegan/results/stage_e_validation/stage_e_summary.json"
        se = _read_json_if_file(se_path)
        if se is None:
            return JSONResponse(
                content=sanitize_json(
                    {
                        "available": False,
                        "readonly": True,
                        "artifact_path": rel_path,
                        "summary": None,
                        "message": "Stage E summary artifact is not present on disk.",
                    }
                )
            )
        return JSONResponse(
            content=sanitize_json(
                {
                    "available": True,
                    "readonly": True,
                    "artifact_path": rel_path,
                    "summary": se,
                }
            )
        )

    return application


app = create_app()
