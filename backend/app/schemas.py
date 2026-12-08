"""Pydantic v2 request and response schemas for the ACL-TSG FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class HealthCounts(BaseModel):
    datasets: int
    rules: int
    conflict_scans: int
    generation_jobs: int
    experiment_history: int


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    service: str
    database: Literal["connected", "error"]
    schema_version: int
    counts: HealthCounts


class ServiceStatusResponse(BaseModel):
    application: str
    status: str
    message: str
    generation_implemented: bool = False


class ColumnStat(BaseModel):
    name: str
    dtype: str
    non_null: int
    unique: int
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    status: str


class DatasetQuality(BaseModel):
    completeness: float
    consistency: float
    validity: float
    uniqueness: float
    overall: float


class DatasetRecord(BaseModel):
    id: str
    filename: str
    stored_path: str
    file_exists: bool
    source_type: Literal["upload", "sample"]
    file_size_bytes: int
    sha256: str
    row_count: int
    column_count: int
    ohlcv_compatible: bool
    missing_values: int
    missing_percentage: float
    has_timestamp: bool
    timestamp_column: str | None = None
    created_at: str
    columns: list[str]
    column_stats: list[ColumnStat]
    preview: list[dict[str, Any]]
    quality: DatasetQuality | dict[str, Any]
    ohlcv_mapping: dict[str, str] | None = None
    validation: dict[str, Any] = Field(default_factory=dict)
    metadata_updated_at: str


class DatasetUploadResponse(DatasetRecord):
    status: str = "success"
    rows: int
    columns_count: int
    stored_file: str


class DatasetListResponse(BaseModel):
    datasets: list[DatasetRecord]
    total: int


class DatasetDependenciesResponse(BaseModel):
    dataset_id: str
    filename: str
    job_ids: list[str] = Field(default_factory=list)
    active_job_ids: list[str] = Field(default_factory=list)
    experiment_ids: list[str] = Field(default_factory=list)
    can_delete: bool = True


class DatasetDeleteResponse(BaseModel):
    deleted: bool
    dataset_id: str
    filename: str
    deleted_file: bool = False


class RuleInput(BaseModel):
    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    feature: str = Field(..., min_length=1)
    operator: str = Field(..., min_length=1)
    threshold: float | tuple[float, float] | list[float]
    kind: Literal["hard", "soft"] = "soft"
    priority: int = Field(50, ge=0, le=100)
    weight: float = Field(1.0, ge=0.0)
    tolerance: float = Field(0.0, ge=0.0)
    enabled: bool = True
    description: str = ""


class RuleRecord(BaseModel):
    id: str
    name: str
    feature: str
    operator: str
    threshold: float | list[float]
    kind: Literal["hard", "soft"]
    priority: int
    weight: float
    tolerance: float
    enabled: bool
    description: str
    created_at: str
    updated_at: str


class RuleListResponse(BaseModel):
    rules: list[RuleRecord]
    total: int


class RuleDeleteResponse(BaseModel):
    deleted: bool
    rule_id: str


class ConflictScanRequest(BaseModel):
    price_floor: float = Field(1e-12, gt=0.0)


class ConflictScanRecord(BaseModel):
    id: str
    status: Literal["sat", "unsat", "unknown"]
    can_train: bool
    hard_conflicts: list[dict[str, Any]]
    soft_tradeoffs: list[dict[str, Any]]
    unknown_rule_ids: list[str]
    recommendations: list[dict[str, Any]]
    rules_snapshot: list[dict[str, Any]]
    price_floor: float
    created_at: str


class ConflictScanListResponse(BaseModel):
    scans: list[ConflictScanRecord]
    total: int


class VerifyRuleChangeRequest(BaseModel):
    changed_rule: RuleInput
    price_floor: float = Field(1e-12, gt=0.0)
    apply: bool = False


class VerifyRuleChangeResponse(BaseModel):
    verified: bool
    applied: bool
    status: Literal["sat", "unsat", "unknown"]
    can_train: bool
    hard_conflicts: list[dict[str, Any]] = Field(default_factory=list)
    soft_tradeoffs: list[dict[str, Any]] = Field(default_factory=list)
    unknown_rule_ids: list[str] = Field(default_factory=list)
    recommendations: list[dict[str, Any]] = Field(default_factory=list)
    rules: list[dict[str, Any]]


class GenerationResultRecord(BaseModel):
    id: str
    job_id: str
    baseline_csv_path: str
    repaired_csv_path: str
    report_json_path: str
    config_json_path: str
    scaler_json_path: str
    acl_csv_path: str | None = None
    acl_repaired_csv_path: str | None = None
    generated_sequences: int
    sequence_length: int
    generated_timepoints: int
    baseline_violations: int
    repaired_violations: int
    changed_rows: int
    changed_values: int
    training_seconds: float
    execution_seconds: float
    summary: dict[str, Any]
    created_at: str


class GenerationJobRequest(BaseModel):
    dataset_id: str = Field(..., min_length=1)
    epochs: int = Field(1, ge=1, le=200)
    sequence_length: int = Field(8, ge=1, le=128)
    hidden_dim: int = Field(8, ge=1, le=128)
    num_layers: int = Field(2, ge=2, le=6)
    batch_size: int = Field(128, ge=2, le=2048)
    seed: int = 42
    train_ratio: float = Field(0.70, gt=0.0, lt=1.0)
    validation_ratio: float = Field(0.15, gt=0.0, lt=1.0)
    recovery_input_skip: bool = False
    logical_loss_weights: list[float] = Field(default_factory=list)
    price_floor: float = Field(1e-12, gt=0.0)
    strict_rule_enforcement: bool = False
    device: Literal["cpu"] = "cpu"


class GenerationJobRecord(BaseModel):
    id: str
    dataset_id: str
    conflict_scan_id: str | None = None
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    run_kind: Literal["demonstration"]
    config: dict[str, Any]
    progress_pct: float
    progress_message: str
    output_dir: str | None = None
    log_text: str
    error_message: str | None = None
    cancellation_requested: bool = False
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None


class JobCancelResponse(BaseModel):
    id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    cancellation_requested: bool
    progress_message: str
    message: str


class GeneratedPreviewResponse(BaseModel):
    job_id: str
    artifact: str
    available_preview_artifacts: list[str] = Field(default_factory=list)
    total_rows: int
    offset: int
    limit: int
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    sequence_ids: list[int] = Field(default_factory=list)
    selected_sequence_id: int | None = None
    chart_series: list[dict[str, Any]] = Field(default_factory=list)


class GenerationJobDetailResponse(GenerationJobRecord):
    result: GenerationResultRecord | None = None
    report: dict[str, Any] | None = None
    available_artifacts: list[str] = Field(default_factory=list)


class GenerationJobListResponse(BaseModel):
    jobs: list[GenerationJobRecord]
    total: int


class ExperimentHistoryRecord(BaseModel):
    id: str
    job_id: str | None = None
    dataset_id: str | None = None
    name: str
    category: Literal["demonstration_run", "historical_reference"]
    model_name: str
    status: str
    is_demonstration: bool
    summary_metrics: dict[str, Any]
    artifact_dir: str
    artifact_dir_exists: bool
    notes: str
    created_at: str


class ExperimentHistoryListResponse(BaseModel):
    experiments: list[ExperimentHistoryRecord]
    total: int


class HistoricalPhaseSummary(BaseModel):
    phase: str
    title: str
    status: str
    artifact_path: str
    available: bool
    summary: dict[str, Any]


class HistoricalResearchResponse(BaseModel):
    readonly: bool = True
    phases: list[HistoricalPhaseSummary]
    total: int
