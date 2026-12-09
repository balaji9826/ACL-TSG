"""Bounded background job execution for live ACL-TSG demonstration runs."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import asdict
import hashlib
import io
import json
import logging
import math
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Sequence
from uuid import uuid4

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
TIMEGAN_DIR = REPO_ROOT / "timegan"
if str(TIMEGAN_DIR) not in sys.path:
    sys.path.insert(0, str(TIMEGAN_DIR))

from acl_tsg.conflicts import detect_conflicts, recommend_resolutions  # noqa: E402
from acl_tsg.pipeline import ACLTSGConfig, run_acl_tsg  # noqa: E402
from acl_tsg.rules import (  # noqa: E402
    OHLCV_FIELDS,
    Rule,
    RuleKind,
    evaluate_rule,
    violation_summary,
)
from backend.app.csv_processor import (  # noqa: E402
    inspect_csv_file,
    prepare_pipeline_input_csv,
    validate_generation_readiness,
)
from backend.app.db import ACLTSGDatabase, DatabaseConflictError  # noqa: E402
from backend.app.evaluator import (  # noqa: E402
    EvaluationConfig,
    evaluate_generation_outputs,
    sanitize_json,
    software_versions_snapshot,
)
from backend.app.schemas import GenerationJobRequest  # noqa: E402


def _rules_signature(rules: Sequence[Rule]) -> str:
    """Stable short fingerprint for configured soft/hard rules."""
    if not rules:
        return "none"
    canonical = sorted(
        (
            {
                "id": r.id,
                "feature": r.feature,
                "operator": r.operator,
                "threshold": list(r.threshold) if isinstance(r.threshold, tuple) else r.threshold,
                "kind": r.kind.value,
                "tolerance": float(r.tolerance),
                "weight": float(r.weight),
                "enabled": bool(r.enabled),
            }
            for r in rules
        ),
        key=lambda item: str(item["id"]),
    )
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


DEFAULT_EXPERIMENTS_DIR = REPO_ROOT / "storage" / "experiments"
SUPPORTED_SCALAR_OPERATORS = frozenset({"ge", "le", "between"})
logger = logging.getLogger("acl_tsg.job_runner")

_PHASE_STAGE_MESSAGES = (
    ("Start Embedding Network Training", "Training Embedder"),
    ("Finished Embedding Network Training", "Finished Embedder"),
    ("Start Training with Supervised Loss Only", "Training Supervisor"),
    ("Finished Training with Supervised Loss Only", "Finished Supervisor"),
    ("Start Joint Training", "Joint Training"),
    ("Finished Joint Training", "Finalizing outputs and OHLCV repair"),
)


def to_acl_rule(row: dict[str, Any]) -> Rule:
    """Convert a SQLite rule row into an ``acl_tsg.rules.Rule``."""
    threshold = row["threshold"]
    threshold_val: float | tuple[float, float] = (
        (float(threshold[0]), float(threshold[1]))
        if isinstance(threshold, list)
        else float(threshold)
    )
    return Rule(
        id=str(row["id"]),
        name=str(row["name"]),
        feature=str(row["feature"]),
        operator=str(row["operator"]),
        threshold=threshold_val,
        kind=RuleKind(row["kind"]),
        priority=int(row["priority"]),
        weight=float(row["weight"]),
        tolerance=float(row["tolerance"]),
        enabled=bool(row["enabled"]),
    )


def serialize_rule(rule: Rule) -> dict[str, Any]:
    """Serialize an ``acl_tsg.rules.Rule`` to JSON-compatible metadata."""
    payload = asdict(rule)
    payload["kind"] = rule.kind.value
    if isinstance(rule.threshold, tuple):
        payload["threshold"] = list(rule.threshold)
    return payload


def _sanitize_job_error(exc: Exception) -> str:
    """Return a user-safe error summary without exposing local filesystem paths."""
    raw = f"{type(exc).__name__}: {exc}" if not isinstance(exc, ValueError) else str(exc)
    cleaned = str(raw).replace(str(REPO_ROOT), "<workspace>")
    cleaned = re.sub(r"[A-Za-z]:\\[^\s'\";]+", "<path>", cleaned)
    cleaned = re.sub(r"/(?:Users|home|tmp|var|etc|opt|srv)/[^\s'\";]+", "<path>", cleaned)
    if isinstance(exc, (ValueError, RuntimeError)):
        return cleaned[:400]
    return f"Generation job failed ({type(exc).__name__}). Inspect server logs for diagnostics."


def classify_rules_for_generation(
    rules: Sequence[Rule],
) -> tuple[tuple[Rule, ...], tuple[Rule, ...], list[dict[str, Any]], list[dict[str, Any]]]:
    """Classify enabled rules into soft, custom hard, and unsupported groups."""
    soft_rules: list[Rule] = []
    custom_hard_rules: list[Rule] = []
    custom_hard_meta: list[dict[str, Any]] = []
    unsupported_meta: list[dict[str, Any]] = []

    for rule in rules:
        feature_key = rule.feature.strip().lower()
        if feature_key not in OHLCV_FIELDS or rule.operator not in SUPPORTED_SCALAR_OPERATORS:
            reasons: list[str] = []
            if feature_key not in OHLCV_FIELDS:
                reasons.append(f"feature {rule.feature!r} is not in OHLCV_FIELDS {list(OHLCV_FIELDS)}")
            if rule.operator not in SUPPORTED_SCALAR_OPERATORS:
                reasons.append(f"operator {rule.operator!r} is not supported")
            unsupported_meta.append(
                {
                    "id": rule.id,
                    "name": rule.name,
                    "feature": rule.feature,
                    "operator": rule.operator,
                    "threshold": list(rule.threshold) if isinstance(rule.threshold, tuple) else rule.threshold,
                    "kind": rule.kind.value,
                    "reason": "; ".join(reasons),
                }
            )
            continue

        if rule.kind is RuleKind.SOFT:
            soft_rules.append(rule)
        else:
            custom_hard_rules.append(rule)
            custom_hard_meta.append(
                {
                    "id": rule.id,
                    "name": rule.name,
                    "feature": rule.feature,
                    "operator": rule.operator,
                    "threshold": list(rule.threshold) if isinstance(rule.threshold, tuple) else rule.threshold,
                    "kind": rule.kind.value,
                    "enforcement_status": "checked_post_generation_not_enforced",
                    "supported_for_training": False,
                    "supported_for_repair": False,
                    "limitation": (
                        "Verified by conflict detection and evaluated against generated samples, "
                        "but not enforced by ACL-TSG training loss or OHLCV projection repair."
                    ),
                }
            )

    return tuple(soft_rules), tuple(custom_hard_rules), custom_hard_meta, unsupported_meta


def evaluate_rules_on_csv(csv_path: Path, rules: Sequence[Rule]) -> dict[str, Any]:
    """Evaluate scalar OHLCV rules on a generated CSV file using ``acl_tsg.rules``."""
    if not rules:
        return {
            "total_violations": 0,
            "checked_rule_count": 0,
            "failing_rule_count": 0,
            "per_rule": {},
        }

    frame = pd.read_csv(csv_path)
    col_lookup = {str(col).strip().lower(): str(col) for col in frame.columns}
    per_rule: dict[str, dict[str, Any]] = {}
    total_violations = 0
    failing_rule_count = 0

    for rule in rules:
        feature_key = rule.feature.strip().lower()
        column_name = col_lookup.get(feature_key)
        if column_name is None or rule.operator not in SUPPORTED_SCALAR_OPERATORS:
            per_rule[rule.id] = {
                "id": rule.id,
                "name": rule.name,
                "feature": rule.feature,
                "operator": rule.operator,
                "kind": rule.kind.value,
                "status": "unsupported",
                "passed": False,
                "violation_count": 0,
                "invalid_count": 0,
                "violation_rate": 0.0,
            }
            failing_rule_count += 1
            continue

        values = pd.to_numeric(frame[column_name], errors="coerce").to_numpy(dtype=float)
        violations = evaluate_rule(rule, values, scale=1.0)
        summary = violation_summary(violations, tolerance=rule.tolerance)
        v_count = int(summary.violation_count)
        inv_count = int(summary.invalid_count)
        passed = v_count == 0 and inv_count == 0
        total_violations += v_count
        if not passed:
            failing_rule_count += 1
        per_rule[rule.id] = {
            "id": rule.id,
            "name": rule.name,
            "feature": rule.feature,
            "operator": rule.operator,
            "threshold": list(rule.threshold) if isinstance(rule.threshold, tuple) else rule.threshold,
            "kind": rule.kind.value,
            "status": "pass" if passed else "fail",
            "passed": passed,
            "count": int(summary.count),
            "violation_count": v_count,
            "invalid_count": inv_count,
            "violation_rate": float(summary.violation_rate),
            "maximum": float(summary.maximum) if math.isfinite(summary.maximum) else None,
        }

    return {
        "total_violations": total_violations,
        "checked_rule_count": len(rules),
        "failing_rule_count": failing_rule_count,
        "per_rule": per_rule,
    }


class _JobCancelledError(Exception):
    """Internal control-flow exception raised at cooperative cancellation checkpoints."""


class _StageCaptureStream(io.TextIOBase):
    """Captures stdout lines from TimeGAN/ACL-TSG without inventing progress numbers."""

    def __init__(
        self,
        db: ACLTSGDatabase,
        job_id: str,
        cancel_event: threading.Event | None = None,
        *,
        passthrough_stream: io.TextIOBase | None = None,
    ) -> None:
        super().__init__()
        self.db = db
        self.job_id = job_id
        self.cancel_event = cancel_event
        self._owner_thread_id = threading.get_ident()
        self._passthrough = passthrough_stream if passthrough_stream is not None else sys.__stdout__
        self._buffer = ""
        self._lines: list[str] = []

    def write(self, text: str) -> int:
        if not text:
            return 0
        if threading.get_ident() != self._owner_thread_id:
            if self._passthrough is not None:
                return int(self._passthrough.write(text))
            return len(text)
        self._buffer += text.replace("\r", "\n")
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            clean = line.strip()
            if not clean:
                continue
            self._lines.append(clean)
            for marker, stage_msg in _PHASE_STAGE_MESSAGES:
                if marker in clean:
                    try:
                        if self.cancel_event is not None and self.cancel_event.is_set():
                            self.db.update_generation_job(
                                self.job_id,
                                log_append=f"[pipeline] {clean}",
                            )
                        else:
                            self.db.update_generation_job(
                                self.job_id,
                                progress_message=stage_msg,
                                log_append=f"[pipeline] {clean}",
                            )
                    except Exception:
                        pass
                    break
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise _JobCancelledError("Cancelled at TimeGAN training checkpoint.")
        return len(text)

    def flush(self) -> None:
        if self._buffer.strip():
            self._lines.append(self._buffer.strip())
            self._buffer = ""

    def captured_lines(self) -> list[str]:
        self.flush()
        return list(self._lines)


class JobExecutionManager:
    """Manages bounded background execution of live ACL-TSG generation jobs."""

    def __init__(
        self,
        db: ACLTSGDatabase,
        experiments_dir: Path | None = None,
        *,
        max_active_jobs: int = 1,
    ) -> None:
        self.db = db
        self.experiments_dir = (
            Path(experiments_dir) if experiments_dir is not None else DEFAULT_EXPERIMENTS_DIR
        ).expanduser().resolve()
        self.max_active_jobs = max(1, int(max_active_jobs))
        self._submit_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="acl-tsg-job")
        self._futures: dict[str, Future[Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._cancel_requested: set[str] = set()

    def is_cancellation_requested(self, job_id: str) -> bool:
        return job_id in self._cancel_requested

    def shutdown(self, *, wait: bool = True) -> None:
        for ev in self._cancel_events.values():
            ev.set()
        self._executor.shutdown(wait=wait)

    def submit_job(self, payload: GenerationJobRequest) -> dict[str, Any]:
        """Validate dataset, rules, and concurrency caps, then queue background execution."""
        if payload.recovery_input_skip:
            raise ValueError(
                "Experimental recovery_input_skip must remain False to preserve the TimeGAN baseline."
            )

        with self._submit_lock:
            dataset = self.db.get_dataset(payload.dataset_id)
            source_path = self.db.verify_dataset_file(payload.dataset_id)
            is_sample_stock = dataset["source_type"] == "sample"

            analysis = inspect_csv_file(source_path, is_sample_stock=is_sample_stock)
            validate_generation_readiness(
                analysis,
                sequence_length=payload.sequence_length,
                train_ratio=payload.train_ratio,
                validation_ratio=payload.validation_ratio,
                batch_size=payload.batch_size,
            )

            all_rule_rows = self.db.list_rules(enabled_only=True)
            acl_rules = [to_acl_rule(row) for row in all_rule_rows]
            conflict = detect_conflicts(acl_rules, price_floor=payload.price_floor)
            recommendations = recommend_resolutions(
                acl_rules, conflict, price_floor=payload.price_floor
            )
            scan_record = self.db.record_conflict_scan(
                status=conflict.status.value,
                can_train=conflict.can_train,
                hard_conflicts=[asdict(item) for item in conflict.hard_conflicts],
                soft_tradeoffs=[asdict(item) for item in conflict.soft_tradeoffs],
                unknown_rule_ids=list(conflict.unknown_rule_ids),
                recommendations=[asdict(item) for item in recommendations],
                rules_snapshot=[serialize_rule(rule) for rule in acl_rules],
                price_floor=payload.price_floor,
            )
            if not conflict.can_train:
                raise ValueError(
                    f"Active rules failed conflict detection (status={conflict.status.value}, "
                    f"hard_conflicts={len(conflict.hard_conflicts)}, "
                    f"unknown_rules={list(conflict.unknown_rule_ids)})."
                )

            soft_rules, custom_hard_rules, custom_hard_meta, unsupported_meta = classify_rules_for_generation(
                acl_rules
            )
            if unsupported_meta:
                unsupported_ids = [item["id"] for item in unsupported_meta]
                raise ValueError(
                    f"Unsupported rule definition(s) cannot be executed: {unsupported_ids}. "
                    "Only OHLCV scalar rules with operators 'ge', 'le', or 'between' are supported."
                )

            hard_custom_ids = [rule.id for rule in custom_hard_rules]
            if payload.strict_rule_enforcement and custom_hard_rules:
                raise ValueError(
                    f"Strict rule enforcement blocked job: custom hard rule(s) {hard_custom_ids} "
                    "cannot be enforced during TimeGAN logical training or OHLCV projection repair. "
                    "Disable strict_rule_enforcement to evaluate them post-generation, switch them to soft rules, "
                    "or disable those rules."
                )

            job_id = f"job_{uuid4().hex[:12]}"
            job_root = self.experiments_dir / job_id
            staged_input_csv = job_root / "input" / "prepared_ohlcv.csv"
            pipeline_output_dir = job_root / "output"

            # Validate ACLTSGConfig invariants up front before queuing
            preview_config = ACLTSGConfig(
                csv_path=source_path,
                output_dir=pipeline_output_dir,
                seed=payload.seed,
                sequence_length=payload.sequence_length,
                train_ratio=payload.train_ratio,
                validation_ratio=payload.validation_ratio,
                epochs=payload.epochs,
                hidden_dim=payload.hidden_dim,
                num_layers=payload.num_layers,
                batch_size=payload.batch_size,
                torch_num_threads=1,
                price_floor=payload.price_floor,
                rules=soft_rules,
                logical_loss_weights=tuple(float(w) for w in payload.logical_loss_weights),
            )

            config_snapshot = {
                "dataset_id": dataset["id"],
                "dataset_filename": dataset["filename"],
                "source_type": dataset["source_type"],
                "epochs": preview_config.epochs,
                "sequence_length": preview_config.sequence_length,
                "hidden_dim": preview_config.hidden_dim,
                "num_layers": preview_config.num_layers,
                "batch_size": preview_config.batch_size,
                "seed": preview_config.seed,
                "train_ratio": preview_config.train_ratio,
                "validation_ratio": preview_config.validation_ratio,
                "recovery_input_skip": False,
                "device": "cpu",
                "price_floor": preview_config.price_floor,
                "logical_loss_weights": list(preview_config.logical_loss_weights),
                "soft_rule_ids": [rule.id for rule in soft_rules],
                "custom_hard_rule_ids_checked": hard_custom_ids,
                "custom_hard_rules_enforced": False,
                "strict_rule_enforcement": bool(payload.strict_rule_enforcement),
                "unsupported_rule_ids": [item["id"] for item in unsupported_meta],
                "row_order_policy": analysis["validation"]["row_order_policy"],
            }

            job = self.db.create_generation_job(
                dataset_id=dataset["id"],
                config=config_snapshot,
                conflict_scan_id=scan_record["id"],
                output_dir=pipeline_output_dir,
                job_id=job_id,
                max_active_jobs=self.max_active_jobs,
            )

            cancel_event = threading.Event()
            self._cancel_events[job_id] = cancel_event
            future = self._executor.submit(
                self._execute_job,
                job_id=job_id,
                dataset=dataset,
                source_path=source_path,
                staged_input_csv=staged_input_csv,
                pipeline_output_dir=pipeline_output_dir,
                base_config=preview_config,
                custom_hard_rules=custom_hard_rules,
                custom_hard_meta=custom_hard_meta,
                unsupported_meta=unsupported_meta,
                row_order_policy=analysis["validation"]["row_order_policy"],
                cancel_event=cancel_event,
            )
            self._futures[job_id] = future
            return job

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Request immediate cancellation for queued jobs or cooperative stop for running jobs."""
        with self._submit_lock:
            job = self.db.get_generation_job(job_id)
            if job["status"] in {"completed", "failed", "cancelled"}:
                raise DatabaseConflictError(
                    f"Job {job_id} is already in terminal state '{job['status']}' and cannot be cancelled."
                )

            self._cancel_requested.add(job_id)
            cancel_event = self._cancel_events.setdefault(job_id, threading.Event())
            cancel_event.set()

            if job["status"] == "queued":
                future = self._futures.get(job_id)
                if future is not None:
                    future.cancel()
                cancelled_job = self.db.cancel_job_if_queued(
                    job_id,
                    reason="Cancelled by user while queued.",
                )
                if cancelled_job is not None:
                    return {
                        "id": job_id,
                        "status": cancelled_job["status"],
                        "cancellation_requested": True,
                        "progress_message": cancelled_job["progress_message"],
                        "message": "Queued job cancelled before execution started.",
                    }

            updated = self.db.update_generation_job(
                job_id,
                progress_message="Cancellation requested (waiting for safe checkpoint)",
                log_append=(
                    "[runner] Cancellation requested; waiting for active training step to reach "
                    "next safe epoch/stage checkpoint."
                ),
            )
            return {
                "id": job_id,
                "status": updated["status"],
                "cancellation_requested": True,
                "progress_message": updated["progress_message"],
                "message": (
                    "Cancellation requested. Running CPU training stops cooperatively between "
                    "epoch/stage checkpoints or before result commit."
                ),
            }

    def _execute_job(
        self,
        *,
        job_id: str,
        dataset: dict[str, Any],
        source_path: Path,
        staged_input_csv: Path,
        pipeline_output_dir: Path,
        base_config: ACLTSGConfig,
        custom_hard_rules: tuple[Rule, ...],
        custom_hard_meta: list[dict[str, Any]],
        unsupported_meta: list[dict[str, Any]],
        row_order_policy: str,
        cancel_event: threading.Event | None = None,
    ) -> None:
        started = time.perf_counter()
        active_event = cancel_event or self._cancel_events.setdefault(job_id, threading.Event())

        def _check_cancelled(checkpoint: str) -> None:
            if active_event.is_set():
                raise _JobCancelledError(f"Cancelled at {checkpoint}.")

        try:
            with self._submit_lock:
                current = self.db.get_generation_job(job_id)
                if current["status"] == "cancelled" or active_event.is_set():
                    self.db.mark_job_cancelled(
                        job_id,
                        progress_message="Cancelled before execution",
                        error_message="Cancelled by user while queued.",
                        log_append="[runner] Execution skipped; job was cancelled while queued.",
                    )
                    return
                self.db.update_generation_job(
                    job_id,
                    status="running",
                    progress_pct=0.0,
                    progress_message="Preparing dataset input",
                    started=True,
                    log_append=(
                        f"[runner] Started demonstration job {job_id} "
                        f"(epochs={base_config.epochs}, seq_len={base_config.sequence_length}, "
                        f"hidden_dim={base_config.hidden_dim}, recovery_input_skip=False, device=cpu)"
                    ),
                )

            _check_cancelled("input preparation")

            is_sample_stock = dataset["source_type"] == "sample"
            if is_sample_stock:
                effective_csv_path = source_path
                self.db.update_generation_job(
                    job_id,
                    log_append=f"[runner] Reading sample stock dataset read-only: {source_path.name}",
                )
            else:
                prepared_analysis = prepare_pipeline_input_csv(
                    source_path,
                    staged_input_csv,
                    is_sample_stock=False,
                )
                effective_csv_path = staged_input_csv
                self.db.update_generation_job(
                    job_id,
                    log_append=(
                        f"[runner] Prepared canonical numeric OHLCV input "
                        f"({prepared_analysis['row_count']} rows, row_order={row_order_policy})"
                    ),
                )

            hard_custom_ids = [rule.id for rule in custom_hard_rules]
            if hard_custom_ids:
                self.db.update_generation_job(
                    job_id,
                    log_append=(
                        f"[runner] Warning: custom hard rule(s) {hard_custom_ids} are NOT enforced "
                        "by TimeGAN logical training or OHLCV projection repair; they will be checked "
                        "honestly before and after repair."
                    ),
                )

            run_config = ACLTSGConfig(
                csv_path=effective_csv_path,
                output_dir=pipeline_output_dir,
                seed=base_config.seed,
                sequence_length=base_config.sequence_length,
                train_ratio=base_config.train_ratio,
                validation_ratio=base_config.validation_ratio,
                epochs=base_config.epochs,
                hidden_dim=base_config.hidden_dim,
                num_layers=base_config.num_layers,
                batch_size=base_config.batch_size,
                torch_num_threads=base_config.torch_num_threads,
                price_floor=base_config.price_floor,
                rules=base_config.rules,
                logical_loss_weights=base_config.logical_loss_weights,
            )

            _check_cancelled("pre-training")
            self.db.update_generation_job(
                job_id,
                progress_message="Running acl_tsg.pipeline.run_acl_tsg",
                log_append="[runner] Invoking acl_tsg.pipeline.run_acl_tsg...",
            )

            capture = _StageCaptureStream(self.db, job_id, cancel_event=active_event)
            with redirect_stdout(capture):
                report = run_acl_tsg(run_config)

            _check_cancelled("post-pipeline before result commit")

            self.db.update_generation_job(
                job_id,
                progress_message="Persisting outputs in SQLite",
                log_append="[runner] Pipeline finished; recording output metadata in SQLite.",
            )

            baseline_csv = pipeline_output_dir / "baseline_generated.csv"
            repaired_csv = pipeline_output_dir / "repaired_generated.csv"
            report_json = pipeline_output_dir / "comparison_report.json"
            config_json = pipeline_output_dir / "configuration.json"
            scaler_json = pipeline_output_dir / "scaler_information.json"
            acl_csv = pipeline_output_dir / "acl_generated.csv"
            acl_repaired_csv = pipeline_output_dir / "acl_repaired.csv"

            builtin_before = int(report["rule_counts_baseline"]["total_rule_violations"])
            builtin_after = int(report["rule_counts_repaired"]["total_rule_violations"])
            changed_rows = int(report["repair_impact"]["changed_rows"])
            changed_values = int(report["repair_impact"]["changed_values"])

            user_hard_before = evaluate_rules_on_csv(baseline_csv, custom_hard_rules)
            user_hard_after = evaluate_rules_on_csv(repaired_csv, custom_hard_rules)
            user_soft_before = evaluate_rules_on_csv(baseline_csv, base_config.rules)
            user_soft_after = evaluate_rules_on_csv(repaired_csv, base_config.rules)

            acl_hard_before = (
                evaluate_rules_on_csv(acl_csv, custom_hard_rules) if acl_csv.is_file() else None
            )
            acl_hard_after = (
                evaluate_rules_on_csv(acl_repaired_csv, custom_hard_rules)
                if acl_repaired_csv.is_file()
                else None
            )

            before_violations = builtin_before + int(user_hard_before["total_violations"])
            after_violations = builtin_after + int(user_hard_after["total_violations"])

            warnings_list: list[str] = []
            if base_config.epochs < 5:
                warnings_list.append(
                    f"Low training budget (epochs={base_config.epochs} < 5): CPU runs under 5 epochs leave "
                    "TimeGAN Embedder/Recovery undertrained and commonly produce low-variance near-duplicate sequences."
                )
            if custom_hard_meta:
                failing_after_ids = [
                    rid
                    for rid, item in user_hard_after["per_rule"].items()
                    if not item["passed"]
                ]
                warnings_list.append(
                    f"Custom hard rule(s) {hard_custom_ids} are checked post-generation only "
                    "and are not enforced by TimeGAN training loss or OHLCV projection repair."
                )
                if failing_after_ids:
                    warnings_list.append(
                        f"Post-repair generated rows violated un-enforced custom hard rule(s): {failing_after_ids} "
                        f"({user_hard_after['total_violations']} violation(s))."
                    )

            constraint_breakdown = {
                "builtin_ohlcv": {
                    "enforced_by": "ohlcv_projection_repair",
                    "before_repair_violations": builtin_before,
                    "after_repair_violations": builtin_after,
                },
                "user_hard_rules": {
                    "checked_count": len(custom_hard_rules),
                    "enforced_count": 0,
                    "enforced_by": None,
                    "enforcement_status": (
                        "checked_post_generation_not_enforced"
                        if custom_hard_rules
                        else "none_configured"
                    ),
                    "before_repair_violations": int(user_hard_before["total_violations"]),
                    "after_repair_violations": int(user_hard_after["total_violations"]),
                    "failing_before_ids": [
                        rid
                        for rid, item in user_hard_before["per_rule"].items()
                        if not item["passed"]
                    ],
                    "failing_after_ids": [
                        rid
                        for rid, item in user_hard_after["per_rule"].items()
                        if not item["passed"]
                    ],
                    "rules": custom_hard_meta,
                    "per_rule_before": user_hard_before["per_rule"],
                    "per_rule_after": user_hard_after["per_rule"],
                    "acl_before_repair_violations": (
                        int(acl_hard_before["total_violations"]) if acl_hard_before is not None else None
                    ),
                    "acl_after_repair_violations": (
                        int(acl_hard_after["total_violations"]) if acl_hard_after is not None else None
                    ),
                },
                "user_soft_rules": {
                    "checked_count": len(base_config.rules),
                    "used_in_logical_training": bool(report.get("logical_training", {}).get("enabled")),
                    "before_repair_violations": int(user_soft_before["total_violations"]),
                    "after_repair_violations": int(user_soft_after["total_violations"]),
                    "per_rule_before": user_soft_before["per_rule"],
                    "per_rule_after": user_soft_after["per_rule"],
                },
                "unsupported_rules": unsupported_meta,
                "totals": {
                    "pre_repair_hard_violations": before_violations,
                    "post_repair_hard_violations": after_violations,
                    "pre_repair_soft_violations": int(user_soft_before["total_violations"]),
                    "post_repair_soft_violations": int(user_soft_after["total_violations"]),
                    "pre_repair_all_checked_violations": (
                        before_violations + int(user_soft_before["total_violations"])
                    ),
                    "post_repair_all_checked_violations": (
                        after_violations + int(user_soft_after["total_violations"])
                    ),
                },
                "warnings": warnings_list,
            }
            report["constraint_breakdown"] = constraint_breakdown
            report["warnings"] = warnings_list
            if report_json.is_file():
                report_json.write_text(
                    json.dumps(report, indent=2, sort_keys=False),
                    encoding="utf-8",
                )

            _check_cancelled("pre-evaluation")
            self.db.update_generation_job(
                job_id,
                progress_message="Running Stage C automated evaluation",
                log_append="[runner] Running Stage C statistical, temporal, diversity, utility & projection evaluation...",
            )

            all_evaluated_rules = tuple(base_config.rules) + tuple(custom_hard_rules)
            eval_seq_len = int(report.get("sequence_length") or base_config.sequence_length)
            gen_config_snapshot = {
                "sequence_length": eval_seq_len,
                "train_ratio": float(base_config.train_ratio),
                "validation_ratio": float(base_config.validation_ratio),
                "epochs": int(base_config.epochs),
                "hidden_dim": int(base_config.hidden_dim),
                "num_layers": int(base_config.num_layers),
                "batch_size": int(base_config.batch_size),
                "seed": int(base_config.seed),
                "price_floor": float(base_config.price_floor),
                "recovery_input_skip": False,
                "logical_loss_weights": [float(w) for w in base_config.logical_loss_weights],
                "selected_logical_loss_weight": report.get("logical_training", {}).get("selected_weight", 0.0),
                "rules_signature": _rules_signature(all_evaluated_rules),
                "soft_rule_count": len(base_config.rules),
                "custom_hard_rule_count": len(custom_hard_rules),
            }
            eval_config = EvaluationConfig(
                sequence_length=eval_seq_len,
                train_ratio=float(base_config.train_ratio),
                validation_ratio=float(base_config.validation_ratio),
                seed=int(base_config.seed),
                price_floor=float(base_config.price_floor),
            )
            evaluation_report = evaluate_generation_outputs(
                dataset_csv=effective_csv_path,
                output_dir=pipeline_output_dir,
                dataset_id=str(dataset["id"]),
                dataset_filename=str(dataset["filename"]),
                dataset_sha256=str(dataset.get("sha256") or ""),
                generation_config=gen_config_snapshot,
                rules=all_evaluated_rules,
                eval_config=eval_config,
            )
            eval_json_path = pipeline_output_dir / "evaluation_report.json"
            eval_json_path.write_text(
                json.dumps(sanitize_json(evaluation_report), indent=2, sort_keys=False, allow_nan=False),
                encoding="utf-8",
            )

            eval_cand_summaries = evaluation_report.get("candidate_summaries", {})
            bva_comp = evaluation_report.get("baseline_vs_acl_comparison", {}).get("repaired_comparison", {})

            with self._submit_lock:
                _check_cancelled("final result commit")
                self.db.record_generation_result(
                    job_id=job_id,
                    baseline_csv_path=baseline_csv,
                    repaired_csv_path=repaired_csv,
                    report_json_path=report_json,
                    config_json_path=config_json,
                    scaler_json_path=scaler_json,
                    acl_csv_path=acl_csv if acl_csv.is_file() else None,
                    acl_repaired_csv_path=acl_repaired_csv if acl_repaired_csv.is_file() else None,
                    generated_sequences=int(report["generated_sequences"]),
                    sequence_length=int(report["sequence_length"]),
                    generated_timepoints=int(report["generated_timepoints"]),
                    baseline_violations=before_violations,
                    repaired_violations=after_violations,
                    changed_rows=changed_rows,
                    changed_values=changed_values,
                    training_seconds=float(report["training_time_seconds"]),
                    execution_seconds=float(report["execution_time_seconds"]),
                    summary=report,
                )

                model_label = (
                    "ACL-TSG (Return-Feature TimeGAN + Repair + Soft Logic)"
                    if report.get("logical_training", {}).get("enabled")
                    else "TimeGAN Baseline + OHLCV Repair"
                )
                self.db.record_experiment_history(
                    name=f"Demo Run · {dataset['filename']} ({job_id})",
                    category="demonstration_run",
                    model_name=model_label,
                    status="completed",
                    is_demonstration=True,
                    summary_metrics={
                        "generated_sequences": int(report["generated_sequences"]),
                        "sequence_length": int(report["sequence_length"]),
                        "generated_timepoints": int(report["generated_timepoints"]),
                        "baseline_violations": before_violations,
                        "repaired_violations": after_violations,
                        "builtin_baseline_violations": builtin_before,
                        "builtin_repaired_violations": builtin_after,
                        "user_hard_baseline_violations": int(user_hard_before["total_violations"]),
                        "user_hard_repaired_violations": int(user_hard_after["total_violations"]),
                        "user_soft_baseline_violations": int(user_soft_before["total_violations"]),
                        "user_soft_repaired_violations": int(user_soft_after["total_violations"]),
                        "changed_rows": changed_rows,
                        "changed_values": changed_values,
                        "training_time_seconds": float(report["training_time_seconds"]),
                        "execution_time_seconds": float(report["execution_time_seconds"]),
                        "logical_training_enabled": bool(report.get("logical_training", {}).get("enabled")),
                        "selected_logical_weight": report.get("logical_training", {}).get("selected_weight", 0.0),
                        "epochs": base_config.epochs,
                        "hidden_dim": base_config.hidden_dim,
                        "recovery_input_skip": False,
                        "seed": int(base_config.seed),
                        "dataset_id": str(dataset["id"]),
                        "dataset_filename": str(dataset["filename"]),
                        "dataset_sha256": str(dataset.get("sha256") or ""),
                        "generation_config": gen_config_snapshot,
                        "evaluation_config": evaluation_report.get("reproducibility", {}).get("evaluation_config", {}),
                        "software_versions": software_versions_snapshot(),
                        "evaluation_summary": {
                            "baseline_repaired": eval_cand_summaries.get("baseline_repaired"),
                            "acl_repaired": eval_cand_summaries.get("acl_repaired"),
                            "baseline_vs_acl_counts": bva_comp.get("summary_counts"),
                        },
                    },
                    artifact_dir=pipeline_output_dir,
                    job_id=job_id,
                    dataset_id=dataset["id"],
                    notes=(
                        f"Live demonstration run on {dataset['filename']} "
                        f"(row_order={row_order_policy}). "
                        "Phase 2-4.7 historical reports remain separate."
                    ),
                )

                total_elapsed = time.perf_counter() - started
                self.db.update_generation_job(
                    job_id,
                    status="completed",
                    progress_pct=100.0,
                    progress_message="Completed",
                    completed=True,
                    log_append=(
                        f"[runner] Completed in {total_elapsed:.2f}s | "
                        f"sequences={report['generated_sequences']} | "
                        f"builtin={builtin_before}->{builtin_after} | "
                        f"user_hard={user_hard_before['total_violations']}->{user_hard_after['total_violations']} | "
                        f"user_soft={user_soft_before['total_violations']}->{user_soft_after['total_violations']}"
                    ),
                )
        except _JobCancelledError as exc:
            logger.info("Generation job %s cancelled: %s", job_id, exc)
            with self._submit_lock:
                self.db.mark_job_cancelled(
                    job_id,
                    progress_message="Cancelled",
                    error_message=str(exc),
                    log_append=f"[runner] {exc} Partial outputs on disk (if any) were preserved.",
                )
        except Exception as exc:
            logger.exception("Generation job %s failed", job_id)
            self.db.update_generation_job(
                job_id,
                status="failed",
                progress_message="Failed",
                error_message=_sanitize_job_error(exc),
                completed=True,
                log_append=f"[error] {type(exc).__name__}",
            )
        finally:
            self._futures.pop(job_id, None)
            self._cancel_events.pop(job_id, None)
            self._cancel_requested.discard(job_id)
