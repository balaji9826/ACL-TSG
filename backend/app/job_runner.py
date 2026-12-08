"""Bounded background job execution for live ACL-TSG demonstration runs."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import asdict
import io
from pathlib import Path
import sys
import threading
import time
from typing import Any
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[2]
TIMEGAN_DIR = REPO_ROOT / "timegan"
if str(TIMEGAN_DIR) not in sys.path:
    sys.path.insert(0, str(TIMEGAN_DIR))

from acl_tsg.conflicts import detect_conflicts, recommend_resolutions  # noqa: E402
from acl_tsg.pipeline import ACLTSGConfig, run_acl_tsg  # noqa: E402
from acl_tsg.rules import Rule, RuleKind  # noqa: E402
from backend.app.csv_processor import (  # noqa: E402
    inspect_csv_file,
    prepare_pipeline_input_csv,
    validate_generation_readiness,
)
from backend.app.db import ACLTSGDatabase  # noqa: E402
from backend.app.schemas import GenerationJobRequest  # noqa: E402


DEFAULT_EXPERIMENTS_DIR = REPO_ROOT / "storage" / "experiments"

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


class _StageCaptureStream(io.TextIOBase):
    """Captures stdout lines from TimeGAN/ACL-TSG without inventing progress numbers."""

    def __init__(self, db: ACLTSGDatabase, job_id: str) -> None:
        super().__init__()
        self.db = db
        self.job_id = job_id
        self._buffer = ""
        self._lines: list[str] = []

    def write(self, text: str) -> int:
        if not text:
            return 0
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
                        self.db.update_generation_job(
                            self.job_id,
                            progress_message=stage_msg,
                            log_append=f"[pipeline] {clean}",
                        )
                    except Exception:
                        pass
                    break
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

    def shutdown(self, *, wait: bool = True) -> None:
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

            soft_rules = tuple(rule for rule in acl_rules if rule.kind is RuleKind.SOFT)
            hard_custom_ids = [rule.id for rule in acl_rules if rule.kind is RuleKind.HARD]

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

            future = self._executor.submit(
                self._execute_job,
                job_id=job_id,
                dataset=dataset,
                source_path=source_path,
                staged_input_csv=staged_input_csv,
                pipeline_output_dir=pipeline_output_dir,
                base_config=preview_config,
                hard_custom_ids=hard_custom_ids,
                row_order_policy=analysis["validation"]["row_order_policy"],
            )
            self._futures[job_id] = future
            return job

    def _execute_job(
        self,
        *,
        job_id: str,
        dataset: dict[str, Any],
        source_path: Path,
        staged_input_csv: Path,
        pipeline_output_dir: Path,
        base_config: ACLTSGConfig,
        hard_custom_ids: list[str],
        row_order_policy: str,
    ) -> None:
        started = time.perf_counter()
        try:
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

            if hard_custom_ids:
                self.db.update_generation_job(
                    job_id,
                    log_append=(
                        f"[runner] Custom hard rules verified by conflict scan {hard_custom_ids}; "
                        "acl_tsg.pipeline.ACLTSGConfig applies built-in OHLCV repair plus soft rules."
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

            self.db.update_generation_job(
                job_id,
                progress_message="Running acl_tsg.pipeline.run_acl_tsg",
                log_append="[runner] Invoking acl_tsg.pipeline.run_acl_tsg...",
            )

            capture = _StageCaptureStream(self.db, job_id)
            with redirect_stdout(capture):
                report = run_acl_tsg(run_config)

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

            before_violations = int(report["rule_counts_baseline"]["total_rule_violations"])
            after_violations = int(report["rule_counts_repaired"]["total_rule_violations"])
            changed_rows = int(report["repair_impact"]["changed_rows"])
            changed_values = int(report["repair_impact"]["changed_values"])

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
                    "changed_rows": changed_rows,
                    "changed_values": changed_values,
                    "training_time_seconds": float(report["training_time_seconds"]),
                    "execution_time_seconds": float(report["execution_time_seconds"]),
                    "logical_training_enabled": bool(report.get("logical_training", {}).get("enabled")),
                    "selected_logical_weight": report.get("logical_training", {}).get("selected_weight", 0.0),
                    "epochs": base_config.epochs,
                    "hidden_dim": base_config.hidden_dim,
                    "recovery_input_skip": False,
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
                    f"violations={before_violations} -> {after_violations}"
                ),
            )
        except Exception as exc:
            self.db.update_generation_job(
                job_id,
                status="failed",
                progress_message="Failed",
                error_message=str(exc),
                completed=True,
                log_append=f"[error] {type(exc).__name__}: {exc}",
            )
        finally:
            self._futures.pop(job_id, None)
