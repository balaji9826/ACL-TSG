"""CSV upload validation and OHLCV preprocessing helpers for ACL-TSG."""

from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
TIMEGAN_DIR = REPO_ROOT / "timegan"
if str(TIMEGAN_DIR) not in sys.path:
    sys.path.insert(0, str(TIMEGAN_DIR))

from acl_tsg.rules import OHLCV_FIELDS, evaluate_ohlcv  # noqa: E402


TIMESTAMP_CANDIDATES = ("timestamp", "datetime", "date", "time")
CANONICAL_OHLCV_HEADERS = ("Open", "High", "Low", "Close", "Volume")


def json_safe_scalar(value: Any) -> Any:
    """Convert scalar values into JSON-safe Python primitives."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if pd.isna(value):
        return None
    return value if isinstance(value, str) else str(value)


def _detect_timestamp_column(columns: list[str]) -> str | None:
    by_lower = {col.strip().casefold(): col for col in columns}
    for candidate in TIMESTAMP_CANDIDATES:
        if candidate in by_lower:
            return by_lower[candidate]
    return None


def _parse_timestamps(series: pd.Series, column_name: str) -> dict[str, Any]:
    non_null_mask = series.notna() & (series.astype(str).str.strip() != "")
    if int(non_null_mask.sum()) == 0:
        raise ValueError(
            f"Timestamp/Date column '{column_name}' has no parseable values."
        )

    parsed = pd.to_datetime(series.where(non_null_mask, None), errors="coerce", format="mixed")
    invalid_mask = non_null_mask & parsed.isna()
    if bool(invalid_mask.any()):
        first_idx = int(np.flatnonzero(invalid_mask.to_numpy())[0])
        bad_val = series.iloc[first_idx]
        raise ValueError(
            f"Timestamp/Date column '{column_name}' contains an invalid value at row "
            f"{first_idx + 1}: {bad_val!r}."
        )

    missing_count = int((~non_null_mask).sum())
    valid_parsed = parsed[non_null_mask]
    dup_mask = valid_parsed.duplicated(keep=False)
    duplicate_rows = int(dup_mask.sum())
    duplicate_values = int(valid_parsed[dup_mask].nunique())

    if missing_count > 0:
        row_order_policy = "original_preserved_missing_timestamps"
        sorted_applied = False
    elif duplicate_rows > 0:
        row_order_policy = "original_preserved_duplicate_timestamps"
        sorted_applied = False
    elif bool(valid_parsed.is_monotonic_increasing):
        row_order_policy = "original_chronological"
        sorted_applied = False
    else:
        row_order_policy = "sorted_by_timestamp_ascending"
        sorted_applied = True

    return {
        "column": column_name,
        "parsed": parsed,
        "missing_timestamps": missing_count,
        "duplicate_timestamps": duplicate_rows,
        "duplicate_timestamp_keys": duplicate_values,
        "row_order_policy": row_order_policy,
        "sorted_applied": sorted_applied,
        "timestamp_min": valid_parsed.min().isoformat(),
        "timestamp_max": valid_parsed.max().isoformat(),
    }


def _evaluate_ohlcv_rows(ohlcv_df: pd.DataFrame) -> dict[str, Any]:
    """Inspect OHLCV numeric integrity and domain rules without raising on invalid rows."""
    arr = ohlcv_df.to_numpy(dtype=np.float64)
    row_count = int(len(arr))
    na_rows = int(np.isnan(arr).any(axis=1).sum())
    inf_rows = int(np.isinf(arr).any(axis=1).sum())

    finite_mask = np.isfinite(arr).all(axis=1)
    finite_arr = arr[finite_mask]

    open_v = finite_arr[:, 0]
    high_v = finite_arr[:, 1]
    low_v = finite_arr[:, 2]
    close_v = finite_arr[:, 3]
    vol_v = finite_arr[:, 4]

    non_positive_prices = int(np.any(finite_arr[:, :4] <= 0.0, axis=1).sum())
    negative_volume = int((vol_v < 0.0).sum())
    low_gt_high = int((low_v > high_v).sum())
    high_below_bounds = int((high_v < np.maximum(open_v, close_v)).sum())
    low_above_bounds = int((low_v > np.minimum(open_v, close_v)).sum())

    invalid_ohlcv_rows = int(
        np.sum(
            np.any(finite_arr[:, :4] <= 0.0, axis=1)
            | (vol_v < 0.0)
            | (low_v > high_v)
            | (high_v < np.maximum(open_v, close_v))
            | (low_v > np.minimum(open_v, close_v))
        )
    )

    builtin_report_summary = None
    if row_count > 0 and na_rows == 0 and inf_rows == 0 and non_positive_prices == 0 and negative_volume == 0:
        cols = {field: arr[:, idx] for idx, field in enumerate(OHLCV_FIELDS)}
        report = evaluate_ohlcv(cols, price_floor=1e-12, cvar_alpha=0.95)
        builtin_report_summary = {
            "status": report.status.value,
            "invalid_row_count": int(report.invalid_row_count),
            "total_rule_violations": int(sum(item.violation_count for item in report.rules.values())),
            "per_rule": {key: asdict(val) for key, val in report.rules.items()},
        }

    return {
        "row_count": row_count,
        "ohlcv_missing_rows": na_rows,
        "ohlcv_non_finite_rows": inf_rows,
        "non_positive_price_rows": non_positive_prices,
        "negative_volume_rows": negative_volume,
        "low_gt_high_rows": low_gt_high,
        "high_below_bounds_rows": high_below_bounds,
        "low_above_bounds_rows": low_above_bounds,
        "invalid_ohlcv_rows": invalid_ohlcv_rows,
        "builtin_report": builtin_report_summary,
    }


def analyze_ohlcv_dataframe(
    frame: pd.DataFrame,
    *,
    is_sample_stock: bool = False,
) -> dict[str, Any]:
    """Validate required OHLCV columns, optional timestamps, and compute dataset metadata."""
    if frame.empty or len(frame.columns) == 0:
        raise ValueError("Dataset is empty or contains no columns.")

    working = frame.copy()
    if is_sample_stock and "Adj_Close" in working.columns:
        working = working.drop(columns=["Adj_Close"])

    columns = [str(col) for col in working.columns]
    normalized_map: dict[str, str] = {}
    duplicate_cols: set[str] = set()
    for col in columns:
        key = col.strip().casefold()
        if key in normalized_map:
            duplicate_cols.add(key)
        else:
            normalized_map[key] = col

    dup_ohlcv = [field for field in OHLCV_FIELDS if field in duplicate_cols]
    if dup_ohlcv:
        raise ValueError(
            f"Duplicate OHLCV column(s) found (case-insensitive): {', '.join(dup_ohlcv)}."
        )

    missing_required = [field for field in OHLCV_FIELDS if field not in normalized_map]
    if missing_required:
        raise ValueError(
            f"Missing required OHLCV column(s): {', '.join(missing_required)}. "
            "Required columns are Open, High, Low, Close, Volume."
        )

    ohlcv_mapping = {field: normalized_map[field] for field in OHLCV_FIELDS}

    # Validate each required OHLCV column is numeric (non-empty values must parse cleanly).
    numeric_cols: dict[str, pd.Series] = {}
    for field in OHLCV_FIELDS:
        orig_col = ohlcv_mapping[field]
        series = working[orig_col]
        if pd.api.types.is_bool_dtype(series):
            raise ValueError(f"OHLCV column '{orig_col}' must be numeric, not boolean.")
        non_empty = series.notna() & (series.astype(str).str.strip() != "")
        coerced = pd.to_numeric(series.where(non_empty, np.nan), errors="coerce")
        bad_mask = non_empty & coerced.isna()
        if bool(bad_mask.any()):
            first_idx = int(np.flatnonzero(bad_mask.to_numpy())[0])
            bad_val = series.iloc[first_idx]
            raise ValueError(
                f"OHLCV column '{orig_col}' must be numeric; invalid value at row "
                f"{first_idx + 1}: {bad_val!r}."
            )
        numeric_cols[field] = coerced.astype(np.float64)

    timestamp_col = _detect_timestamp_column(columns)
    timestamp_info: dict[str, Any] | None = None
    row_order_policy = "original_preserved_no_timestamp"
    if timestamp_col is not None:
        timestamp_info = _parse_timestamps(working[timestamp_col], timestamp_col)
        row_order_policy = timestamp_info["row_order_policy"]
        if timestamp_info["sorted_applied"]:
            order_idx = timestamp_info["parsed"].argsort(kind="mergesort")
            working = working.iloc[order_idx].reset_index(drop=True)
            for field in OHLCV_FIELDS:
                numeric_cols[field] = numeric_cols[field].iloc[order_idx].reset_index(drop=True)

    ohlcv_df = pd.DataFrame({field: numeric_cols[field] for field in OHLCV_FIELDS})
    ohlcv_checks = _evaluate_ohlcv_rows(ohlcv_df)

    missing_total = int(working.isna().sum().sum())
    total_cells = max(int(working.size), 1)
    missing_pct = round(float(missing_total / total_cells * 100.0), 2)

    column_stats: list[dict[str, Any]] = []
    for col in columns:
        series = working[col]
        non_null = int(series.notna().sum())
        unique = int(series.nunique(dropna=True))
        numeric = pd.to_numeric(series, errors="coerce")
        finite_numeric = numeric[np.isfinite(numeric)]
        is_numeric_col = bool(pd.api.types.is_numeric_dtype(series)) or (
            non_null > 0 and int(numeric.notna().sum()) == non_null
        )
        col_min = float(finite_numeric.min()) if is_numeric_col and len(finite_numeric) > 0 else None
        col_max = float(finite_numeric.max()) if is_numeric_col and len(finite_numeric) > 0 else None
        col_mean = float(finite_numeric.mean()) if is_numeric_col and len(finite_numeric) > 0 else None
        status = "Valid" if non_null == len(working) else "Has Missing"
        column_stats.append({
            "name": col,
            "dtype": str(series.dtype),
            "non_null": non_null,
            "unique": unique,
            "min": col_min if col_min is not None and math.isfinite(col_min) else None,
            "max": col_max if col_max is not None and math.isfinite(col_max) else None,
            "mean": col_mean if col_mean is not None and math.isfinite(col_mean) else None,
            "status": status,
        })

    preview_rows: list[dict[str, Any]] = [
        {str(key): json_safe_scalar(val) for key, val in record.items()}
        for record in working.head(10).to_dict(orient="records")
    ]

    blockers: list[str] = []
    warnings: list[str] = []
    if ohlcv_checks["ohlcv_missing_rows"] > 0:
        blockers.append(
            f"{ohlcv_checks['ohlcv_missing_rows']} row(s) have missing values in Open/High/Low/Close/Volume."
        )
    if ohlcv_checks["ohlcv_non_finite_rows"] > 0:
        blockers.append(
            f"{ohlcv_checks['ohlcv_non_finite_rows']} row(s) contain non-finite (Inf/-Inf) OHLCV values."
        )
    if ohlcv_checks["non_positive_price_rows"] > 0:
        blockers.append(
            f"{ohlcv_checks['non_positive_price_rows']} row(s) contain non-positive (<= 0) prices; return preprocessing requires positive OHLC prices."
        )
    if ohlcv_checks["negative_volume_rows"] > 0:
        blockers.append(
            f"{ohlcv_checks['negative_volume_rows']} row(s) contain negative Volume values."
        )

    if timestamp_info is not None:
        if timestamp_info["missing_timestamps"] > 0:
            warnings.append(
                f"{timestamp_info['missing_timestamps']} row(s) have missing timestamps; original row order was preserved."
            )
        if timestamp_info["duplicate_timestamps"] > 0:
            warnings.append(
                f"{timestamp_info['duplicate_timestamps']} row(s) share duplicate timestamps "
                f"({timestamp_info['duplicate_timestamp_keys']} repeated timestamp value(s)); original row order was preserved."
            )
        if timestamp_info["sorted_applied"]:
            warnings.append(
                f"Rows were sorted chronologically ascending using '{timestamp_info['column']}'."
            )

    if ohlcv_checks["invalid_ohlcv_rows"] > 0:
        warnings.append(
            f"Detected {ohlcv_checks['invalid_ohlcv_rows']} row(s) with OHLCV domain violations "
            f"(high<bounds={ohlcv_checks['high_below_bounds_rows']}, low>bounds={ohlcv_checks['low_above_bounds_rows']}, "
            f"low>high={ohlcv_checks['low_gt_high_rows']})."
        )

    generation_ready = len(blockers) == 0
    if len(working) < 54:
        warnings.append(
            f"Dataset has {len(working)} rows; default 70/15/15 split with sequence_length=8 requires at least 54 rows."
        )

    completeness = round(max(0.0, 100.0 - missing_pct), 1)
    consistency = round(
        max(0.0, 100.0 - (ohlcv_checks["invalid_ohlcv_rows"] / max(len(working), 1) * 100.0)),
        1,
    )
    validity = round(
        sum(1 for item in column_stats if item["status"] == "Valid") / max(len(column_stats), 1) * 100.0,
        1,
    )
    row_uniqueness = round(
        len(working.drop_duplicates()) / max(len(working), 1) * 100.0,
        1,
    )
    overall = round((completeness + consistency + validity + row_uniqueness) / 4.0, 1)

    validation_payload: dict[str, Any] = {
        "ohlcv_valid_headers": True,
        "generation_ready": generation_ready,
        "blockers": blockers,
        "warnings": warnings,
        "row_order_policy": row_order_policy,
        "sorted_chronologically": bool(timestamp_info["sorted_applied"]) if timestamp_info else False,
        "duplicate_timestamps": timestamp_info["duplicate_timestamps"] if timestamp_info else 0,
        "duplicate_timestamp_keys": timestamp_info["duplicate_timestamp_keys"] if timestamp_info else 0,
        "missing_timestamps": timestamp_info["missing_timestamps"] if timestamp_info else 0,
        "timestamp_min": timestamp_info["timestamp_min"] if timestamp_info else None,
        "timestamp_max": timestamp_info["timestamp_max"] if timestamp_info else None,
        **ohlcv_checks,
    }

    return {
        "row_count": int(len(working)),
        "column_count": int(len(columns)),
        "columns": columns,
        "missing_values": missing_total,
        "missing_percentage": missing_pct,
        "ohlcv_compatible": True,
        "ohlcv_mapping": ohlcv_mapping,
        "has_timestamp": timestamp_col is not None,
        "timestamp_column": timestamp_col,
        "column_stats": column_stats,
        "preview": preview_rows,
        "quality": {
            "completeness": completeness,
            "consistency": consistency,
            "validity": validity,
            "uniqueness": row_uniqueness,
            "overall": overall,
        },
        "validation": validation_payload,
        "_canonical_ohlcv_frame": pd.DataFrame(
            {
                canon: ohlcv_df[field].to_numpy(dtype=np.float64)
                for canon, field in zip(CANONICAL_OHLCV_HEADERS, OHLCV_FIELDS)
            }
        ),
    }


def inspect_csv_file(
    path: Path,
    *,
    separator: str | None = None,
    is_sample_stock: bool = False,
) -> dict[str, Any]:
    """Read a CSV/TSV file from disk and run full OHLCV & timestamp inspection."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found on disk: {path}")
    sep = separator or ("\t" if path.suffix.lower() == ".tsv" else ",")
    frame = pd.read_csv(path, sep=sep)
    return analyze_ohlcv_dataframe(frame, is_sample_stock=is_sample_stock)


def validate_generation_readiness(
    analysis: dict[str, Any],
    *,
    sequence_length: int,
    train_ratio: float,
    validation_ratio: float,
    batch_size: int,
) -> None:
    """Validate that an inspected dataset can run through ACL-TSG split/windowing cleanly."""
    validation = analysis["validation"]
    if not validation.get("generation_ready", False):
        blockers = "; ".join(validation.get("blockers") or ["Dataset failed OHLCV validation."])
        raise ValueError(f"Dataset cannot be used for generation: {blockers}")

    n_rows = int(analysis["row_count"])
    if sequence_length < 1:
        raise ValueError("sequence_length must be at least 1.")
    if not (0.0 < train_ratio < 1.0 and 0.0 < validation_ratio < 1.0 and train_ratio + validation_ratio < 1.0):
        raise ValueError("Split ratios must be strictly positive and sum to less than 1.0.")

    train_rows = int(n_rows * train_ratio)
    val_end = int(n_rows * (train_ratio + validation_ratio))
    val_rows = val_end - train_rows
    test_rows = n_rows - val_end

    if train_rows < max(2, sequence_length) or val_rows < sequence_length or test_rows < sequence_length:
        min_test_ratio = 1.0 - train_ratio - validation_ratio
        smallest_ratio = min(train_ratio, validation_ratio, min_test_ratio)
        approx_min_rows = math.ceil(sequence_length / smallest_ratio)
        raise ValueError(
            f"Dataset has {n_rows} rows, producing splits (train={train_rows}, val={val_rows}, test={test_rows}), "
            f"which is smaller than sequence_length={sequence_length}. Need at least ~{approx_min_rows} rows "
            f"for the configured {train_ratio:.2f}/{validation_ratio:.2f}/{min_test_ratio:.2f} split."
        )

    train_windows = train_rows - sequence_length + 1
    if train_windows < 2:
        raise ValueError(
            f"Training split produces only {train_windows} window(s); at least 2 training windows are required."
        )
    if train_windows % batch_size == 1:
        raise ValueError(
            f"batch_size={batch_size} leaves a singleton final training batch for {train_windows} training windows. "
            "Adjust batch_size or sequence_length."
        )


def prepare_pipeline_input_csv(
    source_path: Path,
    staged_csv_path: Path,
    *,
    is_sample_stock: bool = False,
) -> dict[str, Any]:
    """Validate and stage canonical numeric OHLCV input when needed without touching source CSVs."""
    analysis = inspect_csv_file(source_path, is_sample_stock=is_sample_stock)
    staged_csv_path.parent.mkdir(parents=True, exist_ok=True)
    analysis["_canonical_ohlcv_frame"].to_csv(staged_csv_path, index=False, float_format="%.17g")
    return analysis
