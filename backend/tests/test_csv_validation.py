"""Unit tests for CSV upload validation and OHLCV/timestamp preprocessing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from backend.app.csv_processor import (
    analyze_ohlcv_dataframe,
    prepare_pipeline_input_csv,
    validate_generation_readiness,
)


def _sample_rows(n: int = 60) -> pd.DataFrame:
    steps = np.arange(n, dtype=np.float64)
    close = 100.0 + steps * 0.5
    return pd.DataFrame(
        {
            "Open": close - 0.5,
            "High": close + 1.5,
            "Low": close - 1.5,
            "Close": close,
            "Volume": 1000.0 + steps * 10.0,
        }
    )


class CSVValidationTests(unittest.TestCase):
    def test_valid_ohlcv_without_dates_preserves_original_order(self) -> None:
        df = _sample_rows(60)
        analysis = analyze_ohlcv_dataframe(df)
        self.assertTrue(analysis["ohlcv_compatible"])
        self.assertFalse(analysis["has_timestamp"])
        self.assertTrue(analysis["validation"]["generation_ready"])
        self.assertEqual(
            analysis["validation"]["row_order_policy"],
            "original_preserved_no_timestamp",
        )
        validate_generation_readiness(
            analysis,
            sequence_length=8,
            train_ratio=0.70,
            validation_ratio=0.15,
            batch_size=128,
        )

    def test_missing_required_ohlcv_column_raises_understandable_error(self) -> None:
        df = _sample_rows(10).drop(columns=["Volume"])
        with self.assertRaisesRegex(ValueError, "Missing required OHLCV column.*volume"):
            analyze_ohlcv_dataframe(df)

    def test_non_numeric_and_boolean_ohlcv_columns_rejected(self) -> None:
        df = _sample_rows(10)
        df["Close"] = df["Close"].astype(object)
        df.loc[2, "Close"] = "not-a-number"
        with self.assertRaisesRegex(ValueError, "must be numeric"):
            analyze_ohlcv_dataframe(df)

        bool_df = _sample_rows(5)
        bool_df["Volume"] = [True, False, True, False, True]
        with self.assertRaisesRegex(ValueError, "not boolean"):
            analyze_ohlcv_dataframe(bool_df)

    def test_date_column_preserved_and_unsorted_dates_chronologically_ordered(self) -> None:
        df = _sample_rows(60)
        dates = pd.date_range("2025-01-01", periods=60, freq="D").strftime("%Y-%m-%d").tolist()
        # Reverse row order so CSV is newest-first
        df.insert(0, "Date", list(reversed(dates)))
        df["Close"] = np.linspace(200.0, 100.0, 60)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "reversed_dates.csv"
            staged = root / "staged" / "prepared.csv"
            df.to_csv(src, index=False)

            analysis = prepare_pipeline_input_csv(src, staged)
            self.assertTrue(analysis["has_timestamp"])
            self.assertEqual(analysis["timestamp_column"], "Date")
            self.assertEqual(
                analysis["validation"]["row_order_policy"],
                "sorted_by_timestamp_ascending",
            )
            self.assertTrue(analysis["validation"]["sorted_chronologically"])
            self.assertEqual(analysis["preview"][0]["Date"], "2025-01-01")
            # Original reversed source untouched; staged file sorted chronologically
            staged_df = pd.read_csv(staged)
            self.assertEqual(list(staged_df.columns), ["Open", "High", "Low", "Close", "Volume"])
            self.assertAlmostEqual(float(staged_df.iloc[0]["Close"]), 100.0)
            self.assertAlmostEqual(float(staged_df.iloc[-1]["Close"]), 200.0)
            self.assertAlmostEqual(float(pd.read_csv(src).iloc[0]["Close"]), 200.0)

    def test_timestamp_column_already_chronological_preserves_order(self) -> None:
        df = _sample_rows(60)
        stamps = [dt.isoformat() for dt in pd.date_range("2025-02-01T09:30:00Z", periods=60, freq="h")]
        df.insert(0, "Timestamp", stamps)

        analysis = analyze_ohlcv_dataframe(df)
        self.assertTrue(analysis["has_timestamp"])
        self.assertEqual(analysis["timestamp_column"], "Timestamp")
        self.assertEqual(
            analysis["validation"]["row_order_policy"],
            "original_chronological",
        )
        self.assertFalse(analysis["validation"]["sorted_chronologically"])
        self.assertEqual(analysis["validation"]["duplicate_timestamps"], 0)

    def test_duplicate_timestamps_detected_and_original_row_order_preserved(self) -> None:
        df = _sample_rows(6)
        df.insert(
            0,
            "Timestamp",
            [
                "2025-03-01T10:00:00",
                "2025-03-01T09:00:00",
                "2025-03-01T10:00:00",
                "2025-03-01T11:00:00",
                "2025-03-01T12:00:00",
                "2025-03-01T13:00:00",
            ],
        )
        analysis = analyze_ohlcv_dataframe(df)
        val = analysis["validation"]
        self.assertGreater(val["duplicate_timestamps"], 0)
        self.assertEqual(val["duplicate_timestamps"], 2)
        self.assertEqual(
            val["row_order_policy"],
            "original_preserved_duplicate_timestamps",
        )
        self.assertFalse(val["sorted_chronologically"])
        # Because order is ambiguous, first row remains 10:00:00 rather than re-ordering
        self.assertEqual(analysis["preview"][0]["Timestamp"], "2025-03-01T10:00:00")

    def test_invalid_timestamp_missing_values_and_ohlcv_violations_detected(self) -> None:
        bad_ts = _sample_rows(5)
        bad_ts.insert(0, "Date", ["2025-01-01", "not-a-date", "2025-01-03", "2025-01-04", "2025-01-05"])
        with self.assertRaisesRegex(ValueError, "invalid value"):
            analyze_ohlcv_dataframe(bad_ts)

        # Missing value + invalid OHLCV domain rows detected as blockers/diagnostics
        broken = _sample_rows(60)
        broken.loc[0, "High"] = broken.loc[0, "Low"] - 5.0  # low > high
        broken.loc[1, "Close"] = -1.0  # non-positive price blocker
        broken.loc[2, "Open"] = np.nan  # missing OHLCV blocker
        analysis = analyze_ohlcv_dataframe(broken)
        self.assertFalse(analysis["validation"]["generation_ready"])
        self.assertEqual(analysis["validation"]["ohlcv_missing_rows"], 1)
        self.assertEqual(analysis["validation"]["non_positive_price_rows"], 1)
        self.assertEqual(analysis["validation"]["low_gt_high_rows"], 1)
        with self.assertRaisesRegex(ValueError, "Dataset cannot be used for generation"):
            validate_generation_readiness(
                analysis,
                sequence_length=8,
                train_ratio=0.70,
                validation_ratio=0.15,
                batch_size=128,
            )


if __name__ == "__main__":
    unittest.main()
