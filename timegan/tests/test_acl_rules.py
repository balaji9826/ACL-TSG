import math
import unittest

import numpy as np

from acl_tsg.rules import (
    ConstraintStatus,
    Rule,
    RuleKind,
    cvar_upper_tail,
    evaluate_ohlcv,
    evaluate_rule,
    violation_summary,
)


class EmpiricalCvarTests(unittest.TestCase):
    def test_fractional_tail_uses_worst_samples_and_boundary_fraction(self):
        # (1 - .85) * 10 = 1.5 samples: all of 10 and half of 9.
        actual = cvar_upper_tail(np.arange(1.0, 11.0), alpha=0.85)
        self.assertAlmostEqual(actual, (10.0 + 0.5 * 9.0) / 1.5)

    def test_alpha_zero_is_mean_and_small_tail_is_max(self):
        values = np.array([1.0, 2.0, 8.0, 10.0])
        self.assertAlmostEqual(cvar_upper_tail(values, alpha=0), 5.25)
        self.assertAlmostEqual(cvar_upper_tail(values, alpha=0.95), 10.0)

    def test_invalid_alpha_and_empty_input_rejected(self):
        with self.assertRaises(ValueError):
            cvar_upper_tail([1.0], alpha=1.0)
        with self.assertRaises(ValueError):
            cvar_upper_tail([], alpha=0.9)


class RuleEvaluationTests(unittest.TestCase):
    def test_soft_bound_returns_per_sample_normalized_violations(self):
        rule = Rule(
            id="close-floor",
            name="Close floor",
            feature="close",
            operator="ge",
            threshold=10,
            kind=RuleKind.SOFT,
        )
        values = np.array([8.0, 10.0, 12.0])
        actual = evaluate_rule(rule, values, scale=2.0)
        np.testing.assert_allclose(actual, [1.0, 0.0, 0.0])

    def test_summary_includes_tail_statistics_and_violation_rate(self):
        values = np.array([0.0, 0.0, 0.0, 1.0, 4.0])
        summary = violation_summary(values, tolerance=0.5, alpha=0.8)
        self.assertEqual(summary.count, 5)
        self.assertEqual(summary.violation_count, 2)
        self.assertAlmostEqual(summary.violation_rate, 0.4)
        self.assertEqual(summary.maximum, 4.0)
        self.assertAlmostEqual(summary.p95, 3.4)
        self.assertAlmostEqual(summary.cvar, 4.0)

    def test_non_finite_violation_is_counted_and_not_hidden(self):
        summary = violation_summary([0.0, math.inf, 1.0], tolerance=0.1)
        self.assertEqual(summary.invalid_count, 1)
        self.assertTrue(math.isinf(summary.maximum))
        self.assertTrue(math.isinf(summary.mean))

    def test_valid_ohlcv_passes_and_invalid_rows_are_reported(self):
        data = {
            "open": [10.0, 10.0],
            "high": [12.0, 9.0],
            "low": [8.0, 11.0],
            "close": [11.0, 12.0],
            "volume": [0.0, -1.0],
        }
        report = evaluate_ohlcv(data)
        self.assertEqual(report.status, ConstraintStatus.FAIL)
        self.assertEqual(report.row_count, 2)
        self.assertEqual(report.invalid_row_count, 1)
        self.assertEqual(report.rules["ohlcv:open_le_high"].violation_count, 1)
        self.assertEqual(report.rules["ohlcv:low_le_open"].violation_count, 1)
        self.assertEqual(report.rules["ohlcv:volume_nonnegative"].violation_count, 1)

    def test_non_finite_ohlcv_is_invalid_not_silently_imputed(self):
        data = {
            "open": [10.0, np.nan],
            "high": [12.0, 12.0],
            "low": [8.0, 8.0],
            "close": [11.0, 11.0],
            "volume": [100.0, 100.0],
        }
        report = evaluate_ohlcv(data)
        self.assertEqual(report.invalid_row_count, 1)
        self.assertEqual(report.status, ConstraintStatus.FAIL)

    def test_column_mapping_is_explicit(self):
        data = {
            "OpenPrice": [10.0],
            "HighPrice": [12.0],
            "LowPrice": [8.0],
            "ClosePrice": [11.0],
            "TradeVolume": [100.0],
        }
        mapping = {
            "open": "OpenPrice",
            "high": "HighPrice",
            "low": "LowPrice",
            "close": "ClosePrice",
            "volume": "TradeVolume",
        }
        self.assertEqual(evaluate_ohlcv(data, mapping).status, ConstraintStatus.PASS)

    def test_missing_mapped_column_is_a_schema_error(self):
        with self.assertRaises(ValueError):
            evaluate_ohlcv({"open": [1]}, {})


if __name__ == "__main__":
    unittest.main()
