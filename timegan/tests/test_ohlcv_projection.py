import unittest

import numpy as np

from acl_tsg.projection import repair_ohlcv
from acl_tsg.rules import ConstraintStatus, OHLCV_FIELDS


class OHLCVRepairTests(unittest.TestCase):
    @staticmethod
    def _coordinate_repair_reference(rows, price_floor=1e-12):
        """Previous coordinate-wise repair, retained only as a test comparator."""
        result = np.asarray(rows, dtype=np.float64).copy()
        open_values = np.maximum(result[..., 0], price_floor)
        high_values = result[..., 1]
        low_values = np.minimum(
            np.maximum(result[..., 2], price_floor),
            np.minimum(open_values, np.maximum(result[..., 3], price_floor)),
        )
        close_values = np.maximum(result[..., 3], price_floor)
        high_values = np.maximum.reduce(
            [np.maximum(high_values, price_floor), open_values, close_values, low_values]
        )
        result[..., 0] = open_values
        result[..., 1] = high_values
        result[..., 2] = low_values
        result[..., 3] = close_values
        result[..., 4] = np.maximum(result[..., 4], 0.0)
        return result

    def test_valid_rows_are_unchanged_and_have_zero_violations(self):
        rows = np.array(
            [
                [10.0, 12.0, 8.0, 11.0, 100.0],
                [11.0, 13.0, 9.0, 12.0, 0.0],
            ]
        )

        result = repair_ohlcv(rows)

        np.testing.assert_array_equal(result.raw_data, rows)
        np.testing.assert_array_equal(result.repaired_data, rows)
        self.assertEqual(result.before.status, ConstraintStatus.PASS)
        self.assertEqual(result.after.status, ConstraintStatus.PASS)
        self.assertEqual(result.corrected_row_count, 0)
        self.assertEqual(sum(v.violation_count for v in result.before.rules.values()), 0)
        self.assertEqual(sum(v.violation_count for v in result.after.rules.values()), 0)
        self.assertFalse(np.shares_memory(result.raw_data, result.repaired_data))

    def test_joint_projection_is_noop_for_valid_rows_with_strict_low_close(self):
        rows = np.array([[10.0, 12.0, 8.0, 9.0, 100.0]])

        result = repair_ohlcv(rows)

        np.testing.assert_array_equal(result.repaired_data, rows)
        self.assertLess(result.repaired_data[0, 2], result.repaired_data[0, 3])

    def test_repairs_high_low_ordering_and_reports_each_rule_before_after(self):
        # Three rows contain nine rule violations in total; all are repaired.
        rows = np.array(
            [
                [10.0, 9.0, 8.0, 12.0, 1.0],
                [10.0, 13.0, 12.0, 11.0, 5.0],
                [10.0, 9.0, 12.0, 11.0, 10.0],
            ]
        )

        result = repair_ohlcv(rows)

        self.assertEqual(result.before.invalid_row_count, 3)
        self.assertEqual(sum(v.violation_count for v in result.before.rules.values()), 9)
        self.assertEqual(result.before.rules["ohlcv:open_le_high"].violation_count, 2)
        self.assertEqual(result.before.rules["ohlcv:close_le_high"].violation_count, 2)
        self.assertEqual(result.before.rules["ohlcv:low_le_open"].violation_count, 2)
        self.assertEqual(result.before.rules["ohlcv:low_le_close"].violation_count, 2)
        self.assertEqual(result.before.rules["ohlcv:low_le_high"].violation_count, 1)

        self.assertEqual(result.after.status, ConstraintStatus.PASS)
        self.assertEqual(result.after.invalid_row_count, 0)
        self.assertEqual(sum(v.violation_count for v in result.after.rules.values()), 0)
        self.assertEqual(result.corrected_row_count, 3)
        self.assertEqual(result.corrected_value_counts["high"], 2)
        self.assertEqual(result.corrected_value_counts["low"], 2)

        repaired = result.repaired_data
        self.assertTrue(np.all(repaired[:, 1] >= repaired[:, 0]))  # high >= open
        self.assertTrue(np.all(repaired[:, 1] >= repaired[:, 3]))  # high >= close
        self.assertTrue(np.all(repaired[:, 1] >= repaired[:, 2]))  # high >= low
        self.assertTrue(np.all(repaired[:, 2] <= repaired[:, 0]))  # low <= open
        self.assertTrue(np.all(repaired[:, 2] <= repaired[:, 3]))  # low <= close
        self.assertTrue(np.all(repaired[:, 2] <= repaired[:, 1]))  # low <= high

    def test_floors_nonpositive_prices_and_volume_without_nonfinite_values(self):
        rows = np.array([[0.0, -3.0, -2.0, 0.0, -4.0]])

        result = repair_ohlcv(rows, price_floor=1e-6)

        expected = np.array([[1e-6, 1e-6, 1e-6, 1e-6, 0.0]])
        np.testing.assert_allclose(result.repaired_data, expected)
        self.assertEqual(result.before.status, ConstraintStatus.FAIL)
        self.assertEqual(result.after.status, ConstraintStatus.PASS)
        self.assertEqual(result.corrected_row_count, 1)

    def test_equal_ohlc_values_and_zero_volume_are_valid_edge_case(self):
        rows = np.array([[5.0, 5.0, 5.0, 5.0, 0.0]])

        result = repair_ohlcv(rows)

        np.testing.assert_array_equal(result.repaired_data, rows)
        self.assertEqual(result.after.status, ConstraintStatus.PASS)

    def test_nonfinite_values_fail_closed(self):
        for bad_value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=bad_value):
                rows = np.array([[10.0, 12.0, 8.0, bad_value, 100.0]])
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    repair_ohlcv(rows)

    def test_unsupported_shapes_and_feature_schemas_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "2D rows or 3D sequences"):
            repair_ohlcv(np.zeros((5,)))
        with self.assertRaisesRegex(NotImplementedError, "OHLCV features"):
            repair_ohlcv(np.zeros((2, 4)), feature_names=("open", "high", "low", "close"))
        with self.assertRaisesRegex(ValueError, "feature_names"):
            repair_ohlcv(np.zeros((2, 5)), feature_names=("open", "high", "low", "close", "close"))

    def test_custom_feature_order_is_restored_in_returned_rows(self):
        names = ("volume", "close", "low", "high", "open")
        # In this order, the row is [volume, close, low, high, open]. The joint
        # least-squares solution pools the violated High/Close values.
        rows = np.array([[50.0, 12.0, 8.0, 9.0, 10.0]])

        result = repair_ohlcv(rows, feature_names=names)

        np.testing.assert_allclose(
            result.repaired_data,
            [[50.0, 10.5, 8.0, 10.5, 10.0]],
        )
        self.assertEqual(result.after.status, ConstraintStatus.PASS)

    def test_joint_projection_uses_no_more_squared_movement_than_coordinate_repair(self):
        rows = np.array(
            [
                [2.0, 12.0, 10.0, 8.0, 5.0],
                [10.0, 9.0, 8.0, 12.0, 5.0],
            ]
        )

        joint = repair_ohlcv(rows).repaired_data
        coordinate = self._coordinate_repair_reference(rows)
        joint_squared_movement = np.sum((joint[:, :4] - rows[:, :4]) ** 2, axis=1)
        coordinate_squared_movement = np.sum((coordinate[:, :4] - rows[:, :4]) ** 2, axis=1)

        self.assertTrue(np.all(joint_squared_movement <= coordinate_squared_movement + 1e-12))
        self.assertLess(joint_squared_movement[0], coordinate_squared_movement[0])

    def test_joint_projection_can_keep_low_strictly_below_close(self):
        # The closest feasible solution pools Open and Low at 6 while Close=8
        # and High=12 remain unchanged.
        rows = np.array([[2.0, 12.0, 10.0, 8.0, 5.0]])

        result = repair_ohlcv(rows)

        np.testing.assert_allclose(result.repaired_data, [[6.0, 12.0, 6.0, 8.0, 5.0]])
        self.assertLess(result.repaired_data[0, 2], result.repaired_data[0, 3])
        self.assertEqual(result.after.status, ConstraintStatus.PASS)

    def test_joint_projection_is_deterministic(self):
        rows = np.array(
            [
                [2.0, 12.0, 10.0, 8.0, 5.0],
                [10.0, 9.0, 8.0, 12.0, 5.0],
                [10.0, 13.0, 12.0, 11.0, 5.0],
            ]
        )

        first = repair_ohlcv(rows).repaired_data
        second = repair_ohlcv(rows).repaired_data

        np.testing.assert_array_equal(first, second)

    def test_three_dimensional_generated_sequences_keep_shape(self):
        sequences = np.array(
            [
                [[10.0, 12.0, 8.0, 11.0, 1.0], [10.0, 9.0, 8.0, 12.0, 2.0]],
                [[11.0, 13.0, 9.0, 12.0, 3.0], [12.0, 14.0, 10.0, 13.0, 4.0]],
            ]
        )

        result = repair_ohlcv(sequences)

        self.assertEqual(result.repaired_data.shape, sequences.shape)
        self.assertEqual(result.before.invalid_row_count, 1)
        self.assertEqual(result.after.invalid_row_count, 0)
        self.assertEqual(result.corrected_row_count, 1)
        self.assertEqual(result.after.status, ConstraintStatus.PASS)

    def test_repair_is_idempotent(self):
        rows = np.array([[10.0, 9.0, 12.0, 11.0, 10.0]])

        first = repair_ohlcv(rows)
        second = repair_ohlcv(first.repaired_data)

        np.testing.assert_array_equal(second.repaired_data, first.repaired_data)
        self.assertEqual(second.before.status, ConstraintStatus.PASS)
        self.assertEqual(second.after.status, ConstraintStatus.PASS)
        self.assertEqual(second.corrected_row_count, 0)

    def test_shared_canonical_schema_is_the_repair_default(self):
        self.assertEqual(OHLCV_FIELDS, ("open", "high", "low", "close", "volume"))


if __name__ == "__main__":
    unittest.main()
