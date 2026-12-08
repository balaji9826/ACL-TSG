import unittest

import numpy as np
import torch

from acl_tsg.sequence_acf import (
    UndefinedACFError,
    close_returns_from_ohlcv_sequences,
    sequence_lag1_acf_numpy,
    sequence_lag1_acf_torch,
)


class SequenceACFTests(unittest.TestCase):
    def test_pools_only_within_sequence_pairs(self):
        returns = np.asarray(
            [
                [0.01, 0.02, -0.01, 0.03, 0.00, 0.02, 0.01],
                [-0.02, -0.01, 0.00, -0.03, -0.01, 0.01, 0.02],
            ],
            dtype=np.float64,
        )
        result = sequence_lag1_acf_numpy(returns)
        left = returns[:, :-1].reshape(-1)
        right = returns[:, 1:].reshape(-1)
        expected = float(np.corrcoef(left, right)[0, 1])
        self.assertAlmostEqual(result.value, expected, places=14)
        self.assertEqual(result.sequence_count, 2)
        self.assertEqual(result.return_count, 14)
        self.assertEqual(result.pair_count, 12)

    def test_ohlcv_conversion_returns_t_minus_one_per_sequence(self):
        close = np.asarray([[100, 101, 99, 102], [50, 51, 52, 53]], dtype=float)
        rows = np.zeros((2, 4, 5), dtype=float)
        rows[:, :, 3] = close
        returns = close_returns_from_ohlcv_sequences(rows)
        expected = np.log(close[:, 1:] / close[:, :-1])
        np.testing.assert_allclose(returns, expected, rtol=0, atol=1e-14)
        self.assertEqual(returns.shape, (2, 3))

    def test_constant_sequences_are_counted_and_all_constant_pool_is_undefined(self):
        returns = np.asarray([[0.1] * 7, [0.1] * 7], dtype=float)
        result = sequence_lag1_acf_numpy(returns)
        self.assertIsNone(result.value)
        self.assertEqual(result.zero_variance_sequence_count, 2)
        self.assertEqual(result.pair_count, 12)
        self.assertIsNotNone(result.undefined_reason)
        with self.assertRaises(UndefinedACFError):
            sequence_lag1_acf_torch(torch.tensor(returns, dtype=torch.float64))

    def test_individually_constant_sequences_are_counted_in_pooled_pair_estimator(self):
        returns = np.asarray([[0.1] * 7, [0.2] * 7], dtype=float)
        result = sequence_lag1_acf_numpy(returns)
        self.assertEqual(result.zero_variance_sequence_count, 2)
        self.assertAlmostEqual(result.value, 1.0)

    def test_numpy_and_torch_estimators_agree(self):
        returns = np.asarray(
            [[0.03, -0.02, 0.01, 0.04, 0.02], [-0.01, 0.02, 0.05, -0.03, 0.01]],
            dtype=np.float64,
        )
        expected = sequence_lag1_acf_numpy(returns).value
        actual = sequence_lag1_acf_torch(torch.tensor(returns, dtype=torch.float64))
        self.assertAlmostEqual(float(actual), expected, places=14)

    def test_torch_estimate_retains_finite_gradients(self):
        returns = torch.tensor(
            [[0.01, 0.04, -0.02, 0.03, 0.05], [-0.03, 0.01, 0.02, -0.01, 0.04]],
            dtype=torch.float64,
            requires_grad=True,
        )
        estimate = sequence_lag1_acf_torch(returns)
        self.assertTrue(estimate.requires_grad)
        ((estimate - 0.25) ** 2).backward()
        self.assertIsNotNone(returns.grad)
        self.assertTrue(torch.isfinite(returns.grad).all())
        self.assertGreater(float(torch.linalg.vector_norm(returns.grad)), 0.0)

    def test_invalid_shapes_nonfinite_values_and_tolerances_are_rejected(self):
        with self.assertRaises(ValueError):
            sequence_lag1_acf_numpy(np.ones((7,), dtype=float))
        with self.assertRaises(ValueError):
            sequence_lag1_acf_numpy(np.asarray([[0.0, np.nan]]))
        with self.assertRaises(ValueError):
            sequence_lag1_acf_numpy(np.asarray([[0.0, 1.0]]), variance_tolerance=-1.0)
        with self.assertRaises(ValueError):
            close_returns_from_ohlcv_sequences(np.ones((1, 2, 5)))


if __name__ == "__main__":
    unittest.main()
