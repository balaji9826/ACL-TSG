import unittest

import numpy as np

from acl_tsg.fidelity import (
    RETURN_FEATURES,
    autocorrelation_by_feature,
    compare_distributions,
    evaluate_phase2_fidelity,
    rolling_volatility_groups,
    sequence_transition_groups,
    temporal_diversity,
    transition_features,
)


def valid_ohlcv(rows=30, offset=0.0):
    time = np.arange(rows, dtype=np.float64)
    close = 100.0 + offset + 0.3 * time + np.sin(time / 3.0)
    open_price = close * (1.0 + 0.001 * np.sin(time))
    high = np.maximum(open_price, close) + 0.8
    low = np.minimum(open_price, close) - 0.8
    volume = 1000.0 + 5.0 * time + 20.0 * np.cos(time / 4.0)
    return np.column_stack((open_price, high, low, close, volume))


class TransitionFeatureTests(unittest.TestCase):
    def test_log_price_returns_and_log_volume_change(self):
        rows = np.array(
            [
                [100.0, 102.0, 98.0, 100.0, 9.0],
                [110.0, 112.0, 108.0, 110.0, 19.0],
                [100.0, 105.0, 99.0, 100.0, 39.0],
            ]
        )
        actual = transition_features(rows)
        expected_first = np.log(np.array([110.0, 112.0, 108.0, 110.0]) / 100.0)
        self.assertEqual(actual.shape, (2, 5))
        np.testing.assert_allclose(actual[0, :4], expected_first)
        self.assertAlmostEqual(actual[0, 4], np.log1p(19.0) - np.log1p(9.0))
        self.assertAlmostEqual(actual[1, 4], np.log1p(39.0) - np.log1p(19.0))

    def test_nonfinite_and_nonpositive_prices_are_rejected(self):
        rows = valid_ohlcv(4)
        rows[1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            transition_features(rows)
        rows = valid_ohlcv(4)
        rows[1, 3] = 0.0
        with self.assertRaisesRegex(ValueError, "non-positive"):
            transition_features(rows)

    def test_generated_sequences_are_transformed_independently(self):
        sequences = np.stack((valid_ohlcv(5), valid_ohlcv(5, 1000.0)))
        groups = sequence_transition_groups(sequences, "fixture")
        self.assertEqual(len(groups), 2)
        self.assertEqual([len(group) for group in groups], [4, 4])
        self.assertEqual(groups[0].shape[1], len(RETURN_FEATURES))


class StatisticalMetricTests(unittest.TestCase):
    def test_identical_distribution_has_zero_distances(self):
        values = np.array([1.0, 2.0, 4.0, 7.0])
        self.assertEqual(compare_distributions(values, values), {"wasserstein_1": 0.0, "ks_d": 0.0})

    def test_autocorrelation_does_not_create_pairs_across_group_boundaries(self):
        groups = (
            np.array([[0.0], [1.0], [2.0]]),
            np.array([[100.0], [101.0], [102.0]]),
        )
        result = autocorrelation_by_feature(groups, ("x",), max_lag=1)
        self.assertAlmostEqual(result["x"]["lag_1"], 1.0)

    def test_volatility_windows_do_not_cross_group_boundaries(self):
        groups = (
            np.array([[0.0] * 5, [1.0] * 5, [2.0] * 5]),
            np.array([[100.0] * 5, [101.0] * 5, [102.0] * 5]),
        )
        volatility = rolling_volatility_groups(groups, window=3)
        self.assertEqual(sum(len(group) for group in volatility), 2)
        self.assertEqual(volatility[0].shape, (1, 5))

    def test_temporal_diversity_returns_rank_and_transition_distance(self):
        rng = np.random.default_rng(5)
        values = rng.normal(size=(8, 4, 5))
        result = temporal_diversity(values, np.zeros(5), np.ones(5))
        self.assertEqual(result["sequence_count"], 8)
        self.assertEqual(result["embedding_dimension"], 20)
        self.assertGreater(result["effective_covariance_rank"], 0.0)
        self.assertGreater(result["mean_standardized_adjacent_transition_distance"], 0.0)

    def test_four_dataset_evaluation_reports_all_requested_metric_families(self):
        real_train = valid_ohlcv(30)
        real_test = valid_ohlcv(20, 2.0)
        baseline = np.stack([valid_ohlcv(6, float(index)) for index in range(5)])
        repaired = baseline.copy()
        repaired[:, :, 1] += 0.1
        report = evaluate_phase2_fidelity(
            real_train,
            real_test,
            baseline,
            repaired,
            max_lag=2,
            volatility_window=2,
            predictive_context=2,
        )
        self.assertEqual(
            set(report["sample_sizes"]["level_rows"]),
            {"real_training", "real_test", "synthetic_baseline", "synthetic_repaired"},
        )
        self.assertIn("return_distribution_distances", report)
        self.assertIn("rolling_volatility", report)
        self.assertIn("autocorrelation", report)
        self.assertIn("cross_feature_correlation", report)
        self.assertIn("temporal_diversity", report)
        self.assertIn("predictive_utility", report)
        self.assertEqual(report["sample_sizes"]["transition_vectors"]["synthetic_baseline"], 25)
        self.assertEqual(report["predictive_utility"]["metrics"]["tstr_synthetic_baseline"]["test_examples"], 17)


if __name__ == "__main__":
    unittest.main()
