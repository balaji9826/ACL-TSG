import copy
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler

from acl_tsg.training_diagnostics import (
    StageDiversityObserver,
    _rng_equal,
    _rng_snapshot,
    cross_sequence_diversity,
    within_sequence_diversity,
)
from acl_tsg.fidelity import transition_features
from timegan import TimeGAN


def valid_sequences(count=3, *, slope=0.25):
    sequences = []
    for sequence_index in range(count):
        time = np.arange(8, dtype=np.float64)
        close = 100.0 + 0.4 * time + (slope + sequence_index * 0.05) * np.sin(time / 1.7)
        open_price = close * (1.0 + 0.001 * np.cos(time))
        high = np.maximum(open_price, close) + 0.7
        low = np.minimum(open_price, close) - 0.7
        volume = 1000.0 + sequence_index * 12.0 + 10.0 * time
        sequences.append(np.column_stack((open_price, high, low, close, volume)))
    return np.stack(sequences)


def raw_rows(count):
    time = np.arange(count, dtype=np.float64)
    close = 100.0 + 0.25 * time + 0.3 * np.sin(time / 2.0)
    open_price = close * (1.0 + 0.001 * np.cos(time))
    return np.column_stack((open_price, np.maximum(open_price, close) + 0.7,
                            np.minimum(open_price, close) - 0.7, close,
                            900.0 + 2.0 * time))


def tiny_observer(directory: Path, *, epochs=1):
    rng = np.random.default_rng(918)
    training_windows = rng.uniform(0.05, 0.95, size=(8, 8, 5)).astype(np.float32)
    scaler = MinMaxScaler().fit(rng.uniform(0.0, 1.0, size=(80, 5)))
    training_raw = raw_rows(24)
    validation_raw = raw_rows(16) + np.array([1, 1, 1, 1, 0])
    return StageDiversityObserver(
        directory,
        scaler=scaler,
        training_close=training_raw[:, 3],
        training_raw=training_raw,
        validation_raw=validation_raw,
        training_windows=training_windows,
        seed=42,
        epochs=epochs,
        sample_count=3,
        sequence_length=8,
        diagnostic_seed=1234,
    ), training_windows


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def state_equal(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(state_equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return isinstance(right, type(left)) and len(left) == len(right) and all(state_equal(a, b) for a, b in zip(left, right))
    return left == right


class DiversityMetricTests(unittest.TestCase):
    def test_cross_sequence_counts_and_identical_sequence_neighbours(self):
        sequences = valid_sequences(3)
        sequences[1] = sequences[0].copy()
        result = cross_sequence_diversity(sequences, np.zeros(5), np.ones(5))
        self.assertEqual(result["pair_count"], 3)
        self.assertEqual(result["valid_within_sequence_transitions"], 21)
        self.assertEqual(result["exact_unique_sequences"], 2)
        self.assertGreaterEqual(result["near_duplicate_thresholds"]["0.005"]["near_neighbor_sequences"], 2)
        self.assertEqual(result["pairwise_rms_distance"]["minimum"], 0.0)
        self.assertIsNotNone(result["flattened_sequence_covariance_effective_rank"]["value"])

    def test_single_sequence_and_degenerate_variance_are_explicit(self):
        constant = np.tile(np.array([100.0, 101.0, 99.0, 100.0, 1000.0]), (1, 8, 1))
        cross = cross_sequence_diversity(constant, np.zeros(5), np.ones(5))
        self.assertEqual(cross["pair_count"], 0)
        self.assertIsNone(cross["flattened_sequence_covariance_effective_rank"]["value"])
        self.assertEqual(cross["flattened_sequence_covariance_effective_rank"]["status"], "UNDEFINED")
        within = within_sequence_diversity(constant, training_close_return_std=0.1)
        self.assertEqual(within["acf"]["lag_1"]["pair_count"], 6)
        self.assertIsNone(within["acf"]["lag_1"]["value"])
        self.assertEqual(within["acf"]["lag_1"]["status"], "UNDEFINED_ZERO_VARIANCE")
        self.assertEqual(within["temporal_covariance_effective_rank"]["undefined_count"], 1)

    def test_within_sequence_pairs_never_cross_boundaries(self):
        result = within_sequence_diversity(valid_sequences(3), training_close_return_std=0.01)
        self.assertEqual(result["valid_within_sequence_close_returns"], 21)
        for lag in range(1, 6):
            self.assertEqual(result["acf"][f"lag_{lag}"]["pair_count"], 3 * (7 - lag))
            self.assertEqual(result["acf"][f"lag_{lag}"]["pairs_per_sequence"], 7 - lag)
        self.assertEqual(result["rolling_close_volatility"]["count"], 9)
        self.assertEqual(len(result["mean_temporal_covariance_matrix"]), 7)

    def test_temporal_covariance_uses_training_feature_standardization(self):
        sequence = valid_sequences(1)[0]
        mean = np.array([0.001, -0.002, 0.003, 0.004, 0.05])
        scale = np.array([0.01, 0.02, 0.03, 0.04, 0.5])
        transitions = transition_features(sequence)
        standardized = (transitions - mean) / scale
        centered = standardized - standardized.mean(axis=0, keepdims=True)
        expected = centered @ centered.T / 5.0
        result = within_sequence_diversity(
            sequence[None, ...], 0.1,
            training_feature_mean=mean,
            training_feature_scale=scale,
        )
        np.testing.assert_allclose(result["mean_temporal_covariance_matrix"], expected)


class ObserverIsolationTests(unittest.TestCase):
    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.previous_threads)

    def test_fixed_banks_are_reproducible_and_snapshot_preserves_rng_and_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            first, windows = tiny_observer(Path(temp) / "first")
            second, _ = tiny_observer(Path(temp) / "second")
            np.testing.assert_array_equal(first.noise_banks["bank_A"], second.noise_banks["bank_A"])
            np.testing.assert_array_equal(first.anchors["bank_B"], second.anchors["bank_B"])

            seed_all(7)
            model = TimeGAN(input_features=5, hidden_dim=4, num_layers=2, epochs=1, batch_size=4)
            model.train()
            before_rng = _rng_snapshot()
            before_model = copy.deepcopy(model.state_dict())
            before_optimizers = [copy.deepcopy(opt.state_dict()) for opt in (model.optimizer_e, model.optimizer_g, model.optimizer_d)]
            first.on_checkpoint(model, "initial_untrained", 0)
            after_rng = _rng_snapshot()
            self.assertTrue(_rng_equal(before_rng, after_rng))
            self.assertTrue(model.training)
            self.assertTrue(state_equal(before_model, model.state_dict()))
            self.assertTrue(state_equal(before_optimizers, [opt.state_dict() for opt in (model.optimizer_e, model.optimizer_g, model.optimizer_d)]))

            checkpoint = torch.load(Path(temp) / "first" / "checkpoints" / "initial_untrained.pt", weights_only=False)
            self.assertTrue(state_equal(before_model, checkpoint["model_state_dict"]))
            self.assertTrue(state_equal(before_optimizers, [checkpoint[f"optimizer_{name}_state_dict"] for name in ("e", "g", "d")]))
            self.assertEqual(checkpoint["name"], "initial_untrained")
            metrics = __import__("json").loads((Path(temp) / "first" / "metrics" / "initial_untrained.json").read_text())
            self.assertEqual(metrics["generated"]["bank_A"]["sample_shape"], [3, 8, 5])

    def test_instrumented_and_uninstrumented_training_have_exact_parity(self):
        rng = np.random.default_rng(11)
        training_data = rng.uniform(0.05, 0.95, size=(8, 8, 5)).astype(np.float32)
        with tempfile.TemporaryDirectory() as temp:
            seed_all(42)
            plain = TimeGAN(input_features=5, hidden_dim=4, num_layers=2, epochs=1, batch_size=4)
            plain.fit(training_data)
            plain_post_rng = _rng_snapshot()
            plain_model = copy.deepcopy(plain.state_dict())
            plain_optimizers = [copy.deepcopy(opt.state_dict()) for opt in (plain.optimizer_e, plain.optimizer_g, plain.optimizer_d)]
            plain_history = copy.deepcopy(plain.history)
            plain_losses = copy.deepcopy(plain.losses)

            seed_all(42)
            observed = TimeGAN(input_features=5, hidden_dim=4, num_layers=2, epochs=1, batch_size=4)
            observer, _ = tiny_observer(Path(temp) / "observed")
            observed.fit(training_data, diagnostic_observer=observer)
            observer.write_training_diagnostics(observed)
            observed_post_rng = _rng_snapshot()

            self.assertTrue(_rng_equal(plain_post_rng, observed_post_rng))
            self.assertTrue(state_equal(plain_model, observed.state_dict()))
            self.assertTrue(state_equal(plain_optimizers, [opt.state_dict() for opt in (observed.optimizer_e, observed.optimizer_g, observed.optimizer_d)]))
            self.assertEqual(plain_history, observed.history)
            self.assertEqual(plain_losses, observed.losses)
            self.assertEqual(len(observer.snapshot_names), 4)
            self.assertEqual(observer.snapshot_names[-1], "joint_epoch_0001")

            final_checkpoint = torch.load(
                Path(temp) / "observed" / "checkpoints" / "joint_epoch_0001.pt",
                weights_only=False,
            )
            self.assertTrue(state_equal(observed.state_dict(), final_checkpoint["model_state_dict"]))
            self.assertTrue(state_equal(
                [opt.state_dict() for opt in (observed.optimizer_e, observed.optimizer_g, observed.optimizer_d)],
                [final_checkpoint[f"optimizer_{name}_state_dict"] for name in ("e", "g", "d")],
            ))
            stages = {record["stage"] for record in observer.batch_records}
            self.assertEqual(stages, {
                "embedding", "supervisor", "joint_generator", "joint_autoencoder", "joint_discriminator"
            })
            supervisor_record = next(record for record in observer.batch_records if record["stage"] == "supervisor")
            self.assertIsNone(supervisor_record["gradient_norms"]["generator"])
            self.assertIsNotNone(supervisor_record["gradient_norms"]["supervisor"])
            generator_record = next(record for record in observer.batch_records if record["stage"] == "joint_generator")
            self.assertIsNotNone(generator_record["gradient_norms"]["generator"])
            self.assertIsNotNone(generator_record["gradient_norms"]["supervisor"])

            # Same post-fit Torch state gives identical outputs from the public transform API.
            torch.set_rng_state(plain_post_rng["torch_cpu"])
            plain_output = plain.transform((3, 8, 5))
            torch.set_rng_state(observed_post_rng["torch_cpu"])
            observed_output = observed.transform((3, 8, 5))
            np.testing.assert_array_equal(plain_output, observed_output)


if __name__ == "__main__":
    unittest.main()
