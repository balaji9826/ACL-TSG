from __future__ import annotations

from copy import deepcopy
import random
import tempfile
from pathlib import Path
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from acl_tsg.joint_objective import (
    ARM_DESCRIPTIONS,
    ARMS,
    active_discriminator_terms,
    active_generator_terms,
    discriminator_objective_for_arm,
    embedder_recovery_objective_for_arm,
    generator_objective_for_arm,
)
from acl_tsg.return_preprocessing import ohlcv_to_return_features
from acl_tsg.training_diagnostics import (
    StageDiversityObserver,
    _rng_equal,
    _rng_snapshot,
)
from scripts import run_phase41_acf_calibration as phase41
from timegan import TimeGAN


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def tree_equal(left, right):
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return left.shape == right.shape and left.dtype == right.dtype and torch.equal(left.cpu(), right.cpu())
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return left.shape == right.shape and left.dtype == right.dtype and np.array_equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(tree_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(tree_equal(a, b) for a, b in zip(left, right))
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def stock_rows(count: int, phase: float = 0.0) -> np.ndarray:
    step = np.arange(count, dtype=np.float64)
    close = 100.0 * np.exp(0.001 * step + 0.006 * np.sin(step * 0.37 + phase))
    open_price = close * np.exp(0.001 * np.sin(step * 0.23 + phase))
    wick = 0.002 + 0.001 * np.abs(np.cos(step * 0.31 + phase))
    high = np.maximum(open_price, close) * np.exp(wick)
    low = np.minimum(open_price, close) * np.exp(-wick)
    volume = 1000.0 + 17.0 * step + 30.0 * np.sin(step * 0.19 + phase)
    return np.column_stack((open_price, high, low, close, volume))


def make_observer(path: Path, windows: np.ndarray, seed: int = 31):
    train_raw = stock_rows(24)
    validation_raw = stock_rows(24, phase=0.2)
    scaler = MinMaxScaler().fit(ohlcv_to_return_features(train_raw))
    observer = StageDiversityObserver(
        path,
        scaler=scaler,
        training_close=train_raw[:, 3],
        training_raw=train_raw,
        validation_raw=validation_raw,
        training_windows=windows,
        seed=seed,
        epochs=1,
        sample_count=3,
        sequence_length=8,
    )
    return observer


class JointObjectiveDefinitionTests(unittest.TestCase):
    def test_arms_do_not_change_model_initialization_or_rng_consumption(self):
        seed_all(711)
        original = TimeGAN(input_features=5, hidden_dim=4, num_layers=2, epochs=1)
        original_rng = _rng_snapshot()
        seed_all(711)
        candidate = TimeGAN(
            input_features=5, hidden_dim=4, num_layers=2, epochs=1,
            joint_objective_arm="C",
        )
        candidate_rng = _rng_snapshot()
        self.assertTrue(tree_equal(original.state_dict(), candidate.state_dict()))
        self.assertTrue(_rng_equal(original_rng, candidate_rng))

    def _components(self):
        adv_supervised = torch.tensor(2.0, requires_grad=True)
        adv_raw = torch.tensor(3.0, requires_grad=True)
        supervised = torch.tensor(4.0, requires_grad=True)
        std_match = torch.tensor(1.0, requires_grad=True)
        mean_match = torch.tensor(0.25, requires_grad=True)
        return {
            "adversarial_supervised": adv_supervised,
            "adversarial_raw": adv_raw,
            "supervised": supervised,
            "std_match": std_match,
            "mean_match": mean_match,
            "moment_match": std_match + mean_match,
        }

    def test_six_arms_have_distinct_generator_objectives_and_expected_masks(self):
        components = self._components()
        original = (
            components["adversarial_supervised"]
            + components["adversarial_raw"]
            + 100.0 * components["supervised"].sqrt()
            + 100.0 * components["moment_match"]
        )
        totals = {
            arm: generator_objective_for_arm(arm, original, components)
            for arm in ARMS
        }
        values = [float(value.detach()) for value in totals.values()]
        self.assertEqual(len(set(values)), 6)
        self.assertIs(totals["A"], original)

        expected_active = {
            "A": {"adversarial_supervised", "adversarial_raw", "supervised", "std_match", "mean_match", "moment_match"},
            "B": {"supervised", "moment_match"},
            "C": {"adversarial_supervised", "supervised", "moment_match"},
            "D": {"adversarial_supervised", "adversarial_raw", "supervised", "std_match"},
            "E": {"adversarial_supervised", "adversarial_raw", "supervised", "mean_match"},
            "F": {"adversarial_supervised", "adversarial_raw", "moment_match"},
        }
        for arm in ARMS:
            self.assertEqual(set(active_generator_terms(arm, components)), expected_active[arm])
            self.assertTrue(ARM_DESCRIPTIONS[arm])

    def test_gradient_routing_matches_each_removed_component(self):
        components = self._components()
        original = (
            components["adversarial_supervised"]
            + components["adversarial_raw"]
            + 100.0 * components["supervised"].sqrt()
            + 100.0 * components["moment_match"]
        )
        params = [components[name] for name in (
            "adversarial_supervised", "adversarial_raw", "supervised", "std_match", "mean_match"
        )]
        expected_none = {
            "A": set(),
            "B": {0, 1},
            "C": {1},
            "D": {4},
            "E": {3},
            "F": {2},
        }
        for arm in ARMS:
            loss = generator_objective_for_arm(arm, original, components)
            gradients = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            self.assertEqual({i for i, grad in enumerate(gradients) if grad is None}, expected_none[arm])

    def test_raw_path_arm_removes_only_raw_fake_terms_and_keeps_real_positive(self):
        real = torch.tensor(5.0, requires_grad=True)
        fake_supervised = torch.tensor(7.0, requires_grad=True)
        fake_raw = torch.tensor(11.0, requires_grad=True)
        components = {"real": real, "fake_supervised": fake_supervised, "fake_raw": fake_raw}
        original = real + fake_supervised + fake_raw

        self.assertIs(discriminator_objective_for_arm("A", original, components), original)
        masked = discriminator_objective_for_arm("C", original, components)
        self.assertEqual(float(masked.detach()), 12.0)
        gradients = torch.autograd.grad(masked, (real, fake_supervised, fake_raw), allow_unused=True)
        self.assertIsNotNone(gradients[0])
        self.assertIsNotNone(gradients[1])
        self.assertIsNone(gradients[2])
        for arm in ARMS:
            self.assertIn("real", active_discriminator_terms(arm, components))

    def test_supervised_arm_removes_both_joint_terms_but_not_pretraining(self):
        reconstruction = torch.tensor(2.0, requires_grad=True)
        supervised = torch.tensor(3.0, requires_grad=True)
        original = reconstruction + supervised
        self.assertIs(embedder_recovery_objective_for_arm("A", reconstruction, original), original)
        arm_f = embedder_recovery_objective_for_arm("F", reconstruction, original)
        self.assertIs(arm_f, reconstruction)
        self.assertEqual(set(active_generator_terms("F", self._components())), {
            "adversarial_supervised", "adversarial_raw", "moment_match"
        })

    def test_nonbaseline_arms_reject_logical_loss_mixture(self):
        with self.assertRaisesRegex(ValueError, "logical_loss_weight=0"):
            TimeGAN(input_features=5, hidden_dim=4, num_layers=2, epochs=1,
                    logical_loss_fn=lambda value: {"total": value.sum()},
                    logical_loss_weight=0.1, recovery_output_activation="linear",
                    joint_objective_arm="B")


class Phase45DiagnosticSafeguardTests(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)

    def test_component_gradient_probe_preserves_rng_gradients_and_optimizer_state(self):
        parameter = torch.nn.Parameter(torch.tensor(1.25))
        other = torch.nn.Parameter(torch.tensor(0.75))
        optimizer = torch.optim.Adam([parameter, other], lr=0.01)
        (parameter.square() + other.square()).backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_state = deepcopy(optimizer.state_dict())
        grad_before = [parameter.grad, other.grad]
        probe = object.__new__(StageDiversityObserver)
        seed_all(123)
        rng_before = _rng_snapshot()
        total = parameter.square() + 2.0 * other.square()
        result = probe.component_gradient_diagnostics(
            {"parameter_term": parameter.square(), "other_term": 2.0 * other.square()},
            total,
            [parameter, other],
            active_names={"parameter_term", "other_term"},
        )
        self.assertTrue(_rng_equal(rng_before, _rng_snapshot()))
        self.assertEqual(grad_before, [parameter.grad, other.grad])
        self.assertTrue(tree_equal(optimizer_state, optimizer.state_dict()))
        self.assertGreater(result["total_gradient_norm"], 0)
        self.assertEqual(set(result["components"]), {"parameter_term", "other_term"})

    def test_batch_hashing_is_rng_isolated(self):
        probe = object.__new__(StageDiversityObserver)
        probe.batch_order_records = []
        x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        z = torch.flip(x, dims=(1,))
        seed_all(99)
        before = _rng_snapshot()
        probe.record_batch_signature("probe", 1, 0, x, z)
        self.assertTrue(_rng_equal(before, _rng_snapshot()))
        self.assertEqual(len(probe.batch_order_records), 1)
        self.assertEqual(len(probe.batch_order_records[0]["sha256"]), 64)

    def test_instrumented_arm_a_has_exact_training_and_rng_parity(self):
        self.addCleanup(torch.set_num_threads, self.old_threads)
        train_rng = np.random.default_rng(321)
        data = train_rng.uniform(0.05, 0.95, size=(8, 8, 5)).astype(np.float32)

        seed_all(42)
        baseline = TimeGAN(
            module_name="gru", input_features=5, hidden_dim=4, num_layers=2,
            epochs=1, batch_size=4, learning_rate=1e-3, device="cpu",
        )
        baseline.fit(data)
        baseline_state = deepcopy(baseline.state_dict())
        baseline_optimizers = [deepcopy(opt.state_dict()) for opt in (
            baseline.optimizer_e, baseline.optimizer_g, baseline.optimizer_d
        )]
        baseline_history = deepcopy(baseline.history)
        baseline_losses = deepcopy(baseline.losses)
        baseline_rng = _rng_snapshot()

        with tempfile.TemporaryDirectory() as temp:
            seed_all(42)
            arm_a = TimeGAN(
                module_name="gru", input_features=5, hidden_dim=4, num_layers=2,
                epochs=1, batch_size=4, learning_rate=1e-3, device="cpu",
                joint_objective_arm="A",
            )
            observer = make_observer(Path(temp) / "arm_a", data)
            fixed_noise = {name: value.copy() for name, value in observer.noise_banks.items()}
            arm_a.fit(data, diagnostic_observer=observer)
            observer.write_training_diagnostics(arm_a)
            arm_a_rng = _rng_snapshot()

            self.assertTrue(tree_equal(baseline_state, arm_a.state_dict()))
            self.assertTrue(tree_equal(baseline_optimizers, [opt.state_dict() for opt in (
                arm_a.optimizer_e, arm_a.optimizer_g, arm_a.optimizer_d
            )]))
            self.assertEqual(baseline_history, arm_a.history)
            self.assertEqual(baseline_losses, arm_a.losses)
            self.assertTrue(_rng_equal(baseline_rng, arm_a_rng))
            for name, expected in fixed_noise.items():
                np.testing.assert_array_equal(observer.noise_banks[name], expected)
            self.assertEqual(observer.snapshot_names, [
                "initial_untrained", "after_embedding_recovery", "after_supervisor", "joint_epoch_0001"
            ])
            diagnostics = __import__("json").loads(
                (Path(temp) / "arm_a" / "training_diagnostics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(diagnostics["joint_objective_arm"], "A")
            self.assertEqual(diagnostics["batch_order_record_count"], 10)
            self.assertTrue(any(
                record["component_gradient_diagnostics"] is not None
                for record in diagnostics["batch_diagnostics"]
            ))
            final = torch.load(
                Path(temp) / "arm_a" / "checkpoints" / "joint_epoch_0001.pt",
                map_location="cpu", weights_only=False,
            )
            self.assertTrue(tree_equal(arm_a.state_dict(), final["model_state_dict"]))
            self.assertTrue(tree_equal(
                [opt.state_dict() for opt in (arm_a.optimizer_e, arm_a.optimizer_g, arm_a.optimizer_d)],
                [final[f"optimizer_{name}_state_dict"] for name in ("e", "g", "d")],
            ))


class Phase45DataBoundaryTests(unittest.TestCase):
    def test_established_loader_requests_only_training_plus_validation_rows(self):
        count = phase41.VALIDATION_END
        raw = stock_rows(count)
        frame = pd.DataFrame(raw, columns=("Open", "High", "Low", "Close", "Volume"))
        with mock.patch.object(phase41.pd, "read_csv", return_value=frame) as read_csv:
            loaded = phase41._load_train_validation(Path("synthetic-fixture.csv"))
        read_csv.assert_called_once()
        self.assertEqual(read_csv.call_args.kwargs["nrows"], count)
        self.assertEqual(loaded["metadata"]["rows_read"], count)
        self.assertEqual(loaded["metadata"]["held_out_test_rows_read"], 0)
        self.assertEqual(loaded["metadata"]["training_rows"], 2579)
        self.assertEqual(loaded["metadata"]["validation_rows"], 553)


if __name__ == "__main__":
    unittest.main()
