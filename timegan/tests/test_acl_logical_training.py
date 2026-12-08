import unittest

import numpy as np
import torch

from acl_tsg.logical_loss import OHLCVLogicalLoss
from timegan import TimeGAN


def tiny_training_data():
    rng = np.random.default_rng(8)
    data = rng.normal(0.0, 0.15, size=(8, 4, 5)).astype(np.float32)
    return data


def train_model(seed, *, logical_weight=0.0, logical_loss_fn=None):
    torch.manual_seed(seed)
    model = TimeGAN(
        module_name="gru",
        input_features=5,
        hidden_dim=3,
        num_layers=2,
        epochs=1,
        batch_size=4,
        device="cpu",
        recovery_output_activation="linear",
        logical_loss_fn=logical_loss_fn,
        logical_loss_weight=logical_weight,
    )
    model.fit(tiny_training_data())
    output = model.transform((3, 4, 5))
    return model, output


class LogicalTrainingIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)

    def test_logical_gradient_flows_through_recovery_supervisor_and_generator(self):
        torch.manual_seed(31)
        logical = OHLCVLogicalLoss(np.zeros(5), np.ones(5), [100.0, 110.0], seed=31)
        model = TimeGAN(
            module_name="gru",
            input_features=5,
            hidden_dim=3,
            num_layers=2,
            epochs=1,
            batch_size=4,
            device="cpu",
            recovery_output_activation="linear",
            logical_loss_fn=logical,
            logical_loss_weight=0.5,
        )
        with torch.no_grad():
            model.recovery.model[0].weight.fill_(0.01)
            model.recovery.model[0].bias.copy_(torch.tensor([0.2, 0.0, 0.3, -0.1, -0.2]))
        noise = torch.rand((3, 4, 5))
        generated = model.recovery(model.supervisor(model.generator(noise)))
        loss = logical.components(generated, anchors=[100.0, 100.0, 100.0])["total"]
        self.assertTrue(loss.requires_grad)
        loss.backward()

        for network in (model.recovery, model.supervisor, model.generator):
            gradients = [parameter.grad for parameter in network.parameters()]
            self.assertTrue(any(gradient is not None for gradient in gradients))
            active = [gradient for gradient in gradients if gradient is not None]
            self.assertTrue(all(torch.isfinite(gradient).all() for gradient in active))
            self.assertGreater(sum(float(gradient.abs().sum()) for gradient in active), 0.0)

    def test_zero_weight_skips_callback_and_exactly_matches_baseline_output(self):
        def should_not_run(_):
            raise AssertionError("logical callback ran at zero weight")

        baseline, baseline_output = train_model(73)
        disabled, disabled_output = train_model(
            73, logical_weight=0.0, logical_loss_fn=should_not_run
        )
        np.testing.assert_array_equal(disabled_output, baseline_output)
        self.assertEqual(disabled.history["joint"], baseline.history["joint"])
        self.assertNotIn("logical_components", disabled.history["joint"][0])

    def test_positive_logical_training_is_seeded_and_records_components(self):
        def make_loss():
            return OHLCVLogicalLoss(
                np.zeros(5), np.ones(5), [100.0, 110.0, 120.0], seed=19
            )

        first, first_output = train_model(91, logical_weight=0.2, logical_loss_fn=make_loss())
        second, second_output = train_model(91, logical_weight=0.2, logical_loss_fn=make_loss())
        np.testing.assert_array_equal(first_output, second_output)
        components = first.history["joint"][0]["logical_components"]
        self.assertEqual(
            set(components), {"order", "price_floor", "volume", "soft_rules", "total"}
        )
        self.assertTrue(all(np.isfinite(value) for value in components.values()))

    def test_training_objective_includes_a_nonzero_logical_component(self):
        def known_penalty(generated):
            penalty = generated.square().mean() + 1.0
            return {"probe": penalty, "total": penalty}

        model, _ = train_model(37, logical_weight=0.5, logical_loss_fn=known_penalty)
        history = model.history["joint"][0]
        self.assertGreater(history["logical_components"]["probe"], 1.0)
        self.assertEqual(history["logical_weight"], 0.5)

    def test_positive_weight_requires_a_differentiable_loss_callback(self):
        with self.assertRaisesRegex(ValueError, "requires logical_loss_fn"):
            TimeGAN(input_features=5, logical_loss_weight=0.5)
        with self.assertRaisesRegex(ValueError, "linear Recovery"):
            TimeGAN(
                input_features=5,
                logical_loss_fn=lambda generated: {"total": generated.sum()},
                logical_loss_weight=0.5,
            )


if __name__ == "__main__":
    unittest.main()
