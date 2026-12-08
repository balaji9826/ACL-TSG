import math
import unittest

import numpy as np
import torch

from acl_tsg.logical_loss import (
    LogicalLossConfig,
    OHLCVLogicalLoss,
    validate_soft_rules,
)
from acl_tsg.rules import Rule, RuleKind


def make_loss(**kwargs):
    return OHLCVLogicalLoss(
        np.zeros(5),
        np.ones(5),
        np.array([100.0, 110.0, 120.0]),
        **kwargs,
    )


class DifferentiableLogicalLossTests(unittest.TestCase):
    def test_feasible_ohlc_volume_and_price_floor_have_zero_penalty(self):
        loss = make_loss()
        rows = torch.tensor([[[0.0, 0.02, -0.02, 0.01, 1.0]]], dtype=torch.float32)
        parts = loss.components(rows, anchors=[100.0])
        self.assertEqual(float(parts["order"]), 0.0)
        self.assertEqual(float(parts["price_floor"]), 0.0)
        self.assertEqual(float(parts["volume"]), 0.0)
        self.assertEqual(float(parts["total"]), 0.0)

    def test_infeasible_ohlc_has_expected_huberized_pair_penalty(self):
        loss = make_loss(config=LogicalLossConfig(smooth_hinge_tau=0.1))
        # Low is 0.2 above Open, Close and High; the other two relations pass.
        rows = torch.tensor([[[0.0, 0.0, 0.2, 0.0, 1.0]]], dtype=torch.float32)
        parts = loss.components(rows, anchors=[100.0])
        pair_violation = 0.2 / math.sqrt(2.0)
        single_penalty = pair_violation - 0.05
        expected_order = 3.0 * single_penalty / 5.0
        self.assertAlmostEqual(float(parts["order"]), expected_order, places=6)
        self.assertGreater(float(parts["total"]), 0.0)

    def test_volume_and_price_floor_violations_are_penalized_before_clamping(self):
        loss = make_loss(price_floor=1e-12)
        rows = torch.tensor(
            [[[ -40.0, -40.0, -40.0, -40.0, -0.5 ]]],
            dtype=torch.float32,
        )
        parts = loss.components(rows, anchors=[100.0])
        self.assertEqual(float(parts["order"]), 0.0)
        self.assertGreater(float(parts["price_floor"]), 0.0)
        self.assertGreater(float(parts["volume"]), 0.0)

    def test_soft_rule_tolerance_and_weight_are_applied(self):
        rule = Rule(
            id="open-floor",
            name="Open lower bound",
            feature="open",
            operator="ge",
            threshold=105.0,
            kind=RuleKind.SOFT,
            weight=2.0,
            tolerance=10.0,
        )
        loss = make_loss(rules=(rule,))
        feasible = torch.tensor([[[0.0, 0.02, -0.02, 0.0, 1.0]]])
        parts = loss.components(feasible, anchors=[100.0])
        self.assertEqual(float(parts["soft_rule:open-floor"]), 0.0)

        violated = torch.tensor([[[-0.1, 0.02, -0.2, 0.0, 1.0]]])
        violated_parts = loss.components(violated, anchors=[100.0])
        self.assertGreater(float(violated_parts["soft_rule:open-floor"]), 0.0)
        log_violation = math.log(95.0) - (math.log(100.0) - 0.1)
        expected = 2.0 * (log_violation ** 2 / 0.2)
        self.assertAlmostEqual(
            float(violated_parts["soft_rule:open-floor"]),
            expected,
            places=5,
        )

    def test_finite_nonzero_gradients_flow_to_input_tensor(self):
        loss = make_loss()
        generated = torch.tensor(
            [[[0.2, 0.0, 0.3, -0.1, -0.2], [0.1, -0.2, 0.2, 0.3, -0.1]]],
            dtype=torch.float32,
            requires_grad=True,
        )
        total = loss.components(generated, anchors=[100.0])["total"]
        total.backward()
        self.assertIsNotNone(generated.grad)
        self.assertTrue(torch.isfinite(generated.grad).all())
        self.assertGreater(float(generated.grad.abs().sum()), 0.0)

    def test_extreme_finite_returns_remain_numerically_finite(self):
        loss = make_loss()
        generated = torch.tensor(
            [[[1e20, -1e20, 1e20, -1e20, -1e20]]],
            dtype=torch.float32,
            requires_grad=True,
        )
        total = loss.components(generated, anchors=[100.0])["total"]
        self.assertTrue(torch.isfinite(total))
        total.backward()
        self.assertTrue(torch.isfinite(generated.grad).all())

    def test_unsupported_or_malformed_soft_rules_are_rejected(self):
        unsupported = Rule("r1", "bad operator", "open", "approx", 1.0)
        with self.assertRaisesRegex(ValueError, "operator"):
            validate_soft_rules((unsupported,))
        unsupported_feature = Rule("r2", "bad feature", "adjusted_close", "ge", 1.0)
        with self.assertRaisesRegex(ValueError, "feature"):
            validate_soft_rules((unsupported_feature,))
        hard_rule = Rule("r3", "user hard", "open", "ge", 1.0, kind=RuleKind.HARD)
        with self.assertRaisesRegex(ValueError, "must be soft"):
            validate_soft_rules((hard_rule,))
        boolean_weight = Rule("r4", "boolean weight", "open", "ge", 1.0, weight=True)
        with self.assertRaisesRegex(ValueError, "not booleans"):
            validate_soft_rules((boolean_weight,))
        boolean_bound = Rule("r5", "boolean bound", "open", "ge", True)
        with self.assertRaisesRegex(ValueError, "boolean"):
            validate_soft_rules((boolean_bound,))

    def test_invalid_scalers_anchors_and_loss_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            make_loss(price_floor=0.0)
        with self.assertRaises(ValueError):
            OHLCVLogicalLoss(np.zeros(5), np.array([1, 1, 1, 1, 0]), [100.0])
        with self.assertRaises(ValueError):
            OHLCVLogicalLoss(np.zeros(5), np.ones(5), [100.0, np.nan])
        with self.assertRaises(ValueError):
            LogicalLossConfig(smooth_hinge_tau=0.0)


if __name__ == "__main__":
    unittest.main()
