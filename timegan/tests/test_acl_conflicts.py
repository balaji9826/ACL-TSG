import unittest

from acl_tsg.conflicts import (
    FeasibilityStatus,
    detect_conflicts,
    recommend_resolutions,
    verify_rule_change,
)
from acl_tsg.rules import Rule, RuleKind


class ConflictDetectionTests(unittest.TestCase):
    def test_infeasible_hard_rules_are_unsat_and_block_training(self):
        rules = [
            Rule("open-min", "Open minimum", "open", "ge", 110, RuleKind.HARD, priority=80),
            Rule("high-max", "High maximum", "high", "le", 100, RuleKind.HARD, priority=70),
        ]
        report = detect_conflicts(rules)
        self.assertEqual(report.status, FeasibilityStatus.UNSAT)
        self.assertFalse(report.can_train)
        self.assertGreaterEqual(len(report.hard_conflicts), 1)
        self.assertTrue(all(
            set(conflict.rule_ids) == {"open-min", "high-max"}
            for conflict in report.hard_conflicts
        ))

    def test_infeasible_soft_rules_are_reported_as_unresolved_tradeoff(self):
        rules = [
            Rule("open-min", "Open minimum", "open", "ge", 110, RuleKind.SOFT, priority=80),
            Rule("high-max", "High maximum", "high", "le", 100, RuleKind.SOFT, priority=20),
        ]
        report = detect_conflicts(rules)
        self.assertEqual(report.status, FeasibilityStatus.SAT)
        self.assertTrue(report.can_train)
        self.assertGreaterEqual(len(report.soft_tradeoffs), 1)
        self.assertTrue(all(
            set(conflict.rule_ids) == {"open-min", "high-max"}
            for conflict in report.soft_tradeoffs
        ))
        self.assertTrue(report.has_unresolved_soft_tradeoffs)

    def test_mixed_hard_soft_conflict_is_a_soft_tradeoff(self):
        rules = [
            Rule("open-min", "Open minimum", "open", "ge", 110, RuleKind.SOFT, priority=20),
            Rule("high-max", "High maximum", "high", "le", 100, RuleKind.HARD, priority=80),
        ]
        report = detect_conflicts(rules)
        self.assertEqual(report.status, FeasibilityStatus.SAT)
        self.assertGreaterEqual(len(report.soft_tradeoffs), 1)
        self.assertEqual(len(report.hard_conflicts), 0)

    def test_unsupported_rule_returns_unknown_and_does_not_pass(self):
        rules = [Rule("custom", "Unsupported", "open", "approx", 10, RuleKind.HARD)]
        report = detect_conflicts(rules)
        self.assertEqual(report.status, FeasibilityStatus.UNKNOWN)
        self.assertFalse(report.can_train)
        self.assertEqual(report.unknown_rule_ids, ("custom",))

    def test_feasible_bounds_and_intrinsic_ohlcv_relations_pass(self):
        rules = [
            Rule("open-range", "Open range", "open", "between", (9, 11), RuleKind.HARD),
            Rule("close-range", "Close range", "close", "between", (9, 12), RuleKind.HARD),
            Rule("volume-floor", "Volume floor", "volume", "ge", 0, RuleKind.HARD),
        ]
        report = detect_conflicts(rules)
        self.assertEqual(report.status, FeasibilityStatus.SAT)
        self.assertTrue(report.can_train)
        self.assertEqual(report.hard_conflicts, ())

    def test_recommendations_are_ranked_without_mutating_rules(self):
        rules = [
            Rule("open-min", "Open minimum", "open", "ge", 110, RuleKind.HARD, priority=80),
            Rule("high-max", "High maximum", "high", "le", 100, RuleKind.HARD, priority=20),
        ]
        report = detect_conflicts(rules)
        recommendations = recommend_resolutions(rules, report)
        self.assertGreaterEqual(len(recommendations), 1)
        self.assertEqual(recommendations[0].rule_id, "high-max")
        self.assertEqual(rules[1].threshold, 100)

    def test_rule_change_must_be_rechecked_against_full_rule_set(self):
        rules = [
            Rule("open-min", "Open minimum", "open", "ge", 110, RuleKind.HARD, priority=80),
            Rule("high-max", "High maximum", "high", "le", 100, RuleKind.HARD, priority=20),
        ]
        changed = Rule("high-max", "High maximum", "high", "le", 120, RuleKind.HARD, priority=20)
        updated_rules, verification = verify_rule_change(rules, changed)
        self.assertEqual(verification.status, FeasibilityStatus.SAT)
        self.assertEqual(updated_rules[1].threshold, 120)
        self.assertEqual(rules[1].threshold, 100)

    def test_change_that_leaves_conflict_is_rejected(self):
        rules = [
            Rule("open-min", "Open minimum", "open", "ge", 110, RuleKind.HARD),
            Rule("high-max", "High maximum", "high", "le", 100, RuleKind.HARD),
        ]
        changed = Rule("high-max", "High maximum", "high", "le", 105, RuleKind.HARD)
        with self.assertRaises(ValueError):
            verify_rule_change(rules, changed)


if __name__ == "__main__":
    unittest.main()
