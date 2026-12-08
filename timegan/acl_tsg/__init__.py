"""ACL-TSG research components kept separate from the TimeGAN baseline."""

from .conflicts import (
    ConflictReport,
    FeasibilityStatus,
    detect_conflicts,
    recommend_resolutions,
    verify_rule_change,
)
from .rules import (
    ConstraintStatus,
    OHLCV_FIELDS,
    OHLCV_ORDER_RULES,
    OHLCVValidationReport,
    Rule,
    RuleKind,
    ViolationSummary,
    cvar_upper_tail,
    evaluate_ohlcv,
    evaluate_rule,
    violation_summary,
)
from .projection import OHLCVRepairResult, repair_ohlcv

__all__ = [
    "ConflictReport",
    "ConstraintStatus",
    "FeasibilityStatus",
    "OHLCV_FIELDS",
    "OHLCV_ORDER_RULES",
    "OHLCVRepairResult",
    "OHLCVValidationReport",
    "Rule",
    "RuleKind",
    "ViolationSummary",
    "cvar_upper_tail",
    "detect_conflicts",
    "evaluate_ohlcv",
    "evaluate_rule",
    "recommend_resolutions",
    "repair_ohlcv",
    "verify_rule_change",
    "violation_summary",
]
