"""Differentiable OHLCV penalties for standardized return-feature samples.

The callable keeps generated tensors in PyTorch throughout. It deliberately
does not perform feasibility repair; projection remains a separate
post-generation operation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from .rules import OHLCV_FIELDS, Rule, RuleKind


@dataclass(frozen=True)
class LogicalLossConfig:
    """Fixed, non-adaptive loss settings."""

    smooth_hinge_tau: float = 0.1
    order_weight: float = 1.0
    price_floor_weight: float = 1.0
    volume_weight: float = 1.0
    soft_rules_weight: float = 1.0
    scale_epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if not math.isfinite(self.smooth_hinge_tau) or self.smooth_hinge_tau <= 0:
            raise ValueError("smooth_hinge_tau must be finite and positive.")
        for name in ("order_weight", "price_floor_weight", "volume_weight", "soft_rules_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if not math.isfinite(self.scale_epsilon) or self.scale_epsilon <= 0:
            raise ValueError("scale_epsilon must be finite and positive.")


def validate_soft_rules(rules: Sequence[Rule]) -> tuple[Rule, ...]:
    """Validate every supplied rule and return enabled supported soft rules.

    Unsupported entries are rejected even when disabled or assigned zero
    weight so they cannot disappear silently from the configured experiment.
    """

    output: list[Rule] = []
    ids: set[str] = set()
    for rule in rules:
        if not isinstance(rule, Rule):
            raise TypeError("Configured constraints must be Rule instances.")
        if rule.id in ids:
            raise ValueError(f"Duplicate rule id: {rule.id!r}.")
        ids.add(rule.id)
        if rule.feature.casefold() not in OHLCV_FIELDS:
            raise ValueError(f"Unsupported rule feature: {rule.feature!r}.")
        if rule.operator not in {"ge", "le", "between"}:
            raise ValueError(f"Unsupported rule operator: {rule.operator!r}.")
        if rule.kind is not RuleKind.SOFT:
            raise ValueError("User-configured training rules must be soft.")
        if isinstance(rule.weight, bool) or isinstance(rule.tolerance, bool):
            raise ValueError(f"Rule {rule.id!r} weight and tolerance must be numeric scalars, not booleans.")
        if not math.isfinite(rule.weight) or rule.weight < 0:
            raise ValueError(f"Rule {rule.id!r} has invalid weight.")
        if not math.isfinite(rule.tolerance) or rule.tolerance < 0:
            raise ValueError(f"Rule {rule.id!r} has invalid tolerance.")
        if rule.operator in {"ge", "le"}:
            if isinstance(rule.threshold, bool):
                raise ValueError(f"Rule {rule.id!r} bound must not be boolean.")
            try:
                bound = float(rule.threshold)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Rule {rule.id!r} requires one numeric bound.") from exc
            if not math.isfinite(bound):
                raise ValueError(f"Rule {rule.id!r} requires a finite bound.")
        else:
            if not isinstance(rule.threshold, (tuple, list)) or len(rule.threshold) != 2:
                raise ValueError(f"Rule {rule.id!r} requires two between bounds.")
            if any(isinstance(value, bool) for value in rule.threshold):
                raise ValueError(f"Rule {rule.id!r} between bounds must not be booleans.")
            try:
                lower, upper = (float(value) for value in rule.threshold)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Rule {rule.id!r} requires numeric between bounds.") from exc
            if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
                raise ValueError(f"Rule {rule.id!r} has invalid between bounds.")
        if rule.enabled:
            output.append(rule)
    return tuple(output)


def _smooth_positive(values: Tensor, tau: float) -> Tensor:
    """C1 positive-part penalty with zero feasible loss and bounded slope."""

    positive = torch.clamp(values, min=0.0)
    return torch.where(
        positive < tau,
        positive.square() / (2.0 * tau),
        positive - 0.5 * tau,
    )


class OHLCVLogicalLoss:
    """Calculate differentiable violations from scaled OHLCV return features.

    Input feature order is Open_Return, High_Return, Low_Return,
    Close_Return, Log_Volume. The supplied scaler statistics and anchor pool
    must come from training observations only.
    """

    _ORDER_PAIRS = ((2, 0), (2, 3), (2, 1), (0, 1), (3, 1))
    _PRICE_INDEX = {"open": 0, "high": 1, "low": 2, "close": 3}

    def __init__(
        self,
        scaler_mean: Sequence[float],
        scaler_scale: Sequence[float],
        training_close: Sequence[float],
        *,
        rules: Sequence[Rule] = (),
        price_floor: float = 1e-12,
        config: LogicalLossConfig | None = None,
        seed: int = 42,
    ) -> None:
        mean = np.asarray(scaler_mean, dtype=np.float64)
        scale = np.asarray(scaler_scale, dtype=np.float64)
        closes = np.asarray(training_close, dtype=np.float64)
        if mean.shape != (5,) or scale.shape != (5,):
            raise ValueError("Scaler mean and scale must each contain five features.")
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Scaler parameters must be finite with positive scales.")
        if closes.ndim != 1 or closes.size == 0 or not np.isfinite(closes).all() or np.any(closes <= 0):
            raise ValueError("training_close must contain finite positive training prices.")
        if not math.isfinite(price_floor) or price_floor <= 0:
            raise ValueError("price_floor must be finite and positive.")
        if not isinstance(seed, int):
            raise ValueError("seed must be an integer.")

        self.scaler_mean = mean.astype(np.float32)
        self.scaler_scale = scale.astype(np.float32)
        self.training_close = closes.copy()
        self.rules = validate_soft_rules(rules)
        self.price_floor = float(price_floor)
        self.config = config or LogicalLossConfig()
        self.seed = seed
        self._anchor_rng = np.random.default_rng(seed)

    def sample_training_anchors(self, count: int) -> np.ndarray:
        if count < 1:
            raise ValueError("Anchor count must be positive.")
        return self._anchor_rng.choice(self.training_close, size=count, replace=True)

    def _rule_penalty(self, rule: Rule, coordinate: Tensor) -> Tensor:
        tolerance = float(rule.tolerance)
        feature = rule.feature.casefold()
        is_price = feature in self._PRICE_INDEX
        tau = self.config.smooth_hinge_tau
        scale = 1.0 if is_price else max(float(self.scaler_scale[4]), self.config.scale_epsilon)

        def encode(bound: float) -> float:
            if is_price:
                if bound <= 0:
                    raise ValueError("Nonpositive price bounds have no logarithm.")
                return math.log(bound)
            if bound < 0:
                raise ValueError("Negative volume bounds have no log1p transform.")
            return math.log1p(bound)

        if rule.operator == "ge":
            lower = float(rule.threshold) - tolerance
            if lower <= 0:
                return coordinate.new_zeros(())
            violation = (encode(lower) - coordinate) / scale
        elif rule.operator == "le":
            upper = float(rule.threshold) + tolerance
            if (is_price and upper <= 0) or (not is_price and upper < 0):
                # This soft rule is infeasible under the feature domain. Keep
                # its residual visible; conflict reporting explains why.
                return coordinate.new_tensor(float(rule.weight))
            violation = (coordinate - encode(upper)) / scale
        else:
            lower, upper = (float(value) for value in rule.threshold)
            lower -= tolerance
            upper += tolerance
            if (is_price and upper <= 0) or (not is_price and upper < 0):
                return coordinate.new_tensor(float(rule.weight))
            lower_violation = (
                coordinate.new_full(coordinate.shape, -math.inf)
                if lower <= 0
                else (encode(lower) - coordinate) / scale
            )
            upper_violation = (coordinate - encode(upper)) / scale
            violation = torch.maximum(lower_violation, upper_violation)
        return float(rule.weight) * _smooth_positive(violation, tau).mean()

    def components(
        self,
        scaled_features: Tensor,
        *,
        anchors: Sequence[float] | Tensor | None = None,
    ) -> dict[str, Tensor]:
        if not isinstance(scaled_features, Tensor) or scaled_features.ndim != 3 or scaled_features.shape[-1] != 5:
            raise ValueError("scaled_features must be a PyTorch tensor shaped (batch, steps, 5).")
        if scaled_features.shape[0] == 0 or scaled_features.shape[1] == 0:
            raise ValueError("scaled_features cannot have an empty batch or sequence.")
        if not scaled_features.is_floating_point():
            raise ValueError("scaled_features must use a floating-point dtype.")
        if not bool(torch.isfinite(scaled_features).all().item()):
            raise ValueError("scaled_features contain non-finite values.")

        device, dtype = scaled_features.device, scaled_features.dtype
        mean = torch.as_tensor(self.scaler_mean, device=device, dtype=dtype)
        scale = torch.as_tensor(self.scaler_scale, device=device, dtype=dtype)
        raw = scaled_features * scale + mean
        tau = self.config.smooth_hinge_tau
        eps = self.config.scale_epsilon

        order_terms = []
        for lower, upper in self._ORDER_PAIRS:
            pair_scale = torch.sqrt(scale[lower].square() + scale[upper].square()).clamp_min(eps)
            order_terms.append(_smooth_positive((raw[..., lower] - raw[..., upper]) / pair_scale, tau).mean())
        order = torch.stack(order_terms).mean()

        if anchors is None:
            anchor_values = self.sample_training_anchors(int(scaled_features.shape[0]))
            anchors_tensor = torch.as_tensor(anchor_values, device=device, dtype=dtype)
        else:
            anchors_tensor = torch.as_tensor(anchors, device=device, dtype=dtype)
        if anchors_tensor.shape != (scaled_features.shape[0],):
            raise ValueError("anchors must contain exactly one value per sequence.")
        if not bool(torch.isfinite(anchors_tensor).all().item()) or bool((anchors_tensor <= 0).any().item()):
            raise ValueError("anchors must be finite positive prices.")

        close_returns = raw[..., 3]
        prior_log_close = torch.log(anchors_tensor).unsqueeze(1) + torch.cumsum(close_returns, dim=1) - close_returns
        log_prices = prior_log_close.unsqueeze(-1) + raw[..., :4]
        log_floor = math.log(self.price_floor)
        floor_violation = (log_floor - log_prices)  # one log-price unit is the scale
        price_floor_loss = _smooth_positive(floor_violation, tau).mean()

        volume_scale = scale[4].clamp_min(eps)
        volume_loss = _smooth_positive(-raw[..., 4] / volume_scale, tau).mean()

        output: dict[str, Tensor] = {
            "order": order,
            "price_floor": price_floor_loss,
            "volume": volume_loss,
        }
        soft_terms = []
        for rule in self.rules:
            if rule.feature.casefold() in self._PRICE_INDEX:
                coordinate = log_prices[..., self._PRICE_INDEX[rule.feature.casefold()]]
            else:
                coordinate = raw[..., 4]
            rule_loss = self._rule_penalty(rule, coordinate)
            output[f"soft_rule:{rule.id}"] = rule_loss
            soft_terms.append(rule_loss)
        soft_total = torch.stack(soft_terms).sum() if soft_terms else scaled_features.new_zeros(())
        output["soft_rules"] = soft_total
        output["total"] = (
            self.config.order_weight * order
            + self.config.price_floor_weight * price_floor_loss
            + self.config.volume_weight * volume_loss
            + self.config.soft_rules_weight * soft_total
        )
        if not all(bool(torch.isfinite(value).all().item()) for value in output.values()):
            raise FloatingPointError("Logical loss produced a non-finite component.")
        return output

    def __call__(self, scaled_features: Tensor) -> Mapping[str, Tensor]:
        return self.components(scaled_features)
