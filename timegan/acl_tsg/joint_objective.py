"""Opt-in, term-level joint-objective ablations for Phase 4.5.

Arm A deliberately returns the loss computed by the legacy TimeGAN functions.
This keeps the baseline formula and floating-point expression order intact.
The other arms are mechanistic ablations of the existing objective; they do
not introduce new losses or alter model architecture.
"""

from __future__ import annotations

from typing import Mapping

from torch import Tensor


ARM_DESCRIPTIONS = {
    "A": "Original TimeGAN joint objective.",
    "B": "Remove both Generator-side adversarial terms; retain the full Discriminator objective.",
    "C": "Remove the raw-latent adversarial path from Generator and Discriminator; retain Discriminator real-positive and supervised-latent paths.",
    "D": "Remove mean matching only.",
    "E": "Remove standard-deviation matching only.",
    "F": "Remove both joint supervised terms; retain Supervisor pretraining.",
}

ARMS = tuple(ARM_DESCRIPTIONS)


def validate_arm(arm: str) -> str:
    if not isinstance(arm, str) or arm not in ARM_DESCRIPTIONS:
        raise ValueError(f"joint_objective_arm must be one of {ARMS}; got {arm!r}.")
    return arm


def _require(components: Mapping[str, Tensor], *names: str) -> None:
    missing = [name for name in names if name not in components]
    if missing:
        raise ValueError(f"Objective diagnostics are missing components: {missing}.")
    for name in names:
        value = components[name]
        if not isinstance(value, Tensor) or value.ndim != 0:
            raise TypeError(f"Objective component {name!r} must be a scalar tensor.")


def weighted_generator_components(components: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Return existing Generator terms at their original coefficients."""
    _require(
        components,
        "adversarial_supervised", "adversarial_raw", "supervised",
        "std_match", "mean_match", "moment_match",
    )
    return {
        "adversarial_supervised": components["adversarial_supervised"],
        "adversarial_raw": components["adversarial_raw"],
        "supervised": 100.0 * components["supervised"].sqrt(),
        "std_match": 100.0 * components["std_match"],
        "mean_match": 100.0 * components["mean_match"],
        "moment_match": 100.0 * components["moment_match"],
    }


def generator_objective_for_arm(
    arm: str,
    original_total: Tensor,
    components: Mapping[str, Tensor],
) -> Tensor:
    """Build the selected Generator objective; Arm A is an exact pass-through."""
    arm = validate_arm(arm)
    if arm == "A":
        return original_total

    terms = weighted_generator_components(components)
    if arm == "B":
        return 100.0 * components["supervised"].sqrt() + terms["moment_match"]
    if arm == "C":
        return terms["adversarial_supervised"] + 100.0 * components["supervised"].sqrt() + terms["moment_match"]
    if arm == "D":
        return (
            terms["adversarial_supervised"]
            + terms["adversarial_raw"]
            + 100.0 * components["supervised"].sqrt()
            + terms["std_match"]
        )
    if arm == "E":
        return (
            terms["adversarial_supervised"]
            + terms["adversarial_raw"]
            + 100.0 * components["supervised"].sqrt()
            + terms["mean_match"]
        )
    # F removes the joint Generator/Supervisor temporal term only here; the
    # paired Embedder/Recovery temporal term is omitted by its own helper.
    return (
        terms["adversarial_supervised"]
        + terms["adversarial_raw"]
        + terms["moment_match"]
    )


def active_generator_terms(arm: str, components: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Return individual weighted terms that form the selected G objective."""
    arm = validate_arm(arm)
    terms = weighted_generator_components(components)
    if arm == "B":
        return {"moment_match": terms["moment_match"], "supervised": terms["supervised"]}
    if arm == "C":
        return {
            "adversarial_supervised": terms["adversarial_supervised"],
            "moment_match": terms["moment_match"], "supervised": terms["supervised"],
        }
    if arm == "D":
        return {key: terms[key] for key in ("adversarial_supervised", "adversarial_raw", "supervised", "std_match")}
    if arm == "E":
        return {key: terms[key] for key in ("adversarial_supervised", "adversarial_raw", "supervised", "mean_match")}
    if arm == "F":
        return {key: terms[key] for key in ("adversarial_supervised", "adversarial_raw", "moment_match")}
    return terms


def discriminator_objective_for_arm(
    arm: str,
    original_total: Tensor,
    components: Mapping[str, Tensor],
) -> Tensor:
    """Mask only Arm C's raw-fake term; always retain the real-positive term."""
    arm = validate_arm(arm)
    if arm != "C":
        return original_total
    _require(components, "real", "fake_supervised", "fake_raw")
    # Deliberately retain the real-positive branch in every permitted arm.
    return components["real"] + components["fake_supervised"]


def active_discriminator_terms(arm: str, components: Mapping[str, Tensor]) -> dict[str, Tensor]:
    arm = validate_arm(arm)
    _require(components, "real", "fake_supervised", "fake_raw")
    if arm == "C":
        return {"real": components["real"], "fake_supervised": components["fake_supervised"]}
    return {
        "real": components["real"],
        "fake_supervised": components["fake_supervised"],
        "fake_raw": components["fake_raw"],
    }


def embedder_recovery_objective_for_arm(
    arm: str,
    reconstruction_term: Tensor,
    original_total: Tensor,
) -> Tensor:
    """Remove the E/R joint supervised term for Arm F, and nothing else."""
    arm = validate_arm(arm)
    return reconstruction_term if arm == "F" else original_total
