# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Activation declarations and sharing markers for the FSLA producer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeAlias

from fsla.routing.activations import (
    ActivationProperties,
    ActivationTag,
    properties_for,
    validate_alpha,
)


def activation_properties(activation: Any, *, owner: str = "activation") -> ActivationProperties:
    """The registry row for any activation object, by its `tag`.

    The ONE way any rule in this module reads an activation's properties. Nothing
    reads a property off the activation object itself, because then an object could
    disagree with the table and the table would stop being the source of truth.
    """
    tag = getattr(activation, "tag", None)
    if tag is None:
        raise TypeError(
            f"{owner} must be a routing activation carrying a registry `tag`, got {activation!r}")
    return properties_for(tag, owner=owner)


@dataclass(frozen=True, slots=True)
class SoftmaxActivation:
    """The dense routing activation. A plain tagged constructor.

    Carries NO property metadata -- properties come from
    `fsla.routing.activations.ACTIVATION_REGISTRY`, keyed on :attr:`tag`. Metadata a
    caller could supply is metadata a caller could supply wrong, and a validator
    reading it would be checking a claim instead of a fact.
    """

    @property
    def tag(self) -> ActivationTag:
        return ("softmax", None)

    @property
    def properties(self) -> ActivationProperties:
        return properties_for(self.tag, owner="SoftmaxActivation")

    @property
    def can_zero(self) -> bool:
        """The `exact_zeros` column, under the name the rest of the tree uses."""
        return self.properties.exact_zeros


@dataclass(frozen=True, slots=True)
class EntmaxActivation:
    """An exact entmax routing activation, at a registry-ratified `alpha`.

    `alpha` is validated by REGISTRY LOOKUP (`("entmax", alpha)`), so the set of
    admissible alphas is the set of rows and there is no second list to keep in step.
    """

    alpha: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "alpha", validate_alpha(self.alpha, owner="EntmaxActivation"))

    @property
    def tag(self) -> ActivationTag:
        return ("entmax", self.alpha)

    @property
    def properties(self) -> ActivationProperties:
        return properties_for(self.tag, owner="EntmaxActivation")

    @property
    def can_zero(self) -> bool:
        return self.properties.exact_zeros


def entmax(alpha: float = 1.5) -> EntmaxActivation:
    """User-facing constructor. `entmax(2)` is sparsemax."""
    return EntmaxActivation(alpha)


def softmax() -> SoftmaxActivation:
    """User-facing constructor for the dense activation."""
    return SoftmaxActivation()


#: The activations the shipped producer solves (`fsla.routing.composition`).
RoutingActivation: TypeAlias = SoftmaxActivation | EntmaxActivation

# ``Activation`` is the spec-facing alias for this union. Same type.
Activation: TypeAlias = RoutingActivation


@dataclass(frozen=True, slots=True)
class Tied:
    """THE TIED MARKER, a read entry's position-held statement that this read term's level IS the write side's on that
    level: the same rows, one solve, no read logits of its own. It is a marker and not an activation -- it has no
    registry row; a rule asking about the cell reads the write side's activation on that level."""


def tied() -> Tied:
    """User-facing constructor of the tied marker (:class:`Tied`)."""
    return Tied()


#: One entry of a read term's tuple.
ReadEntry: TypeAlias = SoftmaxActivation | EntmaxActivation | Tied


def _checked_activation(activation, *, owner: str) -> None:
    """A registry row, and the row nonnegative: v1's routing is nonnegative and its readout normalized."""
    if not activation_properties(activation, owner=owner).nonnegative:
        raise ValueError(f"{owner}: {activation!r}'s registry row is not nonnegative, and every routing activation is "
                         "(the readout is normalized; signed weights arrive with the unnormalized readout, together)")
