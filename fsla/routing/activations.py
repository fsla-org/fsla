# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The activation registry: one table, and every rule reads it.

The producer looks up activation properties by tag. Static mask choices use `exact_zeros`.
A tied read uses the matching write activation. Two independent solves can both have exact zeros.
Unknown tags fail at declaration time.

**The columns.**

| column | question it answers | who reads it |
|---|---|---|
| `exact_zeros` | does it produce exact structural zeros, not merely small values? | `RouterLayout.mask_rows` (which
prefill (head, level)s get a mask), the read mask allocation (`fsla.routing.projection.RouterLayout`) |
| `nonnegative` | is every output entry `>= 0`? | `fsla.routing.producer.Routing`, which requires nonnegative
activations for normalized readout (docs/specs/interface/routing.md) |
| `simplex` | does the activation always sum to one? | The default for a term's gain, after resolving tied levels |

The op is agnostic to activations: it eats tensors and masks and cannot tell what produced them, so no
activation reaches it and none is refused by it. What a producer supports is the producer's own registry
(`fsla.ops.produce`, `fsla.routing.producer`), and a layer's configuration selects one. **Extending the registry** is
one row plus one constructor, and it is a MINOR version bump.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any

__all__ = [
    "ACTIVATION_REGISTRY",
    "ActivationProperties",
    "ActivationTag",
    "UnknownActivation",
    "properties_for",
    "ratified_entmax_alphas",
]


class UnknownActivation(ValueError):
    """Raised at config construction for a tag with no registry row."""


@dataclass(frozen=True, slots=True)
class ActivationProperties:
    """One registry row. Booleans; no behaviour, so it stays serializable."""

    exact_zeros: bool
    nonnegative: bool
    simplex: bool


#: `(family, parameter)`. The parameter is `None` for a family with no parameter,
#: so that every tag has the same arity and the table can be keyed uniformly.
ActivationTag = tuple[str, float | None]


#: THE TABLE. v0.1 has exactly two families and three tags. Every row is
#: nonnegative: a signed activation arrives with the unnormalized readout, together.
#:
#: * `softmax` -- dense: never exactly zero.
#: * `entmax` at `alpha = 1.5` and `alpha = 2` (the latter is sparsemax). Both produce
#:   EXACT structural zeros -- that exactness is the whole reason the production solve is
#:   an exact entmax and not an epsilon-floored approximation (sparsity comes from entmax,
#:   not from a floor).
ACTIVATION_REGISTRY: dict[ActivationTag, ActivationProperties] = {
    ("softmax", None): ActivationProperties(exact_zeros=False, nonnegative=True, simplex=True),
    ("entmax", 1.5): ActivationProperties(exact_zeros=True, nonnegative=True, simplex=True),
    ("entmax", 2.0): ActivationProperties(exact_zeros=True, nonnegative=True, simplex=True),
}

#: The column names, derived from the dataclass.
ACTIVATION_COLUMNS: tuple[str, ...] = tuple(ActivationProperties.__annotations__)


def properties_for(tag: ActivationTag, *, owner: str) -> ActivationProperties:
    """The row for `tag`, or a hard panic naming what would have to be added.

    `owner` is the config object being constructed, so that the panic says which
    configuration is unbuildable rather than merely that a lookup missed.
    """
    try:
        return ACTIVATION_REGISTRY[tag]
    except (KeyError, TypeError):
        raise UnknownActivation(
            f"{owner}: no ratified activation {tag!r}. The registry is CLOSED-WORLD "
            f"(fsla/routing/activations.py): known tags are "
            f"{sorted(ACTIVATION_REGISTRY, key=repr)}. A new variant needs a registry "
            "row -- at which point it participates in every validation rule "
            "immediately -- and adding one is a MINOR version bump. It does not get "
            "to run without one.") from None


def ratified_entmax_alphas() -> tuple[float, ...]:
    """The entmax `alpha` values with a row, READ OFF the registry.

    Exists so that `EntmaxActivation`'s validation is a registry lookup rather than a
    second list of alphas that has to be kept in step with the first one.
    """
    return tuple(sorted(
        parameter for family, parameter in ACTIVATION_REGISTRY
        if family == "entmax" and parameter is not None))


def validate_alpha(alpha: Any, *, owner: str) -> float:
    """A real scalar with an `entmax` row, or a panic. The ONLY alpha check."""
    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError(f"{owner}.alpha must be a real scalar, got {alpha!r}")
    alpha = float(alpha)
    properties_for(("entmax", alpha), owner=owner)
    return alpha
