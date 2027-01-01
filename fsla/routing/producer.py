# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Declare one write product and the terms of one jointly normalized read per head."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

import torch
import torch.nn as nn

from fsla.routing.projection import RouterLayout
from fsla.routing.types import (
    EntmaxActivation,
    ReadEntry,
    RoutingActivation,
    SoftmaxActivation,
    Tied,
    _checked_activation,
    activation_properties,
)
from fsla.topology import Topology

__all__ = ["Routing", "RoutingTerm"]


@dataclass(frozen=True, slots=True)
class RoutingTerm:
    """One product of level activations and an optional learned magnitude.

    A missing gain flag is resolved by Routing after resolving tied levels. Its
    default is on exactly when every activation in the product is simplex.
    """

    levels: tuple[ReadEntry, ...]
    gain: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.levels, tuple):
            raise TypeError("RoutingTerm.levels must be a tuple of activations")
        if self.gain is not None and type(self.gain) is not bool:
            raise TypeError(f"gain must be a bool or None, got {self.gain!r}")

    def _resolve(self, activations) -> RoutingTerm:
        if self.gain is not None:
            return self
        return replace(self, gain=all(activation_properties(a).simplex for a in activations))


@dataclass(frozen=True)
class Routing:
    """A layer's topology, one write term, and a nonempty tuple of read terms.

    Widths are outermost first. A tied entry reuses the corresponding write
    activation before either gain. Each enabled gain has its own projection
    column and bias. Optional gain_bias_init gives their common initial value
    at zero logits. The bias flag controls only the activation columns.
    """

    widths: tuple[int, ...]
    write: RoutingTerm
    read: tuple[RoutingTerm, ...]
    gain_bias_init: float | None = None
    bias: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.widths, tuple):
            raise TypeError("Routing.widths must be a tuple of ints")
        depth = self.topology.D
        if not isinstance(self.write, RoutingTerm):
            raise TypeError("Routing.write must be a RoutingTerm")
        if not isinstance(self.read, tuple) or not self.read or not all(isinstance(t, RoutingTerm) for t in self.read):
            raise TypeError("Routing.read must be a nonempty tuple of RoutingTerm objects")
        if type(self.bias) is not bool:
            raise TypeError(f"bias must be a bool, got {self.bias!r}")
        write = self.write.levels
        if len(write) != depth:
            raise ValueError(f"one write activation per level at depth D={depth}")
        for level, activation in enumerate(write):
            _solved(activation, f"Routing.write.levels[{level}]")
        reads = []
        for g, term in enumerate(self.read):
            if len(term.levels) != depth:
                raise ValueError(f"one read activation per level at depth D={depth} for term {g}")
            for level, entry in enumerate(term.levels):
                if type(entry) is not Tied:
                    _solved(entry, f"Routing.read[{g}].levels[{level}]")
            reads.append(term._resolve(write[i] if type(a) is Tied else a for i, a in enumerate(term.levels)))
        object.__setattr__(self, "write", self.write._resolve(write))
        object.__setattr__(self, "read", tuple(reads))

    def to_dict(self) -> dict:
        """Return a JSON declaration with resolved gains and explicit ties."""
        def level(entry):
            if isinstance(entry, Tied):
                return {"type": "tied"}
            if isinstance(entry, EntmaxActivation):
                return {"type": "EntmaxActivation", "alpha": entry.alpha}
            return {"type": "SoftmaxActivation"}

        def term(value):
            return {"type": "RoutingTerm", "levels": [level(x) for x in value.levels], "gain": value.gain}

        return {
            "type": "Routing", "widths": list(self.widths), "write": term(self.write),
            "read": [term(t) for t in self.read], "gain_bias_init": self.gain_bias_init, "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, declaration: dict) -> Routing:
        """Build a routing from its JSON declaration using only routing constructors."""
        def level(value):
            match value:
                case {"type": "SoftmaxActivation"} if len(value) == 1:
                    return SoftmaxActivation()
                case {"type": "EntmaxActivation", "alpha": alpha} if len(value) == 2:
                    return EntmaxActivation(alpha)
                case {"type": "tied"} if len(value) == 1:
                    return Tied()
            raise ValueError(f"invalid routing level {value!r}")

        def term(value):
            match value:
                case {"type": "RoutingTerm", "levels": list(levels), **options}:
                    return RoutingTerm(tuple(level(x) for x in levels), **options)
            raise ValueError(f"invalid routing term {value!r}")

        match declaration:
            case {"type": "Routing", "widths": list(widths), "write": write, "read": list(read), **options}:
                return cls(tuple(widths), term(write), tuple(term(t) for t in read), **options)
        raise ValueError("expected a Routing declaration")

    @cached_property
    def topology(self) -> Topology:
        return Topology(self.widths)

    @property
    def read_terms(self) -> int:
        return len(self.read)

    @cached_property
    def _layout(self) -> RouterLayout:
        enabled = tuple(i for i, term in enumerate((self.write, *self.read)) if term.gain)
        return RouterLayout(self.topology, self.write.levels, tuple(t.levels for t in self.read), enabled)

    def layout(self) -> RouterLayout:
        """Projection geometry and static mask choices for the declared solves."""
        return self._layout

    @property
    def gain_columns(self) -> int:
        """Enabled columns in write then read-term order, with no gaps."""
        return self.layout().gain_columns

    def columns(self) -> int:
        """``route_W``'s columns a write head: every level's slots, then the enabled gains."""
        return self.layout().packed_router_width + self.gain_columns


def _solved(activation, owner: str) -> None:
    _checked_activation(activation, owner=owner)
    if not isinstance(activation, RoutingActivation):
        raise TypeError(f"{owner} is an activation the producer solves (softmax(), entmax(alpha)) or, on the read side, "
                        f"tied(); got {activation!r}")


def _init_packed_router(W: torch.Tensor) -> None:
    """Init ``[H, packed_router_width, hidden]`` like an ``nn.Linear(hidden, cols)``'s weight, a head's slice its own.

    ``kaiming_uniform_(a=sqrt(5))`` on ``[out, hidden]`` draws ``U(-1/sqrt(hidden), +1/sqrt(hidden))`` per element -- the bound
    does not depend on ``out`` -- so every level gets exactly the per-level fan-in
    semantics the projection GEMM has, one dot product over the full hidden dim per
    column.
    """
    H, cols, hidden = W.shape
    nn.init.kaiming_uniform_(W.view(H * cols, hidden), a=5 ** 0.5)
