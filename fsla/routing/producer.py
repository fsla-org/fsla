# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Declare one write product and the terms of one jointly normalized read per head."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache

import torch
import torch.nn as nn

from fsla.routing.projection import RouterLayout
from fsla.routing.types import ReadEntry, RoutingActivation, Tied, Topology, activation_properties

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

    topology: Topology
    write: RoutingTerm
    read: tuple[RoutingTerm, ...]
    gain_bias_init: float | None = None
    bias: bool = False

    def __post_init__(self) -> None:
        widths = self.topology
        if not isinstance(widths, tuple) or not all(type(w) is int for w in widths):
            raise TypeError(f"Routing.topology is the level widths, a tuple of ints, outermost first; got {widths!r}")
        if not isinstance(self.write, RoutingTerm):
            raise TypeError("Routing.write must be a RoutingTerm")
        if not isinstance(self.read, tuple) or not self.read or not all(isinstance(t, RoutingTerm) for t in self.read):
            raise TypeError("Routing.read must be a nonempty tuple of RoutingTerm objects")
        if type(self.bias) is not bool:
            raise TypeError(f"bias must be a bool, got {self.bias!r}")
        topology = Topology(widths=widths, write=self.write.levels, read=tuple(t.levels for t in self.read))
        for level, activation in enumerate(topology.write):
            _solved(activation, f"Routing.write.levels[{level}]")
        for g, entries in enumerate(topology.read):
            for level, entry in enumerate(entries):
                if type(entry) is not Tied:
                    _solved(entry, f"Routing.read[{g}].levels[{level}]")
        read = tuple(term._resolve(topology.read_activation(g, level) for level in range(topology.D))
                     for g, term in enumerate(self.read))
        object.__setattr__(self, "topology", topology)
        object.__setattr__(self, "write", self.write._resolve(topology.write))
        object.__setattr__(self, "read", read)

    @property
    def read_terms(self) -> int:
        """Number of terms in the single read of each head."""
        return self.topology.read_terms

    @property
    def widths(self) -> tuple[int, ...]:
        """One branch width per level, in level order."""
        return self.topology.widths

    def layout(self) -> RouterLayout:
        """The packed activation and gain spans for this declaration."""
        enabled = tuple(i for i, term in enumerate((self.write, *self.read)) if term.gain)
        return _layout(self.topology, enabled)

    @property
    def gain_columns(self) -> int:
        """Enabled columns in write then read-term order, with no gaps."""
        return self.layout().gain_columns

    def columns(self) -> int:
        """``route_W``'s columns a write head: every level's slots, then the enabled gains."""
        return self.layout().packed_router_width + self.gain_columns


@cache
def _layout(topology: Topology, enabled: tuple[int, ...]) -> RouterLayout:
    return RouterLayout(topology, enabled)


def _solved(activation, owner: str) -> None:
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
