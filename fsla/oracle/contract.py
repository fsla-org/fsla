# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The oracle's input contract: everything `naive_fsla` refuses, and why.

The oracle is read, not just run. It is the definition every Tier 1 gate is
anchored to, so `fsla/oracle/naive.py` reads like the mathematics and its shape and
domain checks -- none of them math, all of them a boundary -- live here, called
in one line. The domain is nonnegative, finite levels: no level need sum to 1
(docs/specs/interface/operands.md), and the op is defined on their products
(docs/specs/interface/operands.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from fsla.routing.types import Topology


@dataclass(frozen=True, slots=True)
class LeafMassDecay:
    """Complete-leaf write-conditioned decay dials.

    ``dials[l]`` has shape ``[H, width_l]`` with entries ``delta_l[d] in [0, 1)``.
    The upper bound is strict and load-bearing: it keeps
    ``rate_leaf[s] = prod_l delta_l[d_l(s)] < 1`` for every leaf ``s``, so
    ``keep = (1 - rate_leaf) ** c = 0`` is unreachable by construction.

    Only the FP64 reference uses this clock.
    """

    dials: tuple[torch.Tensor, ...]

    def __post_init__(self) -> None:
        dials = tuple(self.dials)
        if not dials:
            raise ValueError("LeafMassDecay.dials must be nonempty")
        heads = None
        for level, dial in enumerate(dials):
            if not isinstance(dial, torch.Tensor):
                raise TypeError(
                    f"LeafMassDecay.dials[{level}] must be a torch.Tensor, got {type(dial).__name__}")
            if dial.ndim != 2:
                raise ValueError(
                    f"LeafMassDecay.dials[{level}] must have shape [H, width_l], "
                    f"got {tuple(dial.shape)}")
            if heads is None:
                heads = dial.shape[0]
            elif dial.shape[0] != heads:
                raise ValueError("LeafMassDecay.dials must share one head count H across levels")
            if not torch.all((dial >= 0) & (dial < 1)):
                raise ValueError(
                    f"LeafMassDecay.dials[{level}] entries must satisfy the strict invariant "
                    "0 <= delta < 1 (upper bound strict; keeps rate_leaf < 1 so keep=0 is "
                    "unreachable by construction)")
        object.__setattr__(self, "dials", dials)

    def validate_against(self, topology: Topology) -> None:
        """Check level count and per-level width. The clock needs no property of the write side: it is each leaf's
        SHARE of the token's write, computed from the write rows themselves (docs/specs/interface/operands.md), so it prices
        survival per unit of deposited mass whatever magnitude a level carries."""
        widths = topology.widths
        if len(self.dials) != len(widths):
            raise ValueError(
                f"LeafMassDecay.dials must contain one tensor per level (D={len(widths)}), "
                f"got {len(self.dials)}")
        for level, (dial, width) in enumerate(zip(self.dials, widths)):
            if dial.shape[-1] != width:
                raise ValueError(
                    f"LeafMassDecay.dials[{level}] must have width {width} matching "
                    f"Topology.widths[{level}], got {dial.shape[-1]}")


def validate_levels(name: str, levels: tuple[torch.Tensor, ...]) -> None:
    """Each level is nonnegative and finite: the op is defined on the levels' products alone, and no level need sum to 1
    (docs/specs/interface/operands.md)."""
    for level, factors in enumerate(levels):
        if torch.any(factors < 0):
            raise ValueError(f"{name}[{level}] must be nonnegative")
        if not torch.isfinite(factors).all():
            raise ValueError(f"{name}[{level}] must be finite")


def validate_inputs(
    v: torch.Tensor,
    read_levels: tuple[torch.Tensor, ...],
    write_levels: tuple[torch.Tensor, ...],
    topology: Topology,
    decay: LeafMassDecay | None,
) -> tuple[int, int, int, int, int]:
    """Shapes and domains. Returns `(B, T, H, H_w, d_v)`: `H` the flat term count H_w times G, `H_w` the write
    heads (the write side's, the values' and the decay's), `H_w` dividing `H` into the topology's `read_terms`."""
    if v.ndim != 4:
        raise ValueError(f"v must have shape [B,T,H_w,d_v], got {tuple(v.shape)}")
    B, T, H_w, d_v = v.shape
    read_levels = tuple(read_levels)
    H = read_levels[0].shape[2] if read_levels and isinstance(read_levels[0], torch.Tensor) else H_w
    if H_w < 1 or H_w > H or H % H_w:
        raise ValueError(f"the write heads H_w={H_w} must divide the term planes H={H}")
    if H // H_w != topology.read_terms:
        raise ValueError(f"the term planes H={H} over the write heads H_w={H_w} are {H // H_w} read terms a head, but "
                         f"the topology declares read_terms={topology.read_terms}")
    widths = topology.widths
    for name, levels, heads in (("read_levels", read_levels, H), ("write_levels", write_levels, H_w)):
        levels = tuple(levels)
        if len(levels) != topology.D:
            raise ValueError(f"{name} must contain one tensor per level (D={topology.D}), got {len(levels)}")
        for level, (factors, width) in enumerate(zip(levels, widths)):
            if not isinstance(factors, torch.Tensor):
                raise TypeError(f"{name}[{level}] must be a torch.Tensor, got {type(factors).__name__}")
            if tuple(factors.shape) != (B, T, heads, width):
                raise ValueError(
                    f"{name}[{level}] must have shape [B,T,heads,width_l]=({B},{T},{heads},{width}), "
                    f"got {tuple(factors.shape)}"
                )
    if decay is not None:
        if not isinstance(decay, LeafMassDecay):
            raise TypeError(f"decay must be None or LeafMassDecay, got {type(decay).__name__}")
        decay.validate_against(topology)
        for level, dial in enumerate(decay.dials):
            if dial.shape[0] != H_w:
                raise ValueError(
                    f"decay.dials[{level}] head dim {dial.shape[0]} must match the write heads H_w={H_w}"
                )
    return B, T, H, H_w, d_v


def initial_cache(
    initial_state: torch.Tensor | None, *, B: int, H: int, N: int, d_v: int, device
) -> torch.Tensor:
    """The carried state a run starts from, `[B,H,N,d_v+1]` fp64 (the mass column), `H` the write heads."""
    expected = (B, H, N, d_v + 1)
    if initial_state is None:
        return torch.zeros(expected, device=device, dtype=torch.float64)
    if not isinstance(initial_state, torch.Tensor) or tuple(initial_state.shape) != expected:
        shape = getattr(initial_state, "shape", None)
        raise ValueError(f"initial_state must have shape {expected}, got {shape}")
    return initial_state.to(device=device, dtype=torch.float64)


__all__ = ["initial_cache", "validate_inputs", "validate_levels"]
