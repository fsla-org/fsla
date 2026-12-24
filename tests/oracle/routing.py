"""Canonical fp64 routing reference helpers."""

from __future__ import annotations

import torch

from fsla.routing.projection import RouterLayout
from fsla.routing.types import EntmaxActivation, RoutingActivation, SoftmaxActivation
from tests.oracle.entmax import entmax


def _activation_factors(logits: torch.Tensor, activation: RoutingActivation) -> torch.Tensor:
    if isinstance(activation, SoftmaxActivation):
        return torch.softmax(logits, dim=-1)
    if isinstance(activation, EntmaxActivation):
        return entmax(logits, activation.alpha)
    raise TypeError(f"activation must be a routing activation, got {activation!r}")


def routing_factor_levels(
    logits: torch.Tensor,
    layout: RouterLayout,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Solve reference semantic read/write factors from the projection's flat logits ``[S, T, packed_router_width]``:
    ``[S, T, width_l]`` a write level and ``[S * G, T, width_l]`` a read level, read term ``g`` at rows ``s * G + g``,
    a tied entry its write level's."""
    if type(layout) is not RouterLayout:
        raise TypeError(f"layout must be a RouterLayout, got {type(layout).__name__}")
    if logits.ndim != 3 or logits.shape[-1] != layout.packed_router_width:
        raise ValueError(
            "routing logits must be [S, T, packed_router_width] with packed_router_width="
            f"{layout.packed_router_width}, got {tuple(logits.shape)}")

    reads, writes = [], []

    for index in range(layout.D):
        write_factor = _activation_factors(
            logits[..., layout.write_columns(index)], layout.topology.write[index])
        terms = []
        for g, entries in enumerate(layout.terms):
            columns = layout.read_columns(g, index)
            terms.append(write_factor if columns is None
                         else _activation_factors(logits[..., columns], entries[index]))
        reads.append(terms[0] if len(terms) == 1 else torch.stack(terms, dim=1).flatten(0, 1))
        writes.append(write_factor)

    return tuple(reads), tuple(writes)


__all__ = ["routing_factor_levels"]
