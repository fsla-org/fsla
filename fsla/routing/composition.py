# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Torch projection, differentiable routing and quantization for CPU and FP64 calls."""
from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as F
from einops import rearrange

from fsla.operands.factors import RouteFactors
from fsla.routing.producer import Routing
from fsla.routing.projection import ProducerWeights, RouterLayout, geometry, projection_dtype, router_logits
from fsla.routing.side_gain import softplus_side_gain
from fsla.routing.types import SoftmaxActivation


def _sorted_solve(z: torch.Tensor, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ``(values, support)`` for alpha=1.5/2.0 by the sorted closed form."""
    width = z.shape[-1]
    z = z - z.amax(dim=-1, keepdim=True)
    sorted_z, _ = torch.sort(z, dim=-1, descending=True)
    prefix = sorted_z.cumsum(dim=-1)
    k = torch.arange(1, width + 1, device=z.device, dtype=z.dtype)
    if alpha == 2.0:
        tau_candidates = (prefix - 1.0) / k
        candidate = sorted_z > tau_candidates
    else:
        prefix_sq = (sorted_z * sorted_z).cumsum(dim=-1)
        discriminant = prefix * prefix - k * (prefix_sq - 4.0)
        tau_candidates = (prefix - discriminant.clamp(min=0.0).sqrt()) / k
        candidate = (discriminant >= 0.0) & (sorted_z > tau_candidates)
    columns = torch.arange(width, device=z.device)
    chosen = torch.where(candidate, columns, torch.full_like(columns, -1)).amax(dim=-1, keepdim=True)
    tau = torch.gather(tau_candidates, -1, chosen.clamp(min=0))
    tau = torch.where(chosen >= 0, tau, torch.zeros_like(tau))
    support = z > tau
    base = ((alpha - 1.0) * (z - tau)).clamp(min=0.0)
    values = torch.where(support, base if alpha == 2.0 else base * base, torch.zeros_like(base))
    return values, support


class _SortedEntmaxFn(torch.autograd.Function):
    """Sorted exact solve with the analytic sparse fixed-alpha Jacobian-vector product."""

    @staticmethod
    def forward(ctx, z, alpha):
        values, support = _sorted_solve(z, float(alpha))
        s = torch.where(
            support, values.clamp(min=0.0).pow(2.0 - float(alpha)), torch.zeros_like(values))
        ctx.save_for_backward(s)
        ctx.mark_non_differentiable(support)
        return values, support

    @staticmethod
    def backward(ctx, dp, _support):
        (s,) = ctx.saved_tensors
        num = (s * dp).sum(dim=-1, keepdim=True)
        den = s.sum(dim=-1, keepdim=True)
        den = torch.where(den > 0, den, torch.ones_like(den))
        return s * (dp - num / den), None


def _solve(
    logits: torch.Tensor, layout: RouterLayout, support: dict[tuple[int, int], torch.Tensor] | None,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    def solve(side, level, columns, activation):
        z = logits[..., columns]
        if isinstance(activation, SoftmaxActivation):
            return torch.softmax(z, dim=-1)
        values, live = _SortedEntmaxFn.apply(z, activation.alpha)
        if support is not None:
            support[side, level] = live
        return values

    reads, writes = [], []
    for index in range(layout.D):
        write_factor = solve(0, index, layout.write_columns(index), layout.write[index])
        terms = []
        for g, entries in enumerate(layout.terms):
            columns = layout.read_columns(g, index)
            terms.append(write_factor if columns is None else solve(g + 1, index, columns, entries[index]))
        reads.append(_interleaved(terms))
        writes.append(write_factor)
    return tuple(reads), tuple(writes)


def _interleaved(terms: list[torch.Tensor]) -> torch.Tensor:
    """``G`` read terms' ``[S, T, w]`` as the read side's ``[S * G, T, w]``, term ``g`` at rows ``s * G + g``; one term
    is itself."""
    return terms[0] if len(terms) == 1 else torch.stack(terms, dim=1).flatten(0, 1)


def routing_levels(logits: torch.Tensor, layout: RouterLayout, *,
                   support: dict[tuple[int, int], torch.Tensor] | None = None):
    """Solve the packed logits in torch for CPU and FP64 calls."""
    if type(layout) is not RouterLayout:
        raise TypeError(f"layout must be a RouterLayout, got {type(layout).__name__}")
    if not isinstance(logits, torch.Tensor) or logits.ndim not in (3, 4) or logits.shape[-1] != layout.packed_router_width:
        raise ValueError(f"expected flat or token-major routing logits of width {layout.packed_router_width}")
    if logits.is_cuda and logits.dtype != torch.float64:
        raise TypeError("the CUDA torch composition requires float64 logits")
    if logits.ndim == 4:
        logits = logits.permute(0, 2, 1, 3).flatten(0, 1)
    return _solve(logits, layout, support)


def compose(x: torch.Tensor, routing: Routing, layout: RouterLayout, weights: ProducerWeights, *, decode: bool = False,
            support: dict[tuple[int, int], torch.Tensor] | None = None):
    """Produce the bundle, values and floating levels. Prefill collects each sparse solve's strict support."""
    B, T, _ = x.shape
    H_w, d_v = geometry(x, weights)
    logits, gain_logits = route_logits(x, routing, weights)
    read_bh, write_bh = routing_levels(logits, layout, support=support)

    read_levels = _public(read_bh, B=B, H=H_w * layout.read_terms)
    write_levels = _public(write_bh, B=B, H=H_w)
    routes = RouteFactors.from_levels(routing.topology, read_levels, write_levels, decode=decode)
    if gain_logits is not None:
        gains = softplus_side_gain(gain_logits, weights.gain_bias.to(gain_logits.dtype))
        write_column, *read_columns = layout.gain_offsets
        if write_column is not None:
            write, write_levels = _fold_gain(routes.write, write_levels, gains[..., write_column])
            routes = replace(routes, write=write)
        if any(col is not None for col in read_columns):
            one = gains.new_ones(B, T, H_w)
            factors = torch.stack([one if col is None else gains[..., col] for col in read_columns], dim=-1)
            read, read_levels = _fold_gain(routes.read, read_levels, factors.flatten(2))
            routes = replace(routes, read=read)

    #: `v` FLOWS bf16 into the format (docs/specs/interface/layer.md); the fp64 reference computes it in fp64
    v_dtype = torch.float64 if x.dtype == torch.float64 else torch.bfloat16
    v = F.linear(x.to(v_dtype), weights.v_W.to(v_dtype))
    return routes, rearrange(v, "b l (h d) -> b l h d", d=d_v), read_levels, write_levels


def route_logits(x: torch.Tensor, routing: Routing, weights: ProducerWeights):
    """Compute packed routing logits and separate gain columns."""
    dtype = projection_dtype(x)
    layout = routing.layout()
    bias = weights.route_bias
    if bias is not None and dtype != torch.float64:
        # The packed rows are the write levels then each untied read level. Remove each
        # common offset in FP32 before conversion. Its derivative is immaterial to the
        # shift-invariant solve, so preserve the original bias gradient directly.
        widths = (*layout.widths, *(layout.widths[level] for g in range(layout.read_terms)
                                    for level in range(layout.D) if layout.read_columns(g, level) is not None))
        rows = bias.float().split(widths, dim=-1)
        bias = torch.cat([row - row.detach().amax(dim=-1, keepdim=True) for row in rows], dim=-1)
    return router_logits(
        x, weights.route_W, layout, route_bias=bias, projection_dtype=dtype,
        token_major=dtype is torch.bfloat16)


def _fold_gain(blocks, levels, gain):
    """Scale level zero after digit selection. Preserve the weighted floating source for the straight-through gradient."""
    first = blocks[0]
    weighted = levels[0] * gain.unsqueeze(-1)
    source = F.pad(weighted, (0, first.width - weighted.shape[-1])) if weighted.requires_grad else None
    scale = (first.scale * gain.detach().transpose(1, 2)).float().contiguous()
    block = replace(first, scale=scale, source=source)
    return (block, *blocks[1:]), (weighted, *levels[1:])


def _public(levels: tuple[torch.Tensor, ...], *, B: int, H: int) -> tuple[torch.Tensor, ...]:
    """Each level from the solve's ``[BH, T, width]`` to the public ``[B, T, H, width]`` (a permute of it)."""
    return tuple(level.reshape(B, H, -1, level.shape[-1]).permute(0, 2, 1, 3) for level in levels)
