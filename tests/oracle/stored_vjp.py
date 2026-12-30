# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""FP64 activation pullbacks at supplied values, including the fused producer's saved rows.

At unrounded values the closed forms are checked against independent autograd. At saved
values the producer uses U8 high bytes, signed low bytes and ungained maxima. Sparse
support comes from the solver even where both stored bytes round to zero.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fsla.routing.projection import RouterLayout
from fsla.routing.types import EntmaxActivation, SoftmaxActivation

if TYPE_CHECKING:
    from fsla.ops.produce import Produced
    from fsla.routing.producer import Routing


def activation_vjp(stored, cotangent, activation, *, support=None) -> torch.Tensor:
    """Apply the softmax or alpha-entmax Jacobian. Unrounded test values can supply their own support."""
    p, dp = stored.double(), cotangent.double()
    if isinstance(activation, SoftmaxActivation):
        return p * (dp - (p * dp).sum(dim=-1, keepdim=True))
    assert isinstance(activation, EntmaxActivation)
    # Peters, Niculae and Martins (2019), Prop. 2. Sparsemax needs the exact active count.
    active = p > 0 if support is None else support
    s = active.double() if activation.alpha == 2 else torch.where(active, p.sqrt(), torch.zeros_like(p))
    total = s.sum(dim=-1, keepdim=True)
    return s * (dp - (s * dp).sum(dim=-1, keepdim=True) / torch.where(total > 0, total, torch.ones_like(total)))


def _solves(layout):
    """One span per solve. The write owns side zero and each read term g owns side g + 1."""
    for i in range(layout.D):
        yield i, (0, *(g + 1 for g in layout.tied_terms(i))), layout.write_columns(i), layout.write[i]
        for g, entries in enumerate(layout.terms):
            span = layout.read_columns(g, i)
            if span is not None:
                yield i, (g + 1,), span, entries[i]


def gradient_from_stored(layout: RouterLayout, reads, writes, read_cotangents, write_cotangents):
    """Check ungained activations from the torch composition, with each tensor [S or S·G,T,width]."""
    S, T, G = writes[0].shape[0], writes[0].shape[1], layout.read_terms
    d_logits = torch.zeros((S, T, layout.packed_router_width), dtype=torch.float64, device=writes[0].device)
    covered = []
    for i, sides, span, activation in _solves(layout):
        owner = sides[0]
        row = writes[i] if owner == 0 else reads[i][owner - 1::G]
        dp = sum(write_cotangents[i].double() if side == 0 else read_cotangents[i][side - 1::G].double()
                 for side in sides)
        d_logits[..., span] = activation_vjp(row, dp, activation)
        covered.append(span)
    return d_logits, covered


def saved_vjp(made: Produced, routing: Routing, dx_read, dx_write) -> torch.Tensor:
    """Return [B,T,H,columns] logit cotangents, including gain columns, in packed projection order.

    The two inputs are cotangents on weighted floating levels [B,T,H·G or H,width].
    T includes any padded tail. Logical digit widths exclude each plane's padding.
    """
    if made.lo is None or made.gain is None or made.maxima is None:
        raise ValueError("saved_vjp requires producer residuals, gains and ungained maxima")
    routes, layout = made.routes, routing.layout()
    B, T, H, G = routes.batch, routes.tokens, routes.write_heads, layout.read_terms
    out = torch.zeros((B, T, H, routing.columns()), dtype=torch.float64, device=routes.device)
    read_lo, write_lo = made.lo
    for i, sides, span, activation in _solves(layout):
        owner, width = sides[0], layout.widths[i]
        # The owner supplies one set of bytes. A tied ungained use can supply its scale.
        if owner == 0:
            hi, lo = routes.write[i].data, write_lo[i]
        else:
            hi, lo = routes.read[i].data[:, owner - 1::G], read_lo[i][:, owner - 1::G]
        if i == 0 and owner in layout.maximum_sides:
            maximum = made.maxima[:, :, layout.maximum_sides.index(owner)]
        else:
            plain = owner if i else next(side for side in sides if layout.gain_offsets[side] is None)
            maximum = routes.write[i].scale if plain == 0 else routes.read[i].scale[:, plain - 1::G]
        units = hi[:, :, :T, :width].double() + lo[:, :, :T, :width].view(torch.int8).double() / 254
        p = (units * maximum.double().unsqueeze(-1) / 255).transpose(1, 2)
        dp = torch.zeros_like(p)
        for side in sides:
            da = (dx_write[i] if side == 0 else dx_read[i][:, :, side - 1::G])[..., :width].double()
            slot = layout.gain_offsets[side] if i == 0 else None
            if slot is None:
                dp += da
            else:
                gain = made.gain[:, :, slot].transpose(1, 2).double()
                dp += da * gain.unsqueeze(-1)
                out[..., layout.packed_router_width + slot] = (da * p).sum(-1) * -torch.expm1(-gain)
        support = None
        if isinstance(activation, EntmaxActivation):
            row = G if owner == 0 else owner - 1
            support = made.masks.bits(row, i, T)[..., :width]
        out[..., span] = activation_vjp(p, dp, activation, support=support)
    return out
