# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""FP64 activation pullbacks at supplied values, including the fused producer's saved rows.

At unrounded values the closed forms are checked against independent autograd. At saved
values the producer uses U8 digits and ungained maxima. Sparse support comes from the
solver even where a stored digit rounds to zero.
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


def fp32_gamma(steps: int, unit: float = 2.0 ** -24) -> float:
    """Bound a product of rounded operations along a path of the reduction."""
    error = steps * unit
    return error / (1 - error)


def producer_bias_error(logits, activation_error, *, tiles, initial=0.0):
    """Propagate FP32 activation and bias reduction error to the destination."""
    magnitude = (logits.abs() + activation_error).sum((0, 1))
    reduction = fp32_gamma(64 + tiles + 4) * (magnitude + abs(initial))
    return activation_error.sum((0, 1)) + torch.where(magnitude != 0, reduction, 0.0)


def saved_vjp(made: Produced, routing: Routing, dx_read, dx_write, *, with_error=False, input_error=None):
    """Return [B,T,H,columns] logit cotangents, including gain columns, in packed projection order.

    The two inputs are cotangents on weighted floating levels [B,T,H·G or H,width].
    T includes any padded tail. Logical digit widths exclude each plane's padding.
    """
    if made.gain is None or made.maxima is None:
        raise ValueError("saved_vjp requires producer gains and ungained maxima")
    routes, layout = made.routes, routing.layout()
    B, T, H, G = routes.batch, routes.tokens, routes.write_heads, layout.read_terms
    out = torch.zeros((B, T, H, routing.columns()), dtype=torch.float64, device=routes.device)
    error = torch.zeros_like(out) if with_error else None
    for i, sides, span, activation in _solves(layout):
        owner, width = sides[0], layout.widths[i]
        # The owner supplies one set of bytes. A tied ungained use can supply its scale.
        if owner == 0:
            digits = routes.write[i].data
        else:
            digits = routes.read[i].data[:, owner - 1::G]
        if i == 0 and owner in layout.maximum_sides:
            maximum = made.maxima[:, :, layout.maximum_sides.index(owner)]
        else:
            plain = owner if i else next(side for side in sides if layout.gain_offsets[side] is None)
            maximum = routes.write[i].scale if plain == 0 else routes.read[i].scale[:, plain - 1::G]
        units = digits[:, :, :T, :width].transpose(1, 2).double() / 255
        p = units * maximum.transpose(1, 2).double().unsqueeze(-1)
        support = None
        if isinstance(activation, EntmaxActivation):
            row = G if owner == 0 else owner - 1
            support = made.masks.bits(row, i, T)[..., :width]
        sparsemax = isinstance(activation, EntmaxActivation) and activation.alpha == 2
        if support is None:
            mass = units.sum(-1, keepdim=True)
            probabilities = units / torch.where(mass > 0, mass, 1.0)
            active = units != 0
        else:
            probabilities = p
            active = support if sparsemax else (units != 0) & support
        dp = torch.zeros_like(p)
        uses = torch.zeros_like(p) if with_error else None
        incoming = torch.zeros_like(p) if input_error is not None else None
        tree = (width - 1).bit_length()
        for side in sides:
            raw = (dx_write[i] if side == 0 else dx_read[i][:, :, side - 1::G])[..., :width].double()
            da = torch.where(active, raw, 0.0)
            slot = layout.gain_offsets[side] if i == 0 else None
            gain = 1 if slot is None else made.gain[:, :, slot].transpose(1, 2).double().unsqueeze(-1)
            use = da * gain
            dp += use
            if with_error:
                uses += use.abs()
                if input_error is not None:
                    dr, dw = input_error
                    delta = (dw[i] if side == 0 else dr[i][:, :, side - 1::G])[..., :width]
                    delta = torch.where(active, delta, 0.0)
                    incoming += delta * gain
            if slot is not None:
                column = layout.packed_router_width + slot
                derivative = -torch.expm1(-gain.squeeze(-1))
                products = da * p
                out[..., column] = products.sum(-1) * derivative
                if with_error:
                    # Three roundoffs for U8 expansion, one product, the dot tree,
                    # up to three unit roundoffs for expm1f, and the final multiply.
                    carry = (delta * p).sum(-1) if input_error is not None else 0
                    error[..., column] = (carry + fp32_gamma(8 + tree) * (products.abs().sum(-1) + carry)) * derivative
        out[..., span] = activation_vjp(probabilities, dp, activation, support=support)
        if with_error:
            # Charge the unit conversion and weighted-mean division for softmax,
            # or the U8 expansion and approximate square root for entmax 1.5.
            # Sparsemax's unit weights come directly from the support bits.
            coefficient = 0 if sparsemax else 2 if support is None else 4
            weight = (support.double() if sparsemax else
                      torch.where(support, p.sqrt(), 0.0) if support is not None else units)
            total = weight.sum(-1, keepdim=True)
            denominator = torch.where(total > 0, total, 1.0)
            dot = (weight * uses).sum(-1, keepdim=True) / denominator
            steps = len(sides) + 2 * coefficient + 2 * tree + 3
            upstream = 0
            if incoming is not None:
                upstream = incoming + (weight * incoming).sum(-1, keepdim=True) / denominator
            outside = probabilities if support is None else weight
            normalization = coefficient + tree + 2 if support is None else coefficient
            error[..., span] = outside * (upstream + fp32_gamma(steps + normalization + 3) * (uses + dot + upstream))
    return (out, error) if with_error else out
