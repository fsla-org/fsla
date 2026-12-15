# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""One final read per write head after carry and intra (docs/specs/kernels/intra.md#readout).

Each token has G terms per head. The planes flatten (w, g) as w * G + g. Scale the numerator
and mass of each term before summing, then divide once and store one bf16 vector per head.
"""
from __future__ import annotations

import torch

from fsla.ops._ext import not_built
from fsla.ops.constants import READOUT_EPS

__all__ = ["arms", "model", "readout", "term_factor"]


def readout(num: torch.Tensor, den: torch.Tensor, routes, y: torch.Tensor, descriptor) -> None:
    """Write bf16 ``[B, T, H_w, d_v]`` from the fp32 numerator and mass planes and the per-level scales.
    The input planes flatten (w, g) with g varying fastest. The prefill supplies all storage.
    """
    not_built("readout")


def model(num: torch.Tensor, den: torch.Tensor, routes) -> torch.Tensor:
    """Model the fp32 operations in level order, then term order, including the single bf16 store."""
    shape = (routes.batch, routes.tokens, routes.write_heads, routes.read_terms)
    factors = term_factor(routes).reshape(routes.batch, routes.term_planes, routes.tokens).transpose(1, 2)
    weights = factors.reshape(shape)
    scaled_num = num.reshape(*shape, num.shape[-1]) * weights.unsqueeze(-1)
    scaled_den = den.reshape(shape) * weights
    numerator, mass = scaled_num[..., 0, :], scaled_den[..., 0]
    for g in range(1, routes.read_terms):
        numerator = numerator + scaled_num[..., g, :]
        mass = mass + scaled_den[..., g]
    return (numerator * (mass + READOUT_EPS).reciprocal().unsqueeze(-1)).to(torch.bfloat16)


def term_factor(routes) -> torch.Tensor:
    """``[B H_w G, T]``: each token's read scales multiplied -- the per-token factor the kernels leave out of ``num`` and
    ``den``; the scales plane-major ``[B, H_w G, T]``, so a view of the product."""
    scales = routes.scales("read")
    r = scales[0]
    for scale in scales[1:]:
        r = r * scale
    return r.reshape(routes.batch * routes.term_planes, routes.tokens)


def arms() -> list[list[int]]:
    """The arms this binary carries, the family's rows ``(levels)``: none, its kernel is not built."""
    return []
