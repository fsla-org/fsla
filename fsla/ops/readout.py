# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""One final read per write head after carry and intra (docs/specs/kernels/intra.md#readout).

The planes already contain the joint numerator and mass. Normalize once per write head.
"""
from __future__ import annotations

import torch

from fsla.ops._ext import not_built
from fsla.ops.constants import READOUT_EPS

__all__ = ["arms", "model", "readout"]


def readout(num: torch.Tensor, den: torch.Tensor, y: torch.Tensor, descriptor) -> None:
    """Write bf16 [B, T, H_w, d_v] from fp32 [B, H_w, T, d_v] and [B, H_w, T]."""
    not_built("readout")


def model(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """Normalize head-major rows in fp32 and round once into token-major bf16."""
    rows = num * (den + READOUT_EPS).reciprocal().unsqueeze(-1)
    return rows.transpose(1, 2).to(dtype=torch.bfloat16, memory_format=torch.contiguous_format)


def arms() -> list[list[int]]:
    """The arms this binary carries, the family's rows ``(levels)``: none, its kernel is not built."""
    return []
