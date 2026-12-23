# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Torch normalization for the joint numerator and mass planes."""
from __future__ import annotations

import torch

from fsla.ops.constants import READOUT_EPS


def model(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """Normalize head-major rows in fp32 and round once into token-major bf16."""
    rows = num * (den + READOUT_EPS).reciprocal().unsqueeze(-1)
    return rows.transpose(1, 2).to(dtype=torch.bfloat16, memory_format=torch.contiguous_format)
