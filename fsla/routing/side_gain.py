# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The projection's positive gain and the bias for a requested initial magnitude."""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["init_side_gain_bias", "softplus_side_gain"]


def softplus_side_gain(logit: torch.Tensor, bias: torch.Tensor | float = 0.0) -> torch.Tensor:
    """Each enabled term has an independent gain column."""
    return F.softplus(logit + bias)


def init_side_gain_bias(target_gain: float) -> float:
    """Invert ``softplus`` to place an all-zero-logit gain at ``target_gain``."""
    if target_gain <= 0:
        raise ValueError(f"target_gain must be > 0, got {target_gain}")
    import math

    return math.log(math.expm1(target_gain))
