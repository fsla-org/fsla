# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""One final read per write head after carry and intra (docs/specs/kernels/intra.md#readout).

The planes already contain the joint numerator and mass. Normalize once per write head.
"""
from __future__ import annotations

from functools import partial

import torch

from fsla.ops._ext import call_passes, extension
from fsla.ops.constants import READOUT_EPS

__all__ = ["arms", "bind_readout", "readout"]


def readout(num: torch.Tensor, den: torch.Tensor, y: torch.Tensor, descriptor) -> None:
    """Write bf16 [B, T, H_w, d_v] from fp32 [B, H_w, T, d_v] and [B, H_w, T]."""
    call_passes(descriptor, bind_readout(num, den, y, descriptor))


def bind_readout(num: torch.Tensor, den: torch.Tensor, y: torch.Tensor, descriptor):
    """Bind the unstamped launch once. Its operands are the final joint planes even in a stamped prefill."""
    return partial(extension().readout, num, den, y, READOUT_EPS, list(descriptor.words))


def arms() -> list[list[int]]:
    """The arms this binary carries, one row per stamp level compiled for the readout."""
    return [list(row) for row in extension().fsla_readout_arms()]
