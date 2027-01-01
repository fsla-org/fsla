# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Window-aligned prefill consistency. See docs/guides/testing.md#segmented-prefill."""

from __future__ import annotations

import torch

from tests.oracle import reference
from tests.oracle.cells import state_quantum
from tests.oracle.tolerances import U_BF16, readout_share


def _image_interval(snapshot: torch.Tensor, reloaded: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """An exported prefix bounds its live accumulator. A reloaded prefix is exact before publication."""
    center = snapshot.double()
    radius = 0.0 if reloaded else 2.0 * state_quantum(center)
    return (center - radius).bfloat16().double(), (center + radius).bfloat16().double()


def publication_error(whole: torch.Tensor, split: torch.Tensor, *, reloaded: bool,
                      read: tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
    """Bound the change of the numerator and mass at this window's read, before division by reference mass plus eps."""
    low, high = _image_interval(whole, False)
    other_low, other_high = _image_interval(split, reloaded)
    gap = torch.maximum(high - other_low, other_high - low)
    heads = whole.shape[1]
    terms = read[0].shape[2] // heads
    weights = reference.leaf_product(read, tuple(level.shape[-1] for level in read))
    joint = weights.unflatten(2, (heads, terms)).sum(dim=3)
    change = torch.einsum("bthn,bhnc->bthc", joint, gap)
    share = readout_share(terms)
    magnitude = output.double().abs() / (1 - U_BF16)
    return (change[..., :-1] + magnitude * change[..., -1:]) * ((1 + share) / (1 - share))
