# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S PLANNING LAUNCH, its Python face (docs/specs/kernels/planning-launch.md).

:func:`plan_carry` runs the planning launch over a call: the plan and the per-level range words the carry reads, into one
uint8 workspace. The carry launches dependent on it (programmatic dependent launch) and reads both
(:func:`fsla.ops.carry.carry`).

THE KERNEL IS NOT BUILT: it has no implementation for the built architectures' family, and :func:`plan_carry` refuses every
call by name (:class:`fsla.ops._ext.KernelNotBuilt`). :func:`present_masks` is the call's masks as the launch takes them.
"""
from __future__ import annotations

import torch

from fsla.ops._ext import device_index, extension, not_built
from fsla.routing.masks import Masks

__all__ = ["plan_carry", "plan_workspace", "present_masks"]

#: a density's levels at most (`plan::kCarryMaxLevels`): a (row, level)'s slot is `row * LEVELS + level`, read head `g`'s row
#: `g`, the write side's `G`
LEVELS = 4


def plan_carry(masks: Masks, density: torch.Tensor, widths, heads, tokens: int, dv: int,
               descriptor) -> torch.Tensor:
    """The workspace the planning launch wrote for ``masks``, zeroed when made. ``widths`` are the digits of each of the
    call's levels; ``heads`` is ``(read batch-heads, write batch-heads)``, 1 to 8 read heads a write head; ``tokens`` the
    call's tokens a head; ``dv`` the arm's channel share. A present mask is int32 ``[B, H_w, ceil(tokens / 32), width]``, one a
    (head, level); ``density`` is ``[1 + G, D]``. ``descriptor`` is the call's (:class:`fsla.ops.descriptor.Descriptor`, the
    prefill's), whose arm the planning launch's matcher picks."""
    not_built("carry_plan")


def present_masks(masks: Masks) -> tuple[list[torch.Tensor], list[int], list[int]]:
    """``(tensors, slots, masked)``: the present (head, level) masks, each one's slot (``row * LEVELS + level``, read head
    ``g``'s row ``g``, the write side's ``G``) and each side's masked levels as bits (the read side's the OR of its heads'), as
    the planning launch takes them."""
    present = [(row * LEVELS + level, masks.entry(row, level))
               for row in range(masks.G + 1) for level in range(len(masks.write)) if masks.entry(row, level) is not None]
    rows = [
        sum(1 << level for level in range(len(masks.write)) if masks.entry(row, level) is not None)
        for row in range(masks.G + 1)
    ]
    read = 0
    for bits in rows[:-1]:
        read |= bits
    return [mask for _, mask in present], [slot for slot, _ in present], [read, rows[-1]]


def plan_workspace(widths, masked, heads, tokens: int, device) -> torch.Tensor:
    """The planning launch's workspace for a call's shape: uint8, ``carry_plan_bytes`` long on ``device``, zeroed (the record's
    flag words are zero before a call, and every call leaves them so)."""
    device = torch.device(device)
    size = int(
        extension().carry_plan_bytes(
            [int(w) for w in widths], [int(m) for m in masked], [int(h) for h in heads], int(tokens), device_index(device)
        )
    )
    return torch.zeros(size, dtype=torch.uint8, device=device)

