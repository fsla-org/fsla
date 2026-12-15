# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S PLANNING LAUNCH, its Python face (docs/specs/kernels/planning-launch.md).

:func:`plan_carry` runs the planning launch over a call: the plan and the per-level range words the carry reads, into one
uint8 workspace. The carry launches dependent on it (programmatic dependent launch) and reads both
(:func:`fsla.ops.carry.carry`).

THE KERNEL IS NOT BUILT: it has no implementation for the built architectures' family, and :func:`plan_carry` refuses every
call by name (:class:`fsla.ops._ext.KernelNotBuilt`), and so does :func:`plan_workspace`, the launch's workspace.
:func:`present_masks` is the call's masks as the launch takes them.
"""
from __future__ import annotations

import torch

from fsla.ops._ext import not_built
from fsla.routing.masks import Masks

__all__ = ["plan_carry", "plan_workspace", "present_masks"]

#: a density's levels at most (`plan::kCarryMaxLevels`): a (row, level)'s slot is `row * LEVELS + level`, read term `g`'s row
#: `g`, the write side's `G`
LEVELS = 4


def plan_carry(masks: Masks, density: torch.Tensor, widths, heads, tokens: int, dv: int,
               descriptor) -> torch.Tensor:
    """The workspace the planning launch wrote for ``masks``, zeroed when made. ``widths`` are the digits of each of the
    call's levels; ``heads`` is ``(batch terms, write batch-heads)``, 1 to 8 read terms a write head; ``tokens`` the
    call's tokens a head; ``dv`` the arm's channel share. A present mask is int32 ``[B, H_w, ceil(tokens / 32), width]``, one a
    (head, level); ``density`` is ``[1 + G, D]``. ``descriptor`` is the call's (:class:`fsla.ops.descriptor.Descriptor`, the
    prefill's), whose arm the planning launch's matcher picks."""
    not_built("carry_plan")


def present_masks(masks: Masks) -> tuple[list[torch.Tensor], list[int], list[int]]:
    """``(tensors, slots, masked)``: the present (head, level) masks, each one's slot (``row * LEVELS + level``, read term
    ``g``'s row ``g``, the write side's ``G``) and each side's masked levels as bits (the read side's the OR of its terms'), as
    the planning launch takes them."""
    present = [(row * LEVELS + level, masks.entry(row, level))
               for row in range(masks.read_terms + 1) for level in range(len(masks.write))
               if masks.entry(row, level) is not None]
    rows = [
        sum(1 << level for level in range(len(masks.write)) if masks.entry(row, level) is not None)
        for row in range(masks.read_terms + 1)
    ]
    read = 0
    for bits in rows[:-1]:
        read |= bits
    return [mask for _, mask in present], [slot for slot, _ in present], [read, rows[-1]]


def plan_workspace(widths, masked, heads, tokens: int, device) -> torch.Tensor:
    """The planning launch's workspace for a call's shape (``widths``, each side's ``masked`` levels and batch-``heads``, its
    ``tokens``) on ``device``: uint8, zeroed. Its layout is the planning launch's: refused by name, no implementation of it
    being built."""
    not_built("carry_plan")
