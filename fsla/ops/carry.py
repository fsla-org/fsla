# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY, as a caller reaches it (docs/specs/kernels/carry.md): every pair whose write
fell in a strictly earlier window than its read, from the state the call enters with -- the inter term of the prefill's
composition (:mod:`fsla.ops.prefill`).

:func:`carry` hands the kernel the caller's values at their own width ``d_v`` (docs/specs/interface/two-contracts.md): the
kernel reads them and adds into ``num`` at stride ``d_v``. Its sums are fp32 (ruled 2026-11-30). A state handed in
(``state_in``) is the box each CTA loads at entry, one handed out (``state_out``, the same plane for an update in place) the
box each stores at exit: planes of the dense state's page format in its leaf order (:mod:`fsla._state`); a call with neither
runs from a zero state and stores none.

The Blackwell entry binds the planning launch and its dependent carry to the same masks and workspace.

Symbols, each at first use: ``B`` batch, ``T`` tokens, ``H`` query heads, ``H_w`` write heads, ``d_v`` value channels.
"""
from __future__ import annotations

from functools import partial

import torch

from fsla.ops._ext import call_passes, extension
from fsla.ops.carry_plan import plan_carry, plan_workspace, present_masks

__all__ = ["carry", "sm_clock_ghz"]


def carry(routes, values, masks, density, descriptor, state_in=None, state_out=None,
          workspace=None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(num, den)``: fp32 ``[B, T, H, d_v]`` and ``[B, T, H]``, the inter term's sums over each token's reader factor
    ``r`` (:func:`fsla.ops.readout.readout` applies it), from ``state_in`` or a zero state. ``routes`` is the
    bundle's :class:`~fsla.routing.factors.RouteFactors` (a level's rows tile-major, its scales head-major), ``values``
    v_proj's raw bf16 ``[B, T, H_w, d_v]``, ``masks`` and ``density`` the prefill's (``fsla.masks_and_density``: a mask
    a (head, level), the density ``[1 + G, D]``); ``state_in`` and ``state_out`` the state's planes ``[B H_w, N / 16,
    page bytes]`` uint8 or None. ``workspace`` is the planning launch's, zeroed; None makes one. ``descriptor`` is the
    call's (:class:`fsla.ops.descriptor.Descriptor`, the prefill's), whose arm the carry's matcher picks."""
    num, den = output_planes(routes, values)
    launch = bind_carry(routes, values, masks, density, descriptor, num, den, state_in, state_out, workspace)
    launch()
    return num, den


def output_planes(routes, values):
    """Allocate the two additive outputs in the caller's layout."""
    shape = routes.batch, routes.tokens, routes.heads
    num = torch.zeros((*shape, values.shape[-1]), device=values.device, dtype=torch.float32)
    den = torch.zeros(shape, device=values.device, dtype=torch.float32)
    return num, den


def bind_carry(routes, values, masks, density, descriptor, num, den, state_in, state_out,
               workspace=None, *, plan_descriptor=None):
    """Bind stable operands. A separate planner descriptor requests an isolated carry measurement.

    The ordinary call runs both launches in one extension call. A kernel measurement prepares its
    workspace here, once, using an unstamped planner even if the measured carry is stamped.
    """
    widths = routes.aligned_topology.widths
    if len(masks.write) != len(widths) or any(len(row) != len(widths) for row in masks.read):
        raise ValueError("carry requires one mask entry per level and head")
    if routes.group != masks.G:
        raise ValueError("carry mask group disagrees with the read and write heads")
    planes, slots, masked = present_masks(masks)
    heads = routes.batch * routes.heads, routes.batch * routes.write_heads
    if plan_descriptor is not None:
        workspace = plan_carry(masks, density, widths, heads, routes.tokens, int(values.shape[-1]),
                               plan_descriptor, workspace=workspace)
    elif workspace is None:
        workspace = plan_workspace(widths, masked, heads, routes.tokens, values.device)
    read = [block.data for block in routes.read]
    write = [block.data for block in routes.write]
    scales = list(routes.scales("write"))
    launch = partial(extension().carry, num, den, workspace, density, planes, slots, read, write, scales,
                     values, state_in, state_out, list(descriptor.words), plan_descriptor is not None)
    if plan_descriptor is not None:
        return launch

    def run():
        for _ in call_passes(descriptor):
            launch()

    return run


def sm_clock_ghz() -> float | None:
    """The SM's effective clock under load, read off the device beside a measurement; None from a binary without the
    probe."""
    fn = getattr(extension(), "sm_clock_ghz", None)
    return None if fn is None else float(fn())
