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

Symbols, each at first use: ``B`` batch, ``T`` tokens, ``H`` term planes, ``H_w`` write heads, ``d_v`` value channels.
"""
from __future__ import annotations

from functools import partial

import torch

from fsla.ops._ext import KernelNotBuilt, call_passes, extension
from fsla.ops.carry_plan import plan_carry, plan_workspace, present_masks

__all__ = ["carry", "fold"]


def carry(routes, values, masks, density, descriptor, state_in=None, state_out=None,
          workspace=None, *, products=None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(num, den)``: fp32 ``[B, H_w, T, d_v]`` and ``[B, H_w, T]``, the weighted sums across terms
    from ``state_in`` or a zero state. ``products`` lets prefill share the prepared factors with intra.
    ``routes`` is the bundle's :class:`~fsla.routing.factors.RouteFactors` (a level's rows tile-major, its scales plane-major),
    ``values``
    v_proj's raw bf16 ``[B, T, H_w, d_v]``, ``masks`` and ``density`` the prefill's (``fsla.masks_and_density``: a mask
    a (head, level), the density ``[1 + G, D]``); ``state_in`` and ``state_out`` the state's planes ``[B H_w, N / 16,
    page bytes]`` uint8 or None. ``workspace`` is the planning launch's, zeroed; None makes one. ``descriptor`` is the
    call's (:class:`fsla.ops.descriptor.Descriptor`, the prefill's), whose arm the carry's matcher picks."""
    raise KernelNotBuilt("the carry's read phase is not built, so the carry returns no `num` and `den` and every call of "
                         "it is refused. Its fold runs alone as fsla.ops.carry.fold. The op's fp64 definition is "
                         "fsla.ops.naive.naive_fsla.")


def fold(  #: reserved: the states and the workspace are the oracle tier's and the tests', its callers until the read phase
        routes, values, masks, density, descriptor, state_in=None, state_out=None, workspace=None) -> None:
    """THE CARRY'S FOLD ALONE, for the kernel's own tests and measurements: the planning launch, then every window's writes
    folded onto ``state_in`` or a zero state and stored to ``state_out``. The operands are :func:`carry`'s. It reads nothing
    out: ``num`` and ``den`` are the read phase's."""
    num, den = output_planes(routes, values)
    bind_fold(routes, values, masks, density, descriptor, num, den, state_in, state_out, workspace)()


def scale_products(routes, *, out=None):
    """Prepare contiguous fp32 [batch, plane, token] factors in level order for both contractions."""
    write, read = routes.scales("write"), routes.scales("read")
    unit = 255.0 ** -len(write)
    writer = torch.mul(write[0], unit, out=None if out is None else out[0])
    for scale in write[1:]:
        writer.mul_(scale)
    reader = read[0]
    if len(read) > 1:
        reader = torch.mul(reader, read[1], out=None if out is None else out[1])
        for scale in read[2:]:
            reader.mul_(scale)
    return writer.contiguous(), reader.contiguous()


def output_planes(routes, values):
    """Allocate the joint numerator and mass with consecutive tokens per write head."""
    shape = routes.batch, routes.write_heads, routes.tokens
    num = torch.zeros((*shape, values.shape[-1]), device=values.device, dtype=torch.float32)
    den = torch.zeros(shape, device=values.device, dtype=torch.float32)
    return num, den


def bind_fold(routes, values, masks, density, descriptor, num, den, state_in, state_out,
              workspace=None, *, plan_descriptor=None, products=None):
    """Bind stable operands. A separate planner descriptor requests the fold's launch alone.

    The ordinary call runs both launches in one extension call. A kernel measurement prepares its
    workspace here, once, using an unstamped planner even if the measured carry is stamped.
    """
    widths = routes.aligned_topology.widths
    if len(masks.write) != len(widths) or any(len(row) != len(widths) for row in masks.read):
        raise ValueError("carry requires one mask entry per level and head")
    if routes.read_terms != masks.read_terms:
        raise ValueError("carry mask read_terms disagrees with routing")
    planes, slots, masked = present_masks(masks)
    heads = routes.batch * routes.term_planes, routes.batch * routes.write_heads
    if plan_descriptor is not None:
        workspace = plan_carry(masks, density, widths, heads, routes.tokens, int(values.shape[-1]),
                               plan_descriptor, workspace=workspace)
    elif workspace is None:
        workspace = plan_workspace(widths, masked, heads, routes.tokens, values.device)
    read = [block.data for block in routes.read]
    write = [block.data for block in routes.write]
    writer, reader = scale_products(routes) if products is None else products
    launch = partial(extension().carry, num, den, workspace, density, planes, slots, read, write,
                     writer, reader, values, state_in, state_out, list(descriptor.words), plan_descriptor is not None)
    if plan_descriptor is not None:
        return launch

    def run():
        for _ in call_passes(descriptor):
            launch()

    return run
