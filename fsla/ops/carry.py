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

The planner publishes the geometry before numerical carry uses the workspace.

Symbols, each at first use: ``B`` batch, ``T`` tokens, ``H`` term planes, ``H_w`` write heads, ``d_v`` value channels.
"""
from __future__ import annotations

from functools import partial

import torch

from fsla.ops._ext import call_passes, extension
from fsla.ops.carry_plan import plan_workspace, present_masks

__all__ = ["carry"]


def carry(routes, values, masks, density, descriptor, state_in=None, state_out=None,
          workspace=None, *, products=None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(num, den)``: fp32 ``[B, H_w, T, d_v]`` and ``[B, H_w, T]``, the weighted sums across terms
    from ``state_in`` or a zero state. ``products`` lets prefill share the prepared factors with intra.
    ``routes`` is the bundle's :class:`~fsla.routing.factors.RouteFactors` (rows and scales are plane-major),
    ``values``
    v_proj's raw bf16 ``[B, T, H_w, d_v]``, ``masks`` and ``density`` the prefill's (``fsla.masks_and_density``: a mask
    a (head, level), the density ``[1 + G, D]``); ``state_in`` and ``state_out`` the state's planes ``[B H_w, N / 16,
    page bytes]`` uint8 or None. ``workspace`` is the planning launch's, zeroed; None makes one. ``descriptor`` is the
    call's (:class:`fsla.ops.descriptor.Descriptor`, the prefill's), whose arm the carry's matcher picks."""
    num, den = output_planes(routes, values)
    launch = _bind_carry(routes, values, masks, density, descriptor, num, den,
                        state_in, state_out, workspace, products)
    call_passes(descriptor, launch)
    return num, den


def prepare_carry(routes, values, masks, density, descriptor, num, den, *, state_in=None, state_out=None, products=None):
    """Run both launches once, then bind numerical replay to this workspace and its immutable inputs."""
    launch = _bind_carry(routes, values, masks, density, descriptor, num, den, state_in, state_out, products=products)
    launch()
    return partial(launch, prepared=True)


def _bind_carry(routes, values, masks, density, descriptor, num, den, state_in=None, state_out=None,
                workspace=None, products=None):
    """Bind both launches. Reusing the plan requires the same immutable mask and density inputs."""
    widths = routes.aligned_topology.widths
    if len(masks.write) != len(widths) or any(len(row) != len(widths) for row in masks.read):
        raise ValueError("carry requires one mask entry per level and head")
    if routes.read_terms != masks.read_terms:
        raise ValueError("carry masks disagree with the routing term count")
    tensors, slots, masked = present_masks(masks)
    if workspace is None:
        heads = routes.batch * routes.term_planes, routes.batch * routes.write_heads
        workspace = plan_workspace(widths, masked, heads, routes.tokens, values.device)
    planes = [mask if mask.is_contiguous() and mask.data_ptr() % 16 == 0
              else mask.clone(memory_format=torch.contiguous_format) for mask in tensors]
    read = [block.data for block in routes.read]
    write = [block.data for block in routes.write]
    writer, reader = scale_products(routes) if products is None else products
    return partial(extension().carry, num, den, workspace, density.contiguous(), planes, slots,
                   read, write, writer, reader, values, state_in, state_out, list(descriptor.words),
                   prepared=False)


def scale_products(routes):
    """Prepare contiguous fp32 [batch, plane, token] factors in level order for both contractions."""
    write, read = routes.scales("write"), routes.scales("read")
    unit = 255.0 ** -len(write)
    writer = torch.mul(write[0], unit)
    for scale in write[1:]:
        writer.mul_(scale)
    reader = read[0]
    if len(read) > 1:
        reader = torch.mul(reader, read[1])
        for scale in read[2:]:
            reader.mul_(scale)
    return writer.contiguous(), reader.contiguous()


def output_planes(routes, values):
    """Allocate the joint numerator and mass with consecutive tokens per write head."""
    shape = routes.batch, routes.write_heads, routes.tokens
    num = torch.zeros((*shape, values.shape[-1]), device=values.device, dtype=torch.float32)
    den = torch.zeros(shape, device=values.device, dtype=torch.float32)
    return num, den
