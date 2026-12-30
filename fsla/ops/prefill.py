# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Validation, descriptors and ordered kernel launches for one prefill segment."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from fsla._state import FSLAState
from fsla.operands.factors import RouteFactors
from fsla.operands.masks import PREFILL, Masks
from fsla.ops._ext import call_passes
from fsla.ops.carry import bind_carry, output_planes, scale_products
from fsla.ops.carry_plan import plan_workspace, present_masks
from fsla.ops.intra import bind_intra
from fsla.ops.readout import bind_readout
from fsla.ops.trace import span
from fsla.ops.validation import BackwardNotImplemented, operands_of, refuse_backward

#: THE OP'S VALUE-WIDTH LAW (docs/specs/interface/two-contracts.md#unaligned-edge): ``d_v`` a whole number of its kernels'
#: 8-channel pieces (a value line's 16 bytes at stride ``d_v``), up to 128; any other is refused by name
VALUE_PIECE = 8
MAX_VALUE_WIDTH = 128


def op_value_width(d_v: int) -> int:
    """The width a caller that pads hands the op for its ``d_v``: ``d_v`` rounded up to the op's 8-channel piece."""
    return -(-int(d_v) // VALUE_PIECE) * VALUE_PIECE


@dataclass(frozen=True, slots=True)
class PrefillContext:
    """One logical segment and its optional continuation. Measurements can request a stamp level."""

    routes: Any
    values: Any
    masks: Any
    density: Any
    state: Any = None
    stamp: int = 0
    order: tuple[int, ...] | None = None


def descriptor_of(ctx: PrefillContext, serving: str = ""):
    """Resolve one call, or a specific kernel when measuring a partial composition."""
    from fsla.ops._ext import device_index
    from fsla.ops.descriptor import _prefill_descriptor

    routes = ctx.routes
    order = ctx.state.format.order if ctx.state is not None else (
        ctx.order if ctx.order is not None else tuple(range(routes.topology.D)))
    return _prefill_descriptor(routes.topology.padded_widths, int(ctx.values.shape[-1]), routes.tokens,
                               routes.batch * routes.term_planes, ctx.state is not None, order,
                               device_index(routes.device), ctx.stamp, serving)


def validate_context(ctx: PrefillContext) -> None:
    """Validate the structural contract without reading masks or density back from the GPU."""
    routes, values = ctx.routes, ctx.values
    if type(routes) is not RouteFactors:
        raise TypeError(
            "prefill's first argument must be a RouteFactors bundle, got "
            f"{type(routes).__name__}. The routing sides are the feature-mapped (q, k) pair; "
            "a layer builds one with its producer, and RouteFactors.from_levels builds one from any levels -- "
            "its invariants are checked either way.")
    if routes.compact:
        raise ValueError("prefill requires full routing tiles even for one token")
    if not isinstance(values, torch.Tensor) or values.ndim != 4 or not values.dtype.is_floating_point:
        raise TypeError(
            "prefill's second argument is the values RAW, v_proj's floating [B, T, H_w, d_v] output as it is (bf16 on "
            f"the kernels; docs/specs/interface/operands.md), got {getattr(values, 'dtype', type(values).__name__)} "
            f"{tuple(getattr(values, 'shape', ()))}")
    expected = (routes.batch, routes.tokens, routes.write_heads)
    if tuple(values.shape[:3]) != expected:
        raise ValueError(
            f"values must be [B, T, H_w, d_v] with [B, T, H_w]={expected} (a write head's) to match the routing "
            f"bundle, got {tuple(values.shape)}")
    if values.device != routes.device:
        raise ValueError(f"values are on {values.device} but the routing bundle is on {routes.device}")
    _check_value_width(int(values.shape[-1]))

    if ctx.state is not None and not isinstance(ctx.state, FSLAState):
        raise TypeError(
            "prefill's `state` argument is a fsla.FSLAState (fsla.dense_state(...), or a layer's new_state), got "
            f"{type(ctx.state).__name__}. A raw tensor is not one: the state owns its own "
            "plane and the shape it is bound to.")
    if ctx.state is not None and ctx.state.shape[:2] != (routes.batch, routes.write_heads):
        raise ValueError(f"prefill state batch and write heads must be {(routes.batch, routes.write_heads)} "
                         f"to match the routing bundle, got {ctx.state.shape[:2]}")
    if type(ctx.masks) is not Masks:
        raise TypeError(f"prefill's `masks` is a fsla.operands.masks.Masks, got {type(ctx.masks).__name__}; the producer "
                        "emits it beside the bundle (docs/specs/interface/masks.md)")
    if ctx.masks.consumer != PREFILL:
        raise ValueError(f"prefill takes the {PREFILL!r}-layout masks, got {ctx.masks.consumer!r}")
    ctx.masks.check(routes)
    _check_density(ctx.density, routes)
    refuse_backward(routes, values, operation="prefill")


def _check_value_width(d_v: int) -> None:
    """THE OP'S VALUE-WIDTH LAW (`fsla.ops.prefill.VALUE_PIECE`, docs/specs/interface/two-contracts.md#unaligned-edge): a
    ``d_v`` of whole 8-channel pieces up to 128; the op pads nothing, so a caller of another width pads its own values."""
    if d_v % VALUE_PIECE or not VALUE_PIECE <= d_v <= MAX_VALUE_WIDTH:
        raise ValueError(
            f"prefill takes a value width d_v that is a multiple of {VALUE_PIECE} up to {MAX_VALUE_WIDTH} (its kernels "
            f"read the values and write y at stride d_v in {VALUE_PIECE}-channel pieces), got d_v={d_v}; a caller of "
            f"another width pads its values with zero channels to fsla.ops.prefill.op_value_width(d_v) and reads y's "
            f"first d_v channels "
            f"(fsla.FSLA does this in its producer)")


def _check_density(density, routes) -> None:
    """The density's type, shape, uint8 dtype and device against the rows, and nothing about its values: every byte is a
    valid density."""
    shape = (routes.batch, routes.write_heads, routes.read_terms + 1, routes.topology.D)
    if not isinstance(density, torch.Tensor):
        raise TypeError(f"prefill's `density` is a uint8 torch.Tensor [B, H_w, 1 + G, D], got {type(density).__name__}. "
                        "Build it with fsla.masks_and_density or fsla.density_of_masks (docs/specs/interface/masks.md)")
    if tuple(density.shape) != shape:
        raise ValueError(
            f"prefill's `density` is [B, H_w, 1 + G, D]={shape} (rows 0 .. G - 1 the read terms, row G the write side, an "
            f"entry a level), got {tuple(density.shape)}"
        )
    if density.dtype is not torch.uint8:
        raise ValueError(
            f"prefill's `density` is a uint8 tensor (a byte b estimates a live share of (b + 1) / 256, "
            f"rounded to the nearest 256th), got {density.dtype}"
        )
    if not density.is_contiguous():
        raise ValueError("prefill's `density` must be contiguous")
    if density.device != routes.device:
        raise ValueError(f"prefill's `density` is on {density.device} but the rows are on {routes.device}")


def _build_workspace(routes, masks) -> torch.Tensor:
    """Allocate the planning record and range words for the active mask levels."""
    _tensors, _slots, masked = present_masks(masks)
    widths = [int(w) for w in routes.topology.padded_widths]  # the data format the kernel reads
    heads = (routes.batch * routes.term_planes, routes.batch * routes.write_heads)
    return plan_workspace(widths, masked, heads, routes.tokens, routes.device)


def prefill(
    routes: RouteFactors,
    values: torch.Tensor,
    masks: Masks,
    density: torch.Tensor,
    *,
    state: FSLAState | None = None,
) -> tuple[torch.Tensor, FSLAState | None]:
    """Run whole 64-token tiles and return the physical output and the caller's state, updated in place."""
    return _prefill_into(routes, values, masks, density, state=state, out=None), state


def _check_launch_layout(routes: RouteFactors, values: torch.Tensor, masks: Masks) -> None:
    """Check storage supplied by the caller before allocating any kernel workspace.

    ScaledBlock already checks the digit and scale planes. The physical token axis must
    match the call, since carry consumes the full allocation. Values and present mask
    words are read as contiguous 16-byte vectors by carry and its planner.
    """
    if routes.read[0].data.shape[2] != routes.tokens:
        raise ValueError("prefill takes whole 64-token row tiles")
    if values.dtype != torch.bfloat16:
        raise TypeError(f"prefill values must be torch.bfloat16, got {values.dtype}")

    def check(tensor: torch.Tensor, name: str) -> None:
        if not tensor.is_contiguous():
            raise ValueError(f"prefill {name} must be contiguous")
        if tensor.data_ptr() % 16:
            raise ValueError(f"prefill {name} must have a 16-byte aligned base")

    check(values, "values")
    for mask in masks.tensors():
        check(mask, "mask")


def _prefill_into(routes, values, masks, density, *, state, out: torch.Tensor | None,
                  order: tuple[int, ...] | None = None) -> torch.Tensor:
    """Bind a layer-owned vector view, or allocate a physical result for the standalone op."""
    ctx = PrefillContext(routes, values, masks, density, state=state, order=order)
    validate_context(ctx)
    if out is not None and out.requires_grad:
        raise BackwardNotImplemented("FSLA prefill requires a destination without gradients")
    descriptor = descriptor_of(ctx)
    _check_launch_layout(routes, values, masks)
    return _PrefillNode.apply(ctx, descriptor, out, *operands_of(routes, values), density)


class _PrefillNode(torch.autograd.Function):
    """Expose every tensor to autograd and refuse a reverse pass if validation is bypassed."""

    @staticmethod
    def forward(_node, ctx, descriptor, out, *_operands):
        with span("backing"):
            plane = None if ctx.state is None else ctx.state._entry(ctx.routes, d_v=ctx.values.shape[-1])
        if plane is not None and plane.is_cuda:
            # The caller orders updates. Protect the private backing when a continuation is released after enqueue.
            plane.record_stream(torch.cuda.current_stream(plane.device))
        workspace = _build_workspace(ctx.routes, ctx.masks)
        with span("launch"):
            if out is not None:
                _node.mark_dirty(out)
            return _launch(ctx, descriptor, workspace, plane, out)

    @staticmethod
    def backward(_node, *_grads):
        raise BackwardNotImplemented("FSLA prefill has no reverse pass.")


def training_forward(made, state, order, out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Retain the joint FP32 sums from this forward, before normalization and narrowing."""
    ctx = PrefillContext(made.routes, made.values, made.masks, made.density, state=state, order=order)
    validate_context(ctx)
    _check_launch_layout(ctx.routes, ctx.values, ctx.masks)
    desc = descriptor_of(ctx)
    plane = None if state is None else state._entry(ctx.routes, d_v=ctx.values.shape[-1])
    return _launch(ctx, desc, _build_workspace(ctx.routes, ctx.masks), plane, out, save_sums=True)


def _launch(ctx, descriptor, workspace, plane, out=None, *, save_sums=False):
    """Prepare shared operands once before binding the ordered carry, intra and readout launches."""
    routes, values = ctx.routes, ctx.values
    y = values.new_empty(values.shape, dtype=torch.bfloat16) if out is None else out
    products = scale_products(routes)
    num, den = output_planes(routes, values)
    carry = bind_carry(routes, values, ctx.masks, ctx.density, descriptor, num, den,
                       state_in=plane, state_out=plane, workspace=workspace, products=products)
    intra = bind_intra(routes, values, num, den, descriptor, dependent=True, products=products)
    readout = bind_readout(num, den, y, descriptor)

    def run():
        carry()
        intra()
        readout()
        return (num, den) if save_sums else y

    return call_passes(descriptor, run)
