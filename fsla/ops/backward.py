# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Internal first-order prefill bindings. The descriptor owns availability for each numerical entry."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial
from math import prod

import torch

from fsla.operands.quant import TILE_TOKENS
from fsla.ops._ext import device_index, extension
from fsla.ops.carry_plan import present_masks
from fsla.ops.constants import READOUT_EPS
from fsla.ops.descriptor import Descriptor, descriptor, level_facts, order_facts
from fsla.ops.prefill import _check_launch_layout, _check_value_width
from fsla.ops.produce import _facts, _inputs, _routing, producer_call_facts
from fsla.ops.workspace import Requirement, Workspace
from fsla.routing.projection import ProducerWeights


def _length(logical: int) -> int:
    if logical < 1:
        raise ValueError("backward requires a positive logical length")
    return -(-logical // TILE_TOKENS) * TILE_TOKENS


@lru_cache
def attention_descriptor(widths: tuple[int, ...], batch: int, heads: int, terms: int, channels: int,
                         logical: int, stateful: bool, order: tuple[int, ...], device: int,
                         serving: str = "") -> Descriptor:
    """An empty serving name requests the complete attention backward."""
    _check_value_width(channels)
    if sorted(order) != list(range(len(widths))):
        raise ValueError("backward leaf order must permute the declared levels")
    family = "prefill_backward"
    return descriptor(kernel=family, device=device, serving=serving, tokens=_length(logical), logical_tokens=logical,
                      batch_terms=batch * heads * terms, write_heads=heads, read_terms=terms,
                      d_v=channels, stateful=int(stateful), **level_facts(family, widths), **order_facts(family, order))


@lru_cache
def _projection_descriptor(device, facts):
    return descriptor(kernel="produce_prefill_backward", device=device, **dict(facts))


def projection_descriptor(x, routing, weights, edges: int) -> Descriptor:
    facts = _facts(x, routing, weights)
    facts.update(logical_tokens=x.shape[1], tokens=_length(x.shape[1]), edges=edges)
    return _projection_descriptor(device_index(x.device), tuple(sorted(facts.items())))


def edge_mask(*operands) -> int:
    """Bit order is the autograd input order. Do not read device values."""
    return sum(1 << i for i, operand in enumerate(operands) if operand is not None)


def _check(tensor, shape, dtype, device, name):
    if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype != dtype
            or tensor.device != device or not tensor.is_contiguous()):
        raise ValueError(f"{name} must be contiguous {dtype} {tuple(shape)} on {device}")


def _attention(made, vector, dd, order, logical, name, stateful=False):
    routes = made.routes
    b, t, h, c = made.values.shape
    if (b, t, h) != (routes.batch, _length(logical), routes.write_heads) or t != routes.tokens:
        raise ValueError("backward values and routing rows must cover the same physical segment")
    device = routes.device
    if name == "intra_backward":
        _check(vector, (b, t, h, c), torch.bfloat16, device, "dy")
    else:
        _check(vector, (b, h, t, c), torch.float32, device, "d_num")
    _check(dd, (b, h, t), torch.float32, device, "d_den")
    return attention_descriptor(routes.topology.padded_widths, b, h, routes.read_terms, c, logical, stateful,
                                order, device_index(device), name)


def _factors(made):
    r = made.routes
    masks, slots, _ = present_masks(made.masks)
    return ([b.data for b in r.read], [b.data for b in r.write], [b.scale for b in r.read],
            [b.scale for b in r.write], masks, slots)


def _gradients(planes, gradients, name):
    for block, grad in zip(planes, gradients, strict=True):
        _check(grad, block.data.shape, torch.float32, block.data.device, name)
    return list(gradients)


def _shared(made):
    _check_launch_layout(made.routes, made.values, made.masks)
    made.masks.check(made.routes)
    return (*_factors(made), list(made.routes.topology.widths), made.density, made.values)


@dataclass(frozen=True, slots=True)
class BackwardWorkspace:
    """Private requirements per phase. The scan and its planner are live together."""

    readout: Requirement
    read: tuple[Requirement, Requirement]
    write: tuple[Requirement, Requirement]
    intra: Requirement
    producer: Requirement


@dataclass(frozen=True, slots=True)
class Visit:
    """Selected allocations for a single traversal of a segment, with no device storage."""

    readout: Workspace | None
    scan: tuple[Workspace, Workspace]
    intra: Workspace | None
    producer: Workspace | None


class GeometryTooLarge(ValueError):
    """A valid backward problem exceeds a native limit for this block."""


def _workspace(name, desc, *geometry, allowance=None):
    """The planner and all binders share this host-only ABI. Missing implementations must refuse."""
    query = getattr(extension(), name + "_bytes")
    sizes = query(desc.device, *geometry, list(desc.words), allowance)
    if allowance is None and name == "produce_prefill_backward" and sizes == []:
        raise GeometryTooLarge("the producer backward block exceeds native limits")
    return Workspace(*sizes)


def _request(name, desc, *geometry):
    def choose(allowance):
        return _workspace(name, desc, *geometry, allowance=allowance)

    return Requirement(choose(None), choose)


def _mask_geometry(made):
    _, _, masked = present_masks(made.masks)
    return masked, list(made.routes.topology.widths)


@lru_cache(maxsize=1024)
def workspace_for(layout, masked, batch, heads, hidden, channels, logical, segmented, edges, device) -> BackwardWorkspace:
    """Price a complete segment from declarations only, before any production."""
    widths, codes, slots = _routing(layout)
    terms = layout.read_terms
    attention = attention_descriptor(layout.topology.padded_widths, batch, heads, terms, channels,
                                     logical, segmented, layout.preferred_order, device)
    facts = producer_call_facts(tuple(widths), terms, heads, hidden, channels, batch * heads * terms,
                                codes[:layout.D], codes[layout.D:])
    facts.update(logical_tokens=logical, tokens=_length(logical), edges=edges)
    projection = _projection_descriptor(device, tuple(sorted(facts.items())))
    geometry = list(masked), widths

    def scan(consumer):
        return (_request("carry_backward_plan", attention, *geometry, consumer),
                _request("carry_backward_" + consumer, attention, *geometry))

    return BackwardWorkspace(
        _request("readout_backward", attention), scan("read"), scan("write"),
        _request("intra_backward", attention, *geometry),
        _request("produce_prefill_backward", projection, widths, codes, slots))


def _plan_descriptor(made, order, logical_tokens, consumer, segmented):
    if consumer not in ("read", "write"):
        raise ValueError("a backward plan serves the read or write scan")
    r = made.routes
    made.masks.check(r)
    if r.tokens != _length(logical_tokens):
        raise ValueError("the plan must cover the physical segment")
    return attention_descriptor(r.topology.padded_widths, r.batch, r.write_heads, r.read_terms, made.values.shape[-1],
                                logical_tokens, segmented, order, device_index(r.device), "carry_backward_plan")


def plan_workspace(made, *, order, logical_tokens, consumer, segmented=False) -> torch.Tensor:
    """Size a new plan for one consumer. The dependent numerical binding owns the planning launch."""
    desc = _plan_descriptor(made, order, logical_tokens, consumer, segmented)
    spec = _workspace("carry_backward_plan", desc, *_mask_geometry(made), consumer)
    return spec.allocate(made.values.device)


def bind_carry_backward_plan(made, workspace, *, order, logical_tokens, consumer) -> Callable:
    """Isolate the unsegmented planning launch for its own comparisons and measurements."""
    desc = _plan_descriptor(made, order, logical_tokens, consumer, False)
    _workspace("carry_backward_plan", desc, *_mask_geometry(made), consumer).check(workspace, made.routes.device)
    masks, slots, _ = present_masks(made.masks)
    return partial(extension().carry_backward_plan, workspace, made.density, masks, slots,
                   list(made.routes.topology.widths), consumer, list(desc.words))


def bind_readout_backward(num, den, dy, dn, dd, r, *, made, order, logical_tokens, segmented=False,
                           allocation=None) -> Callable:
    """Overwrite joint seeds. The input cotangent has zero padding in the last tile."""
    desc = _attention(made, dn, dd, order, logical_tokens, "readout_backward", segmented)
    _check(num, dn.shape, torch.float32, dn.device, "num")
    _check(den, dd.shape, torch.float32, dd.device, "den")
    _check(dy, made.values.shape, torch.bfloat16, dn.device, "dy")
    if r is not None:
        _check(r, dd.shape, torch.float32, dd.device, "r")
    scratch = (allocation or _workspace("readout_backward", desc)).allocate(dn.device)
    return partial(extension().readout_backward, num, den, dy, dn, dd, r, READOUT_EPS, scratch, list(desc.words))


def _scan_buffers(made, desc, consumer, segmented, order, logical, allocation):
    device = made.values.device
    if allocation is None:
        plan = plan_workspace(made, order=order, logical_tokens=logical, consumer=consumer, segmented=segmented)
        work = _workspace("carry_backward_" + consumer, desc, *_mask_geometry(made))
        return plan, work.allocate(device)
    plan, work = allocation
    return plan.allocate(device), work.allocate(device)


def bind_carry_backward_read(made, dn, dd, d_read, state, *, order, logical_tokens,
                              allocation=None) -> Callable:
    """Accumulate cross-window read gradients and update private replay pages."""
    desc = _attention(made, dn, dd, order, logical_tokens, "carry_backward_read", state is not None)
    if state is not None and state.format.order != order:
        raise ValueError("replay order disagrees with the backward descriptor")
    plane = None if state is None else state._entry(made.routes, d_v=dn.shape[-1])
    workspace, scratch = _scan_buffers(made, desc, "read", state is not None, order, logical_tokens, allocation)
    return partial(extension().carry_backward_read, *_shared(made), dn, dd,
                   _gradients(made.routes.read, d_read, "d_read"), plane, workspace, scratch, list(desc.words))


def bind_carry_backward_write(made, dn, dd, d_write, d_values, adjoint, *, order, logical_tokens,
                              allocation=None) -> Callable:
    """Accumulate cross-window write and value gradients and update the signed boundary."""
    desc = _attention(made, dn, dd, order, logical_tokens, "carry_backward_write", adjoint is not None)
    if adjoint is not None:
        b, h, _, c = dn.shape
        _check(adjoint, (b, h, prod(made.routes.topology.padded_widths), c + 1), torch.float32, dn.device, "adjoint")
    _check(d_values, made.values.shape, torch.float32, dn.device, "d_values")
    workspace, scratch = _scan_buffers(made, desc, "write", adjoint is not None, order, logical_tokens, allocation)
    return partial(extension().carry_backward_write, *_shared(made), dn, dd,
                   _gradients(made.routes.write, d_write, "d_write"), d_values, adjoint, workspace, scratch, list(desc.words))


def bind_intra_backward(made, dy, r, dd, d_read, d_write, d_values, *, order, logical_tokens,
                        segmented=False, allocation=None) -> Callable:
    """Add causal within-window gradients to the existing read, write and value planes."""
    desc = _attention(made, dy, dd, order, logical_tokens, "intra_backward", segmented)
    _check(r, dd.shape, torch.float32, dd.device, "r")
    _check(d_values, made.values.shape, torch.float32, dd.device, "d_values")
    scratch = (allocation or _workspace("intra_backward", desc, *_mask_geometry(made))).allocate(dd.device)
    return partial(extension().intra_backward, *_shared(made), dy, r, dd,
                   _gradients(made.routes.read, d_read, "d_read"), _gradients(made.routes.write, d_write, "d_write"),
                   d_values, scratch, list(desc.words))


def _hidden_destination(x, dx):
    """A logical slice can keep its parent batch pitch. Each token row is dense."""
    if dx is None:
        return
    b, t, d = x.shape
    if (not isinstance(dx, torch.Tensor) or dx.dtype != torch.float32 or dx.device != x.device or dx.shape != x.shape
            or dx.stride(2) != 1 or dx.stride(1) != d or (b > 1 and dx.stride(0) < t * d)):
        raise ValueError("hidden gradient requires dense FP32 token rows and disjoint batches matching x")


def bind_produce_prefill_backward(x, routing, weights: ProducerWeights, made, d_read, d_write, d_values,
                                  dx, dweights: ProducerWeights, *, allocation=None) -> Callable:
    """Reduce uses of a solve once, then add into the requested FP32 projection gradients."""
    outputs = dx, dweights.route_W, dweights.route_bias, dweights.gain_bias, dweights.v_W
    desc = projection_descriptor(x, routing, weights, edge_mask(*outputs))
    if made.lo is None or made.gain is None or made.maxima is None:
        raise ValueError("producer backward requires residues, gains and ungained maxima")
    layout = routing.layout()
    if made.routes.topology != layout.topology or made.routes.tokens != _length(x.shape[1]):
        raise ValueError("saved producer topology or token count differs from its input")
    b, h, t = x.shape[0], weights.route_W.shape[0], made.routes.tokens
    _check(made.gain, (b, h, layout.gain_columns, t), torch.float32, x.device, "saved gains")
    _check(made.maxima, (b, h, len(layout.maximum_sides), t), torch.float32, x.device, "saved maxima")
    _check(d_values, made.values.shape, torch.float32, x.device, "d_values")
    _hidden_destination(x, dx)
    sources = weights.route_W, weights.route_bias, weights.gain_bias, weights.v_W
    for source, grad in zip(sources, outputs[1:], strict=True):
        if grad is not None:
            if source is None:
                raise ValueError("cannot request the gradient of an absent producer input")
            _check(grad, source.shape, torch.float32, x.device, "projection gradient")
    geometry = _routing(layout)
    scratch = (allocation or _workspace("produce_prefill_backward", desc, *geometry)).allocate(x.device)
    return partial(extension().produce_prefill_backward, *_inputs(x, weights), *_factors(made),
                   list(made.lo[0]), list(made.lo[1]), made.gain, made.maxima,
                   _gradients(made.routes.read, d_read, "d_read"), _gradients(made.routes.write, d_write, "d_write"),
                   d_values, *outputs, *geometry, scratch, list(desc.words))
