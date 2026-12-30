# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Internal first-order prefill bindings. The descriptor owns availability for each numerical entry."""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache, partial
from math import prod

import torch

from fsla.operands.quant import TILE_TOKENS
from fsla.ops._ext import device_index, extension
from fsla.ops.carry_plan import present_masks
from fsla.ops.constants import READOUT_EPS
from fsla.ops.descriptor import Descriptor, descriptor, level_facts, order_facts
from fsla.ops.prefill import _check_launch_layout, _check_value_width
from fsla.ops.produce import _facts, _inputs, _routing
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


def _attention(made, dn, dd, order, logical, name, stateful=False):
    routes = made.routes
    b, t, h, c = made.values.shape
    if (b, t, h) != (routes.batch, _length(logical), routes.write_heads) or t != routes.tokens:
        raise ValueError("backward values and routing rows must cover the same physical segment")
    device = routes.device
    _check(dn, (b, h, t, c), torch.float32, device, "d_num")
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


def _shared(made, dn, dd):
    _check_launch_layout(made.routes, made.values, made.masks)
    made.masks.check(made.routes)
    return (*_factors(made), list(made.routes.topology.widths), made.density, made.values, dn, dd)


def _plan_descriptor(made, order, logical_tokens, consumer, segmented):
    if consumer not in ("read", "write"):
        raise ValueError("a backward plan serves the read or write scan")
    r = made.routes
    if r.tokens != _length(logical_tokens):
        raise ValueError("the plan must cover the physical segment")
    return attention_descriptor(r.topology.padded_widths, r.batch, r.write_heads, r.read_terms, made.values.shape[-1],
                                logical_tokens, segmented, order, device_index(r.device), "carry_backward_plan")


def _plan_bytes(made, consumer, desc):
    _, _, masked = present_masks(made.masks)
    widths = list(made.routes.topology.widths)
    return extension().carry_backward_plan_bytes(desc.device, masked, widths, consumer, list(desc.words))


def plan_workspace(made, *, order, logical_tokens, consumer, segmented=False) -> torch.Tensor:
    """Size a new plan for one consumer. The dependent numerical binding owns the planning launch."""
    desc = _plan_descriptor(made, order, logical_tokens, consumer, segmented)
    size = _plan_bytes(made, consumer, desc)
    return torch.empty(size, dtype=torch.uint8, device=made.values.device)


def bind_carry_backward_plan(made, workspace, *, order, logical_tokens, consumer) -> Callable:
    """Isolate the unsegmented planning launch for its own comparisons and measurements."""
    desc = _plan_descriptor(made, order, logical_tokens, consumer, False)
    _check(workspace, (_plan_bytes(made, consumer, desc),), torch.uint8, made.routes.device, "plan workspace")
    masks, slots, _ = present_masks(made.masks)
    return partial(extension().carry_backward_plan, workspace, made.density, masks, slots,
                   list(made.routes.topology.widths), consumer, list(desc.words))


def bind_readout_backward(num, den, dy, dn, dd, *, made, order, logical_tokens, segmented=False) -> Callable:
    """Overwrite joint seeds. The input cotangent has zero padding in the last tile."""
    desc = _attention(made, dn, dd, order, logical_tokens, "readout_backward", segmented)
    _check(num, dn.shape, torch.float32, dn.device, "num")
    _check(den, dd.shape, torch.float32, dd.device, "den")
    _check(dy, made.values.shape, torch.bfloat16, dn.device, "dy")
    return partial(extension().readout_backward, num, den, dy, dn, dd, READOUT_EPS, list(desc.words))


def bind_carry_backward_read(made, dn, dd, d_read, state, *, order, logical_tokens) -> Callable:
    """Accumulate cross-window read gradients and update private replay pages."""
    desc = _attention(made, dn, dd, order, logical_tokens, "carry_backward_read", state is not None)
    if state is not None and state.format.order != order:
        raise ValueError("replay order disagrees with the backward descriptor")
    plane = None if state is None else state._entry(made.routes, d_v=dn.shape[-1])
    workspace = plan_workspace(made, order=order, logical_tokens=logical_tokens, consumer="read",
                               segmented=state is not None)
    return partial(extension().carry_backward_read, *_shared(made, dn, dd),
                   _gradients(made.routes.read, d_read, "d_read"), plane, workspace, list(desc.words))


def bind_carry_backward_write(made, dn, dd, d_write, d_values, adjoint, *, order, logical_tokens) -> Callable:
    """Accumulate cross-window write and value gradients and update the signed boundary."""
    desc = _attention(made, dn, dd, order, logical_tokens, "carry_backward_write", adjoint is not None)
    if adjoint is not None:
        b, h, _, c = dn.shape
        _check(adjoint, (b, h, prod(made.routes.topology.padded_widths), c + 1), torch.float32, dn.device, "adjoint")
    _check(d_values, made.values.shape, torch.float32, dn.device, "d_values")
    workspace = plan_workspace(made, order=order, logical_tokens=logical_tokens, consumer="write",
                               segmented=adjoint is not None)
    return partial(extension().carry_backward_write, *_shared(made, dn, dd),
                   _gradients(made.routes.write, d_write, "d_write"), d_values, adjoint, workspace, list(desc.words))


def bind_intra_backward(made, dn, dd, d_read, d_write, d_values, *, order, logical_tokens, segmented=False) -> Callable:
    """Add diagonal-inclusive within-window contributions to the carry destinations."""
    desc = _attention(made, dn, dd, order, logical_tokens, "intra_backward", segmented)
    _check(d_values, made.values.shape, torch.float32, dn.device, "d_values")
    return partial(extension().intra_backward, *_shared(made, dn, dd),
                   _gradients(made.routes.read, d_read, "d_read"), _gradients(made.routes.write, d_write, "d_write"),
                   d_values, list(desc.words))


def bind_produce_prefill_backward(x, routing, weights: ProducerWeights, made, d_read, d_write, d_values,
                                  dx, dweights: ProducerWeights) -> Callable:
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
    for source, grad in zip((x, weights.route_W, weights.route_bias, weights.gain_bias, weights.v_W), outputs, strict=True):
        if grad is not None:
            if source is None:
                raise ValueError("cannot request the gradient of an absent producer input")
            _check(grad, source.shape, torch.float32, x.device, "projection gradient")
    return partial(extension().produce_prefill_backward, *_inputs(x, weights), *_factors(made),
                   list(made.lo[0]), list(made.lo[1]), made.gain, made.maxima,
                   _gradients(made.routes.read, d_read, "d_read"), _gradients(made.routes.write, d_write, "d_write"),
                   d_values, *outputs, *_routing(layout), list(desc.words))
