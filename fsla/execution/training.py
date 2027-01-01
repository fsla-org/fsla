# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""One autograd boundary across writer blocks and logical token ranges."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod

import torch

from fsla._state import dense_state
from fsla.execution.context import TrainingStorage
from fsla.execution.geometry import HeadBlock, _physical, _StepShape
from fsla.execution.memory import _workspace, training_schedule
from fsla.execution.prefill import block_weights, select
from fsla.execution.strategies import ReadFirst, TokenFirst, TrainingStrategy
from fsla.operands.masks import PREFILL, Masks
from fsla.ops import backward
from fsla.ops._ext import device_index
from fsla.ops.descriptor import _prefill_descriptor
from fsla.ops.prefill import training_forward
from fsla.ops.prefill_backward import SavedAttention, _finish, _scan, _seeds, prefill_backward
from fsla.ops.produce import Produced, _bundle, launch_prefill, prefill_descriptor
from fsla.ops.produce_prefill_backward import produce_prefill_backward
from fsla.ops.validation import BackwardNotImplemented
from fsla.routing.producer import Routing
from fsla.routing.projection import ProducerWeights


@dataclass(frozen=True, slots=True)
class TrainingPlan:
    routing: Routing
    shape: _StepShape
    strategy: TrainingStrategy
    channels: int
    logical_channels: int
    edges: int
    visits: dict[tuple[int, int, int, bool], backward.Visit]

    @property
    def read_first(self):
        return self.strategy.scan is ReadFirst

    @property
    def token_first(self):
        return self.shape.steps > 1 and self.strategy.backward is TokenFirst

    @property
    def order(self):
        return self.routing.layout().preferred_order


def _check_segments(plan, context, x, weights):
    """Resolve all required descriptors, including both tails, before the first forward allocation."""
    device = device_index(x.device)
    routing, shape = plan.routing, plan.shape
    widths = routing.topology.padded_widths
    heads = weights.route_W.shape[0]
    split = shape.steps > 1
    for batch in {shape.block_sequences, x.shape[0] % shape.block_sequences or shape.block_sequences}:
        for count in {shape.block_heads, heads % shape.block_heads or shape.block_heads}:
            block = HeadBlock((0, batch), (0, count))
            part = block_weights(weights, block, plan.channels)
            for length in {shape.tokens, x.shape[1] % shape.tokens or shape.tokens}:
                hidden = x[:batch, :length]
                if not plan.edges:
                    # Output-only training still requires full descriptor admission.
                    _workspace(context, batch, count, length, split)
                prefill_descriptor(hidden, routing, part, lo=bool(plan.edges))
                _prefill_descriptor(widths, plan.channels, _physical(length), batch * count * routing.read_terms,
                                    split, plan.order, device, 0)


def _state(plan, batch, heads, device):
    if plan.shape.steps == 1:
        return None
    return dense_state(plan.routing.topology, batch=batch, write_heads=heads, d_v=plan.channels,
                       device=device, order=plan.order)


def _segment(block, bounds):
    start, stop = bounds
    return slice(*block.batch), slice(start, stop), slice(*block.heads)


def _save(made, num, den):
    """Store tensors only, using one slot per mask even for tied uses."""
    blocks = [block for pair in zip(made.routes.write, made.routes.read, strict=True) for block in pair]
    masks = made.masks.tensors()
    slots = {id(mask): i for i, mask in enumerate(masks)}
    rows = tuple(tuple(None if mask is None else slots[id(mask)] for mask in row)
                 for row in (*made.masks.read, made.masks.write))
    return rows, (num, den, made.values, made.density, made.gain, made.maxima,
                  *(block.data for block in blocks), *(block.scale for block in blocks), *made.lo[0], *made.lo[1], *masks)


def _restore(layout, rows, tensors):
    num, den, values, density, gain, maxima, *planes = tensors
    n = layout.D
    routes = _bundle(layout, planes[:2*n], planes[2*n:4*n])
    lo = (tuple(planes[4*n:5*n]), tuple(planes[5*n:6*n]))
    masks = planes[6*n:]
    table = tuple(tuple(None if slot is None else masks[slot] for slot in row) for row in rows)
    return Produced(routes, values, Masks(PREFILL, table[:-1], table[-1]), density, lo, gain, maxima), num, den


def _forward(node, plan, x, weights):
    batch, length, _ = x.shape
    heads = weights.route_W.shape[0]
    shape = plan.shape
    blocks, ranges = shape.blocks(batch, heads), shape.bounds(length)
    vectors = x.new_empty((batch, length, heads, plan.channels))
    slots, saved = {}, [x, weights.route_W, weights.route_bias, weights.gain_bias, weights.v_W]

    def run(block, bounds, state):
        b, t, h = _segment(block, bounds)
        part = block_weights(weights, block, plan.channels)
        made = launch_prefill(x[b, t], plan.routing, part, lo=bool(plan.edges), whole_tiles=True)
        num, den = training_forward(made, state, plan.order, vectors[b, t, h])
        if plan.edges:
            rows, planes = _save(made, num, den)
            slots[block, bounds] = rows, slice(len(saved), len(saved) + len(planes))
            saved.extend(planes)

    if plan.strategy.forward is TokenFirst:
        state = _state(plan, batch, heads, x.device)
        for bounds in ranges:
            for block in blocks:
                run(block, bounds, state._view(block.batch, block.heads) if state is not None else None)
    else:
        for block in blocks:
            state = _state(plan, block.batch[1] - block.batch[0], block.heads[1] - block.heads[0], x.device)
            for bounds in ranges:
                run(block, bounds, state)
            del state
    if plan.logical_channels < plan.channels:
        vectors[..., plan.logical_channels:].zero_()
    if plan.edges:
        node.plan, node.slots = plan, slots
        node.save_for_backward(*saved)
    return vectors


def _boundary(plan, block, ascending, x):
    batch = block.batch[1] - block.batch[0]
    heads = block.heads[1] - block.heads[0]
    if ascending:
        return _state(plan, batch, heads, x.device)
    leaves = prod(plan.routing.topology.padded_widths)
    return x.new_zeros((batch, heads, leaves, plan.channels + 1), dtype=torch.float32)


def _backward_visit(node, tensors, block, bounds, dy, dx, weights, dweights, pending, boundary, first):
    """One visit owns its seeds. Only the opening scan's destinations survive to the closing visit."""
    plan = node.plan
    indices = _segment(block, bounds)
    b, t, h = indices
    rows, selection = node.slots[block, bounds]
    made, num, den = _restore(plan.routing.layout(), rows, tensors[selection])
    length = t.stop - t.start
    saved = SavedAttention(made, num, den, plan.order, plan.logical_channels, length)
    key = (b.stop - b.start, h.stop - h.start, t.start)
    visit = plan.visits[(*key, first)]

    if boundary is None:
        closing = plan.visits[(*key, False)]
        gradients = prefill_backward(saved, dy[indices], read_first=plan.read_first, visits=(visit, closing))
        visit = closing
    else:
        ascending = first == plan.read_first
        seeds, local = _seeds(saved, dy[indices], True, finish=not first, allocation=visit.readout)
        current = _scan(saved, seeds, length, ascending, boundary, visit.scan)
        del seeds
        if first:
            pending[block, bounds] = current
            return
        previous = pending.pop((block, bounds))
        dr, write = (current, previous) if ascending else (previous, current)
        gradients = _finish(saved, local, length, dr, write, True, visit.intra)
        del local, current, previous, dr, write

    part = block_weights(weights, block, plan.channels)
    part_grads = _weight_views(dweights, block, plan.channels)
    produce_prefill_backward(tensors[0][b, t], plan.routing, part, made, *gradients,
                             edges=plan.edges, accumulators=(dx, part_grads), allocation=visit.producer)


def _backward_group(node, tensors, blocks, ranges, dy, dx, weights, dweights):
    """Walk one head block or all blocks together. Each scan owns a separate boundary per block."""
    plan = node.plan
    x = tensors[0]
    pending = {}
    split = len(ranges) > 1
    segmented_dx = plan.token_first and node.needs_input_grad[0]
    for first, ascending in ((True, plan.read_first), (False, not plan.read_first)):
        states = {block: _boundary(plan, block, ascending, x) if split else None for block in blocks}
        if segmented_dx and not first:
            dx = x.new_empty(x.shape)

        for bounds in (ranges if ascending else reversed(ranges)):
            start, stop = bounds
            if segmented_dx and not first:
                local = x.new_zeros((x.shape[0], stop - start, x.shape[2]), dtype=torch.float32)
            else:
                local = None if dx is None else dx[:, start:stop]
            for block in blocks:
                _backward_visit(node, tensors, block, bounds, dy, None if local is None else local[slice(*block.batch)],
                                weights, dweights, pending, states[block], first)
            if segmented_dx and not first:
                dx[:, start:stop].copy_(local)
            del local
        del states
        if not split:
            break
    return dx


def _weight_views(weights, block, width):
    first, last = block.heads
    return ProducerWeights(*(None if t is None else t[first:last] for t in
                             (weights.route_W, weights.route_bias, weights.gain_bias)),
                           None if weights.v_W is None else weights.v_W[first*width:last*width])


class TrainingPrefill(torch.autograd.Function):
    """The layer owns private segment transitions. Only floating inputs cross the graph boundary."""

    @staticmethod
    def forward(ctx, x, route_W, route_bias, gain_bias, v_W, plan):
        return _forward(ctx, plan, x, ProducerWeights(route_W, route_bias, gain_bias, v_W))

    @staticmethod
    def backward(ctx, dy):
        if torch.is_grad_enabled():
            raise BackwardNotImplemented("FSLA prefill supports first derivatives only")
        tensors = ctx.saved_tensors
        x, route_W, route_bias, gain_bias, v_W = tensors[:5]
        weights = ProducerWeights(route_W, route_bias, gain_bias, v_W)
        parameters = [t.new_zeros(t.shape, dtype=torch.float32) if t is not None and requested else None
                      for t, requested in zip(tensors[1:5], ctx.needs_input_grad[1:5], strict=True)]
        dweights = ProducerWeights(*parameters)
        plan = ctx.plan
        ranges = plan.shape.bounds(x.shape[1])
        blocks = plan.shape.blocks(x.shape[0], route_W.shape[0])
        dx = None
        if ctx.needs_input_grad[0] and not plan.token_first:
            dx = x.new_zeros(x.shape, dtype=torch.float32)
        groups = (blocks,) if plan.token_first else ((block,) for block in blocks)
        for group in groups:
            dx = _backward_group(ctx, tensors, group, ranges, dy, dx, weights, dweights)
        outputs = (dx, *parameters)
        return (*(None if g is None else g.to(t.dtype) for g, t in zip(outputs, tensors[:5], strict=True)), None)


def train_prefill(layer, context, x) -> torch.Tensor:
    """Validate the plan once. Only the projection outside the node records normal PyTorch ops."""
    weights = layer._weights(x)
    inputs = (x, weights.route_W, weights.route_bias, weights.gain_bias, weights.v_W)
    edges = backward.edge_mask(*(t if t is not None and t.requires_grad and torch.is_grad_enabled() else None
                                 for t in inputs))
    for tensor in inputs[1:]:
        if tensor is not None and tensor.device != x.device:
            raise ValueError("training weights and hidden states must be on the same device")
    if weights.route_W.dtype != torch.bfloat16 or weights.v_W.dtype != torch.bfloat16:
        raise TypeError("training requires BF16 projection weights")
    if any(t is not None and t.dtype != torch.float32 for t in (weights.route_bias, weights.gain_bias)):
        raise TypeError("training requires FP32 biases")
    requested = [t for i, t in enumerate(inputs[1:], 1) if edges & (1 << i)]
    storage = TrainingStorage(
        layout=layer.routing.layout(), edges=edges,
        parameter_accumulation=4 * sum(t.numel() for t in requested),
        parameter_casts=sum(t.nbytes for t in requested if t.dtype != torch.float32),
        output_weight=layer.o_proj.weight.nbytes if context.output == "full" and torch.is_grad_enabled()
        and layer.o_proj.weight.requires_grad else 0)
    context = replace(context, training=storage)
    strategy, shape = select(layer, context, None)
    _, visits = training_schedule(context, strategy, shape)
    plan = TrainingPlan(layer.routing, shape, strategy, context.value_width,
                        context.logical_value_width, edges, visits)
    _check_segments(plan, context, x, weights)
    vectors = TrainingPrefill.apply(*inputs, plan)
    return layer.o_proj.project(vectors.flatten(2)) if context.output == "full" else vectors
