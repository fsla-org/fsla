# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Prefill operations shared by the layer execution strategies."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from fsla._state import dense_state, format_of
from fsla.execution.context import ExecutionContext
from fsla.execution.geometry import HeadBlock, _shape, _StepShape
from fsla.execution.memory import step_bytes
from fsla.execution.strategies import ExecutionStrategy, HeadFirst, TokenFirst, TrainingStrategy
from fsla.ops.prefill import _prefill_into
from fsla.ops.produce import produce_prefill
from fsla.routing.projection import ProducerWeights

_observer: ContextVar[list[tuple[ExecutionContext, ExecutionStrategy, _StepShape]] | None] = ContextVar(
    "fsla_execution", default=None)


@contextmanager
def _observe_execution():
    """Record actual prefill choices without invoking a selector a second time."""
    records = []
    token = _observer.set(records)
    try:
        yield records
    finally:
        _observer.reset(token)


def select(layer, context: ExecutionContext, state):
    """Select once, validate the whole call, and dispatch the requested traversal."""
    strategy = layer.execution(context)
    if context.training is not None:
        if not isinstance(strategy, TrainingStrategy):
            raise TypeError("training requires a TrainingStrategy")
        shape = _shape(context, strategy.forward)
    else:
        shape = _shape(context, strategy)
    if context.device.type == "cuda":
        # Also cover explicit choices. Every smaller block and tail fits the same index bounds.
        step_bytes(shape.block_context(context), shape.tokens)
    if state is not None:
        check_state(layer.routing, state, context)
    observer = _observer.get()
    if observer is not None:
        observer.append((context, strategy, shape))

    return strategy, shape


def execute(layer, context: ExecutionContext, x, state):
    strategy, shape = select(layer, context, state)
    weights = layer._weights(x)
    match strategy:
        case HeadFirst():
            return head_first(layer, context, shape, x, weights, state)
        case TokenFirst():
            return token_first(layer, context, shape, x, weights, state)


def block_weights(weights: ProducerWeights, block: HeadBlock, width: int) -> ProducerWeights:
    """The weights of a head block's write heads: each per-head weight's rows of those heads, ``v_W``'s ``op_d_v`` rows a
    head. A write head's ``route_W`` slice holds the columns of all its read terms."""
    first, last = block.heads
    if (first, last) == (0, weights.route_W.shape[0]):
        return weights
    heads = slice(first, last)
    return ProducerWeights(route_W=weights.route_W[heads],
                           route_bias=None if weights.route_bias is None else weights.route_bias[heads],
                           gain_bias=weights.gain_bias[heads],
                           v_W=weights.v_W[first * width:last * width])


def check_state(routing, state, context):
    # Validate the entire state before any view can advance a prefix of it.
    width = context.value_width
    expected = (context.batch, context.write_heads, routing.topology.N, width + 1)
    if state.shape != expected or state.device != context.device:
        raise ValueError(f"expected continuation state {expected} on {context.device}, "
                         f"got {state.shape} on {state.device}")
    state.format.check(format_of(routing.topology, order=state.format.order,
                                 batch_heads=context.batch * context.write_heads, d_v=width))


def head_first(layer, context, shape, x, weights, state):
    """Project once after every head has completed the prompt."""
    if shape.steps == 1 and (shape.block_sequences, shape.block_heads) == (context.batch, context.write_heads):
        vectors = step(layer, x, weights, state)
    else:
        vectors = _assemble(layer, context, shape, x, weights, state)
    return layer.o_proj.project(vectors.flatten(2)) if context.output == "full" else vectors


def _assemble(layer, context, shape, x, weights, state):
    width = context.value_width
    out = x.new_empty((context.batch, context.length, context.write_heads, width), dtype=torch.bfloat16)
    bounds = shape.bounds(context.length)
    for block in shape.blocks(context.batch, context.write_heads):
        batch, heads = slice(*block.batch), slice(*block.heads)
        live = None if state is None else state._view(block.batch, block.heads)
        if live is None and shape.steps > 1:
            live = dense_state(layer.routing.topology, order=layer.routing.layout().preferred_order,
                               batch=batch.stop - batch.start, write_heads=heads.stop - heads.start,
                               d_v=width, device=x.device)
        for start, end in bounds:
            _block_step(layer, x, weights, block, start, end, live, out=out[batch, start:end, heads])
        del live
    return out


def token_first(layer, context, shape, x, weights, state):
    """Project each completed token range while retaining the state of all heads."""
    if shape.steps == 1:
        # With one range both orders visit the same blocks and need no private continuation.
        return head_first(layer, context, shape, x, weights, state)
    width, full = context.value_width, context.output == "full"
    blocks = shape.blocks(context.batch, context.write_heads)
    live = state if state is not None else dense_state(
        layer.routing.topology, order=layer.routing.layout().preferred_order,
        batch=context.batch, write_heads=context.write_heads, d_v=width, device=x.device)
    out = (torch.empty_like(x, memory_format=torch.contiguous_format) if full
           else x.new_empty((context.batch, context.length, context.write_heads, width), dtype=torch.bfloat16))
    for start, end in shape.bounds(context.length):
        if full and len(blocks) == 1:
            vectors = _block_step(layer, x, weights, blocks[0], start, end, live)
        else:
            vectors = (x.new_empty((context.batch, end - start, context.write_heads, width), dtype=torch.bfloat16)
                       if full else out[:, start:end])
            for block in blocks:
                target = vectors[slice(*block.batch), :, slice(*block.heads)]
                view = live._view(block.batch, block.heads)
                _block_step(layer, x, weights, block, start, end, view, out=target)
                del target
        if full:
            layer.o_proj.project(vectors.flatten(2), out[:, start:end])
        del vectors
    return out


def _block_step(layer, x, weights, block, start, end, state, *, out=None):
    part = x[slice(*block.batch), start:end]
    return step(layer, part, block_weights(weights, block, layer.op_d_v), state, out=out)


def step(layer, x: torch.Tensor, weights: ProducerWeights, state, *, out=None):
    routes, values, masks, density = produce_prefill(x, layer.routing, weights, whole_tiles=True)
    if out is None:
        out = values.new_empty((x.shape[0], x.shape[1], routes.write_heads, layer.op_d_v), dtype=torch.bfloat16)
    return _prefill_into(routes, values, masks, density, state=state, out=out,
                         order=layer.routing.layout().preferred_order)
