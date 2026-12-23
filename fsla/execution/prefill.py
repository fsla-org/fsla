# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Execute a resolved prefill without consulting the selector."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from fsla._state import dense_state, format_of
from fsla.engine.facts.call import refuse_backward
from fsla.execution.strategies import HeadBlock, TokenFirst, _Execution
from fsla.interface import prefill
from fsla.ops.produce import ProducerWeights
from fsla.routing.producer import Routing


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


@dataclass(frozen=True, slots=True)
class Prefill:
    """Operations and layout shared across every head block and token range."""

    routing: Routing
    produce: Callable
    project: Callable

    def run(self, execution: _Execution, x, weights, state):
        context, plan = execution.context, execution.plan
        if state is not None:
            self._check_state(state, context)
        full = context.output == "full"
        if plan.steps == 1 and plan.block_sequences == plan.batch and plan.block_heads == plan.heads:
            y = self._step(x, weights, state)
        elif isinstance(execution.strategy, TokenFirst) and plan.steps > 1:
            return self._token_first(plan, x, weights, state, context.value_width, full)
        else:
            y = self._head_first(plan, x, weights, state, context.value_width)
        return self.project(y.flatten(2), x.dtype) if full else y

    def _check_state(self, state, context):
        # Validate the entire state before any view can advance a prefix of it.
        width = context.value_width
        expected = (context.batch, context.write_heads, self.routing.topology.N, width + 1)
        if state.shape != expected or state.device != context.device:
            raise ValueError(f"expected continuation state {expected} on {context.device}, "
                             f"got {state.shape} on {state.device}")
        state.format.check(format_of(self.routing.topology, batch_heads=context.batch * context.write_heads, d_v=width))

    def _head_first(self, plan, x, weights, state, width):
        out = x.new_empty((plan.batch, plan.length, plan.heads, width), dtype=torch.bfloat16)
        bounds = plan.bounds()
        for block in plan.blocks():
            batch, heads = slice(*block.batch), slice(*block.heads)
            live = None if state is None else state._view(block.batch, block.heads)
            if live is None and plan.steps > 1:
                live = dense_state(self.routing, batch=batch.stop - batch.start, write_heads=heads.stop - heads.start,
                                   d_v=width, device=x.device)
            for start, end in bounds:
                out[batch, start:end, heads] = self._block_step(x, weights, block, start, end, live, width)
            del live
        return out

    def _token_first(self, plan, x, weights, state, width, full):
        blocks = plan.blocks()
        live = state if state is not None else dense_state(
            self.routing, batch=plan.batch, write_heads=plan.heads, d_v=width, device=x.device)
        out = (torch.empty_like(x, memory_format=torch.contiguous_format) if full
               else x.new_empty((plan.batch, plan.length, plan.heads, width), dtype=torch.bfloat16))
        for start, end in plan.bounds():
            if full and len(blocks) == 1:
                vectors = self._block_step(x, weights, blocks[0], start, end, live, width)
            else:
                vectors = (x.new_empty((plan.batch, end - start, plan.heads, width), dtype=torch.bfloat16)
                           if full else out[:, start:end])
                for block in blocks:
                    target = vectors[slice(*block.batch), :, slice(*block.heads)]
                    target.copy_(self._block_step(x, weights, block, start, end, live._view(block.batch, block.heads),
                                                  width))
                    del target
            if full:
                out[:, start:end].copy_(self.project(vectors.flatten(2), x.dtype))
            del vectors
        return out

    def _block_step(self, x, weights, block, start, end, state, width):
        part = x[slice(*block.batch), start:end]
        return self._step(part, block_weights(weights, block, width), state)

    def _step(self, x: torch.Tensor, weights: ProducerWeights, state):
        routes, values, masks, density = self.produce(x, weights, whole_tiles=True)
        refuse_backward(routes, values)
        out, _ = prefill(routes, values, masks, density, state=state)
        return out if out.shape[1] == x.shape[1] else out[:, :x.shape[1]]
