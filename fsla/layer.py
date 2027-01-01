# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""FSLA parameters, continuation ownership and inference dispatch."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn

from fsla._state import DenseState, FSLAState, dense_state
from fsla.execution.context import ExecutionContext, context_of
from fsla.execution.prefill import execute
from fsla.execution.selectors import default_execution
from fsla.execution.strategies import ExecutionStrategy
from fsla.execution.training import train_prefill
from fsla.ops.decode import run_step
from fsla.ops.prefill import op_value_width
from fsla.ops.produce import produce_decode, require_bf16_hidden
from fsla.ops.validation import BackwardNotImplemented, requires_backward
from fsla.projections import Projection, assigned_weight
from fsla.routing.producer import Routing, _init_packed_router
from fsla.routing.projection import ProducerWeights
from fsla.routing.side_gain import init_side_gain_bias

__all__ = ["FSLA", "LayerContinuation"]


@dataclass(frozen=True)
class LayerContinuation:
    """A live state advances in place. An absent state requests stateless execution."""

    state: FSLAState | None = None


def _unpack_continuation(continuation):
    if continuation is None:
        return None
    if not isinstance(continuation, LayerContinuation):
        raise TypeError(f"FSLA.forward expects a LayerContinuation, got {type(continuation).__name__}")
    if continuation.state is not None and not isinstance(continuation.state, FSLAState):
        raise TypeError("LayerContinuation.state must be an FSLAState or None")
    return continuation.state


class FSLA(nn.Module):
    """Factored sparse linear attention. The execution selector runs once per prefill."""

    def __init__(
        self,
        routing: Routing,
        *,
        hidden_size: int,
        num_heads: int,
        d_v: int = 64,
        execution: Callable[[ExecutionContext], ExecutionStrategy] = default_execution,
    ) -> None:
        super().__init__()
        if not isinstance(routing, Routing):
            raise TypeError(
                "FSLA's first argument is the declared routing, a fsla.Routing -- got "
                f"{type(routing).__name__}. The routing is data the layer compiles into its producer; a "
                "callable feature map is not taken (docs/specs/interface/bundle.md).")
        if type(d_v) is not int or d_v < 1:
            raise ValueError(f"d_v must be a positive exact int, got {d_v!r}")
        if not callable(execution):
            raise TypeError("execution must be a callable returning an ExecutionStrategy")
        self.execution = execution
        for name, value in (("hidden_size", hidden_size), ("num_heads", num_heads)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive exact int, got {value!r}")
        columns = routing.columns()

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.read_terms = routing.read_terms
        self.d_v = d_v
        #: THE OP'S VALUE WIDTH: d_v rounded up to the op's 8-channel piece
        #: (docs/specs/interface/two-contracts.md#unaligned-edge)
        self.op_d_v = op_value_width(d_v)
        self.routing = routing

        #: Gain columns follow the routing logits in write then read-term order.
        route = torch.empty(num_heads, columns, hidden_size, dtype=torch.float32)
        _init_packed_router(route)
        self.route_W = nn.Parameter(route.bfloat16())
        del route
        #: ONE BIAS A COLUMN: `route_bias` the routing columns' alone, `gain_bias` the gain columns' only bias
        if routing.bias:
            self.route_bias = nn.Parameter(torch.zeros(num_heads, columns - routing.gain_columns, dtype=torch.float32))
        else:
            self.register_parameter("route_bias", None)
        gain_bias = 0.0 if routing.gain_bias_init is None else init_side_gain_bias(routing.gain_bias_init)
        gains = torch.full((num_heads, routing.gain_columns), gain_bias, dtype=torch.float32)
        if routing.gain_columns:
            self.gain_bias = nn.Parameter(gains)
        else:
            self.register_buffer("gain_bias", gains)
        self.v_proj = Projection(hidden_size, num_heads, d_v, self.op_d_v, value=True)
        self.o_proj = Projection(hidden_size, num_heads, d_v, self.op_d_v, value=False)

    def _apply(self, fn, recurse=True):
        """Keep the native mixed precision on moves and casts. Explicit double precision serves the reference."""
        native = {}
        for param in (self.route_W, self.v_proj.weight, self.o_proj.weight, self.route_bias, self.gain_bias):
            if param is not None:
                dtype = torch.float32 if param is self.route_bias or param is self.gain_bias else torch.bfloat16
                native[id(param)] = dtype
                if param.grad is not None:
                    native[id(param.grad)] = dtype

        def move(tensor):
            result = fn(tensor)
            dtype = native.get(id(tensor))
            if dtype is None or result.dtype in (dtype, torch.float64):
                return result
            return tensor.to(device=result.device, dtype=dtype)

        return super()._apply(move, recurse=recurse)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        if local_metadata.get("assign_to_params_buffers"):
            for name in ("route_W", "route_bias", "gain_bias"):
                parameter, source = getattr(self, name), state_dict.get(prefix + name)
                if parameter is not None and isinstance(source, torch.Tensor):
                    if name == "gain_bias" and not self.routing.gain_columns:
                        source = source.detach()
                    state_dict[prefix + name] = assigned_weight(source, parameter.dtype)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def new_state(self, batch: int, device) -> DenseState:
        """A zeroed state with the storage order preferred by this layer’s producer."""
        return dense_state(self.routing.topology, order=self.routing.layout().preferred_order,
                           batch=batch, write_heads=self.num_heads, d_v=self.op_d_v, device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        continuation: LayerContinuation | None = None,
    ) -> tuple[torch.Tensor, LayerContinuation]:
        """Map BF16 hidden states to BF16 outputs and return the caller's continuation."""
        state = _unpack_continuation(continuation)
        if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 3:
            raise ValueError("FSLA expects hidden states shaped [batch, tokens, hidden]")
        if self.training and state is not None:
            raise BackwardNotImplemented("Training takes no supplied continuation. Use eval mode for stateful inference.")
        if hidden_states.shape[1] == 1 and state is not None:
            y = self._decode(hidden_states, state, output="full")
        else:
            y, _ = self._prefill(hidden_states, state, output="full")
        return y, LayerContinuation(state=state)

    def _check_call(self, x: torch.Tensor, output: str) -> None:
        require_bf16_hidden(x)
        if output not in ("full", "projected"):
            raise ValueError(f"unknown output boundary {output!r}")
        if output == "full" and self.o_proj.weight.device != x.device:
            raise ValueError(f"output projection is on {self.o_proj.weight.device}, hidden states are on {x.device}")
        if output == "full" and self.o_proj.weight.dtype != torch.bfloat16:
            raise TypeError("FSLA inference requires torch.bfloat16 output projection weights")
        if not self.training and output == "full" and requires_backward(self.o_proj.weight):
            raise BackwardNotImplemented("FSLA inference has no reverse pass. Run under torch.no_grad().")

    def _decode(self, x: torch.Tensor, state, *, output: str) -> torch.Tensor:
        """The token producer and dependent decode run on the caller's stream."""
        self._check_call(x, output)
        routes, values = produce_decode(x, self.routing, self._weights(x))
        out, _ = run_step(routes, values, state, dependent=True)
        return self.o_proj.project(out.flatten(2)) if output == "full" else out

    def _prefill(self, x: torch.Tensor, state, *, output: str):
        self._check_call(x, output)
        if self.training:
            if state is not None or not x.is_cuda:
                raise BackwardNotImplemented("Training requires stateless CUDA prefill. Use eval mode for inference.")
            return train_prefill(self, context_of(self, x, stateful=False, output=output), x), None
        context = context_of(self, x, stateful=state is not None, output=output)
        return execute(self, context, x, state), state

    def _weights(self, x: torch.Tensor) -> ProducerWeights:
        """The producer reads the parameters directly. The fp64 reference widens them when requested."""
        route, value = self.route_W, self.v_proj.weight
        if x.dtype == torch.float64:
            route, value = route.double(), value.double()
        return ProducerWeights(route_W=route, route_bias=self.route_bias, gain_bias=self.gain_bias, v_W=value)
