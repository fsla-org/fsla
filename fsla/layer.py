# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""FSLA parameters, continuation ownership and inference dispatch."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from fsla._state import DenseState, dense_state
from fsla.engine.decode_step import run_step
from fsla.execution.context import ExecutionContext, context_of
from fsla.execution.prefill import Prefill
from fsla.execution.strategies import ExecutionStrategy, _select, default_execution
from fsla.interface import BackwardNotImplemented, requires_backward
from fsla.ops.prefill import op_value_width
from fsla.ops.produce import ProducerWeights, produce_decode, produce_prefill
from fsla.projections import Projection
from fsla.routing.decay import validate_decay_source
from fsla.routing.producer import Routing, _init_packed_router
from fsla.routing.side_gain import init_side_gain_bias

if TYPE_CHECKING:
    from fsla._state import FSLAState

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
        decay=None,
        layer_idx: int | None = None,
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
        if decay is not None:
            validate_decay_source(decay, routing.topology, num_heads)

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.read_terms = routing.read_terms
        self.d_v = d_v
        #: THE OP'S VALUE WIDTH: d_v rounded up to the op's 8-channel piece
        #: (docs/specs/interface/two-contracts.md#unaligned-edge)
        self.op_d_v = op_value_width(d_v)
        self.routing = routing
        self.decay = decay
        self.layer_idx = layer_idx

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
        self.gain_bias = nn.Parameter(torch.full((num_heads, routing.gain_columns), gain_bias, dtype=torch.float32))
        self.value_dim = num_heads * d_v
        self.v_proj = Projection(hidden_size, num_heads, d_v, self.op_d_v, value=True)
        self.o_proj = Projection(hidden_size, num_heads, d_v, self.op_d_v, value=False)

        self.last_execution_backend: str | None = None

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
                    state_dict[prefix + name] = source.to(parameter.dtype).contiguous()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    # --- accessors ----------------------------------------------------------

    @property
    def topology(self):
        """The routing topology, the declaration's."""
        return self.routing.topology

    @property
    def head_v_dim(self) -> int:
        return self.d_v

    def new_state(self, batch: int, device) -> DenseState:
        """A zeroed state for ``batch`` sequences of this layer (:func:`fsla.dense_state` over its routing, write heads
        and value width): only a convenience over the constructor."""
        return dense_state(self.routing, batch=batch, write_heads=self.num_heads, d_v=self.op_d_v, device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        continuation: LayerContinuation | None = None,
    ) -> tuple[torch.Tensor, LayerContinuation]:
        """Return hidden outputs and the caller's continuation."""
        state = _unpack_continuation(continuation)
        if self.training:
            raise BackwardNotImplemented("FSLA requires eval mode for inference. Call layer.eval() before forward.")
        if hidden_states.shape[1] == 1 and state is not None:
            y = self._decode(hidden_states, state, output="full")
            backend = "decode"
        else:
            y, _ = self._prefill(hidden_states, state, output="full")
            backend = "prefill"
        self.last_execution_backend = backend
        return y, LayerContinuation(state=state)

    def _decode(self, x: torch.Tensor, state, *, output: str) -> torch.Tensor:
        """The token producer and dependent decode run on the caller's stream."""
        if output not in ("full", "projected"):
            raise ValueError(f"unknown output boundary {output!r}")
        decay = None if self.decay is None else self.decay()
        routes, values = produce_decode(x, self.routing, self._weights(x))
        if requires_backward(values, *routes.tensors(), *(() if decay is None else decay.dials)):
            raise BackwardNotImplemented("FSLA decode has no reverse pass. Run under torch.no_grad().")
        out, _ = run_step(routes, values, state, decay=decay, dependent=True)
        return self.o_proj.project(out.flatten(2), x.dtype) if output == "full" else out

    def _execution(self, x, stateful, output):
        return _select(context_of(self, x, stateful=stateful, output=output), self.execution)

    def _prefill(self, x: torch.Tensor, state, *, output: str):
        if self.decay is not None:
            raise NotImplementedError("FSLA prefill refuses a decay. Pass decay=None.")
        execution = self._execution(x, state is not None, output)
        traversal = Prefill(self.routing, self._produce, self.o_proj.project)
        return traversal.run(execution, x, self._weights(x), state), state

    def _produce(self, x: torch.Tensor, weights: ProducerWeights | None = None, *, whole_tiles: bool = False):
        """One stretch of tokens into the format: ``(routes, values, masks, density)``, from one producer call over the heads
        ``weights`` hold (every head's, the layer's own, where left out), the masks in the prefill's layout and their density.
        The forward's one producer path: each step calls it with its head block's weights."""
        return produce_prefill(x, self.routing, self._weights(x) if weights is None else weights, whole_tiles=whole_tiles)

    def _weights(self, x: torch.Tensor) -> ProducerWeights:
        """The producer reads the parameters directly. The fp64 reference widens them when requested."""
        route, value = self.route_W, self.v_proj.weight
        if x.dtype == torch.float64:
            route, value = route.double(), value.double()
        return ProducerWeights(route_W=route, route_bias=self.route_bias, gain_bias=self.gain_bias, v_W=value)

    def get_stats(self):
        cols = self.head_v_dim + 1  # the mass column is unconditional
        return {
            "d_v": self.head_v_dim,
            "n_heads": self.num_heads,
            "num_chunks": self.topology.N,
            "state_floats": self.num_heads * self.topology.N * cols,
        }

    def state_size(self, sequence_length: int = None, **kwargs) -> int:
        return self.get_stats()["state_floats"]
