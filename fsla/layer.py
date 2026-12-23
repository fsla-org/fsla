# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The FSLA layer: the declared routing, its weights, the producer and the op.

    FSLA(Routing(topology=(...), write=RoutingTerm(...), read=(RoutingTerm(...),)),
         hidden_size=..., num_heads=..., d_v=..., decay=..., layer_idx=...)

The routing is DECLARED (:class:`~fsla.routing.producer.Routing`): data the producer reads. The layer owns every weight the
declaration implies -- the packed routing projection, its bias, the gains' biases, ``v_proj`` and ``o_proj`` -- and one
producer call (:func:`fsla.ops.produce.produce_prefill`) turns a stretch of tokens into the bundle the op takes. ``num_heads``
counts write heads. Each head has one read with one term per tuple in ``routing.read``. The terms share a state and
normalize together, so the output projection has one value vector per head. ``d_v`` is the per-head value width, which
is the LAYER's: it sizes ``v_proj`` and ``o_proj``, and the routing carries no value geometry at all. ``decay`` is a decay
SOURCE (:mod:`fsla.routing.decay`), the slot that decides where the recurrence's forgetting rates come from. Everything else
the layer used to take was either one of those facts spelled out flat, or a launch decision the op makes.

**Continuation is a container the layer owns** (:class:`LayerContinuation`). It drops
``value_conv``/``route_conv`` and the conv-ring half of the old ``(state, conv_rings)``
pair -- they were never reviewed as a mechanism and are
not paper-1 scope. What is left of the pair is one field, ``state``, and the container
exists anyway rather than collapsing back to a bare :class:`~fsla._state.FSLAState`:
future layer-level recurrences become fields on this container, never on the op's, and
the membership rule (docs/specs/state/format.md §7) needs a place to land them.

**Execution backends: two arms, and the choice is STRUCTURAL.** ``'prefill'`` is the
prefill arm through :func:`fsla.prefill` (the planning launch, the carry and the intra): a call its kernels do not
build yet is refused by name (:class:`~fsla.ops._ext.KernelNotBuilt`); ``'decode'`` is the
``T = 1`` sibling kernel, which bypasses selection architecturally (at one token
there is no tile to choose, no split, a statistics population of one) and carries
its own envelope -- BC-blind and general in the topology, so it is never gated on
the prefill matrix.

**THE BUILT ENVELOPE IS THE WHOLE SURFACE** (docs/specs/interface/op.md). Everything outside it
raises: training mode and any grad-bearing call (the backward arrives with the native
backward), a CPU device, decay, a jagged topology, ``d_v != 64``, an unbuilt
``(D, B)``. The layer's own clause is ``self.training``, which
has no meaning for a free function -- reentrant checkpointing runs its first pass under
``torch.no_grad()`` with ``module.training`` still ``True``, and that pass must refuse
too rather than produce a forward no backward can follow.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from fsla._state import DenseState, dense_state, format_of
from fsla.engine.decode_step import run_step
from fsla.engine.facts.call import refuse_backward
from fsla.interface import (
    BackwardNotImplemented,
    prefill,
    requires_backward,
)
from fsla.ops.prefill import op_value_width
from fsla.ops.produce import (
    ProducerWeights,
    produce_decode,
    produce_prefill,
)
from fsla.routing.decay import validate_decay_source
from fsla.routing.producer import Routing, _init_packed_router
from fsla.routing.side_gain import init_side_gain_bias
from fsla.routing.types import LeafMassDecay
from fsla.segmentation import (
    DEFAULT_SEGMENTS,
    ExecutionContext,
    ExecutionStrategy,
    HeadBlock,
    SegmentContext,
    SegmentHandle,
    SegmentPlan,
    SegmentPolicy,
    TokenFirst,
    _legacy_choice,
    _select,
)

if TYPE_CHECKING:
    from fsla._state import FSLAState

__all__ = ["FSLA", "LayerContinuation"]


class _Projection(nn.Linear):
    """A linear with one padded axis in storage and logical per-head widths in checkpoints."""

    def __init__(self, hidden: int, heads: int, width: int, stored: int, *, value: bool) -> None:
        self.heads, self.width, self.stored = heads, width, stored
        self.axis = 0 if value else 1
        self.logical_shape = (heads * width, hidden) if value else (hidden, heads * width)
        shape = (heads * stored, hidden) if value else (hidden, heads * stored)
        super().__init__(shape[1], shape[0], bias=False, dtype=torch.bfloat16)

    def _channels(self, weight: torch.Tensor, width: int) -> torch.Tensor:
        return weight.unflatten(self.axis, (self.heads, width)).narrow(self.axis + 1, 0, self.width)

    def _store(self, source: torch.Tensor, target: torch.Tensor) -> None:
        if self.width != self.stored:
            target.zero_()
        self._channels(target, self.stored).copy_(self._channels(source, self.width))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Draw exactly the logical Linear, including its fan-in and random-number consumption."""
        logical = self.weight.new_empty(self.logical_shape, dtype=torch.float32)
        nn.init.kaiming_uniform_(logical, a=5 ** 0.5)
        self._store(logical, self.weight)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self.width != self.stored:
            key = prefix + "weight"
            logical = self._channels(destination[key], self.stored)
            destination[key] = logical.clone(memory_format=torch.contiguous_format).view(self.logical_shape)

    @torch.no_grad()
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        key = prefix + "weight"
        source = state_dict.get(key)
        if isinstance(source, torch.Tensor):
            if tuple(source.shape) != self.logical_shape:
                error_msgs.append(f"size mismatch for {key}: expected {self.logical_shape}, got {tuple(source.shape)}")
                return
            if self.width != self.stored:
                packed = source.new_empty(self.weight.shape, dtype=self.weight.dtype)
                self._store(source, packed)
                state_dict[key] = packed
            elif local_metadata.get("assign_to_params_buffers"):
                state_dict[key] = source.to(self.weight.dtype).contiguous()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)


@dataclass(frozen=True)
class LayerContinuation:
    """The LAYER's own recurrence bundle -- everything ``FSLA.forward`` needs handed
    back to continue a sequence, and nothing the op already owns.

    ``state`` is the op's state (:class:`~fsla._state.FSLAState`) or ``None``
    for a fresh sequence. It is the only field today; a future layer-level recurrence
    is a field on THIS container, never on the op's state, per the membership rule
    (docs/specs/state/format.md §7): an object holds exactly the recurrences its own
    level introduced.
    """

    state: FSLAState | None = None


def _unpack_continuation(continuation):
    """The op's state out of the pair a forward returns, or ``None``.

    A bare :class:`~fsla.FSLAState` and the retired ``(state, conv_rings)`` tuple are
    both refused by name rather than adopted: :class:`LayerContinuation` is the
    contract in both directions, so accepting a lookalike would make it silently
    optional to carry.
    """
    if continuation is None:
        return None
    if not isinstance(continuation, LayerContinuation):
        raise TypeError(
            "FSLA.forward's `continuation` is a LayerContinuation -- the container a "
            f"previous forward returned -- got {type(continuation).__name__}. A bare "
            "fsla.dense_state() is the OP's half: pass LayerContinuation(state=layer.new_state(batch, device)) "
            "for a fresh sequence, and hand back what forward returned for a "
            "continuation. The old (state, conv_rings) tuple is retired.")
    return continuation.state


class _Unset:
    """Omission is distinct from the explicit legacy choice segments=None."""


_UNSET = _Unset()


class FSLA(nn.Module):
    """Factored sparse linear attention.

    Args:
        routing: the declared routing (:class:`~fsla.routing.producer.Routing`): the
            topology, its activations, the term gains and the projection bias. Data the layer compiles
            into its producer; the weights it implies are the layer's.
        hidden_size / num_heads: the source stream's width and the write heads (the state's, the values' and the
            decay's heads).
        d_v: per-head value width, any from 1. It sizes ``v_proj`` and ``o_proj``; the default is the width the chunk
            matrix is built at. The op takes a whole number of 8-channel pieces, so the producer writes the values at
            ``d_v`` rounded up to 8 (``op_d_v``: zero channels from zero rows of the value projection, in the same pass)
            and ``o_proj`` stores zero columns up to ``op_d_v`` in each head, so the op's ``y`` feeds it as it stands.
            The layer's state is the op's, at ``op_d_v``.
        decay: a decay source (:mod:`fsla.routing.decay`), or ``None`` for a
            non-decaying recurrence. Validated against the topology at construction.
        layer_idx: index into the recurrent cache.
        execution: a selector from immutable `ExecutionContext` to one library `ExecutionStrategy`.
            Each prefill chooses once. A one-token call with a continuation bypasses selection.
            `fsla.max_memory(limit_bytes)` selects by peak working bytes excluding parameters and public I/O.
        segments: a :class:`~fsla.SegmentPolicy` (the most tokens and write heads a step may hold; :func:`fsla.max_tokens`
            makes one), a segment handle (:func:`fsla.max_memory`, or any function from a
            :class:`~fsla.segmentation.SegmentContext` to a policy or ``None``), or ``None`` (one prefill is one op call).
            The default is 64 windows a step of every head, ``SegmentPolicy(max_tokens=65_536)``. The layer's, not the op's:
            the plan of a call is made once (:func:`fsla.segment_plan`), and the layer loops over its head blocks and, in
            each, its token steps, carrying the block's state (docs/specs/interface/segments.md).
    """

    def __init__(
        self,
        routing: Routing,
        *,
        hidden_size: int,
        num_heads: int,
        d_v: int = 64,
        decay=None,
        layer_idx: int | None = None,
        segments: SegmentPolicy | SegmentHandle | None | _Unset = _UNSET,
        execution: Callable[[ExecutionContext], ExecutionStrategy] | _Unset = _UNSET,
    ) -> None:
        super().__init__()
        if not isinstance(routing, Routing):
            raise TypeError(
                "FSLA's first argument is the declared routing, a fsla.Routing -- got "
                f"{type(routing).__name__}. The routing is data the layer compiles into its producer; a "
                "callable feature map is not taken (docs/specs/interface/bundle.md).")
        if type(d_v) is not int or d_v < 1:
            raise ValueError(f"d_v must be a positive exact int, got {d_v!r}")
        if execution is not _UNSET and segments is not _UNSET:
            raise TypeError("choose either execution or segments")
        if execution is not _UNSET and not callable(execution):
            raise TypeError("execution must be a callable returning an ExecutionStrategy")
        self.execution = None if execution is _UNSET else execution
        if segments is _UNSET:
            segments = DEFAULT_SEGMENTS if execution is _UNSET else None
        if segments is not None and type(segments) is not SegmentPolicy and not callable(segments):
            raise TypeError(
                f"segments is a fsla.SegmentPolicy, a segment handle (fsla.max_memory, a function of the call's context "
                f"returning a policy or None), or None; got {type(segments).__name__}"
            )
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
        self.segments = segments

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
        self.v_proj = _Projection(hidden_size, num_heads, d_v, self.op_d_v, value=True)
        self.o_proj = _Projection(hidden_size, num_heads, d_v, self.op_d_v, value=False)

        #: Which kernel the last forward took. A plain attribute, not a buffer:
        #: diagnostic state must not enter a state_dict and must not be cast by
        #: `_apply`. It is PUBLISHED for the measurement guards -- a benchmark process
        #: cannot spy on the call it is timing, and wall-clock cannot tell two arms
        #: apart.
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

    def validate_decode_envelope(self, *operation_inputs) -> None:
        """THE DECODE ARM'S OWN CLAUSE: it is forward-only and has no node.

        The gated decode step is a bare extension call with no autograd node on it, so a
        grad-bearing continuation step would return a tensor whose graph is severed
        and say nothing -- the layer-dispatch autograd gap, on the one path that
        still has it. Training mode alone is enough: reentrant checkpointing runs its
        first pass under `no_grad` with `training` still True, and a decode step
        taken there must refuse too.
        """
        if self.training:
            raise BackwardNotImplemented(
                "the FSLA DECODE arm is forward-only and this layer is in TRAINING "
                "mode. Single-token continuation has no reverse pass -- the two-pass "
                "backward is the chunk arm's -- so call `.eval()` for inference, or "
                "take the prefill arm.")
        if requires_backward(*[t for t in operation_inputs if t is not None]):
            raise BackwardNotImplemented(
                "a FSLA DECODE step carrying a gradient: the single-token arm is "
                "forward-only and has no autograd node, so this would sever the "
                "graph silently. Run under torch.no_grad(), or freeze the operands.")

    def forward(
        self,
        hidden_states: torch.Tensor,
        continuation: LayerContinuation | None = None,
    ) -> tuple[torch.Tensor, LayerContinuation]:
        """``(y, LayerContinuation)`` -- ALWAYS the container. CONTINUATION IS LAYERED.

        ``continuation`` is ``None`` (a stateless call) or the container a previous
        forward returned. The op's state lives on it as ``.state``; a bare
        :class:`~fsla.FSLAState` or the retired ``(state, conv_rings)`` tuple is
        refused by name (docs/specs/interface/continuation.md).
        """
        state = _unpack_continuation(continuation)
        x = hidden_states
        L = x.shape[1]
        decay = None if self.decay is None else self.decay()
        #: one token against a state is a decode step: the state is constructed zeroed, so a step from a fresh one
        #: is the sequence's first token, the same recurrence the prefill computes
        if L == 1 and state is not None:
            projected = self._step(x, state)
            self.last_execution_backend = "decode"
            return projected, LayerContinuation(state=state)

        out, state = self._prefill(x, state, decay, output="full")
        self.last_execution_backend = "prefill"
        return out, LayerContinuation(state=state)

    def _step(self, x: torch.Tensor, state) -> torch.Tensor:
        """ONE DECODED TOKEN WITH NO HOST READ INSIDE: the decoded token (`_decode`) and the output projection,
        ``x [B, 1, hidden]`` to the projected ``[B, 1, hidden]`` -- CUDA-graph capturable: the step builds its
        descriptor on every call (memoized process-wide: no device read after the first).
        """
        out = self._decode(x, state)
        return self._project(out.reshape(x.shape[0], 1, self.num_heads * self.op_d_v), x.dtype)

    def _decode(self, x: torch.Tensor, state) -> torch.Tensor:
        """The decoded token before the output projection: the producer's launch and the decode step, the state
        advanced in place; the op's ``y [B, 1, H, op_d_v]``."""
        decay = None if self.decay is None else self.decay()
        routes, values = produce_decode(x, self.routing, self._weights(x))
        #: decode's envelope is its own -- general in the topology -- so it is never asked the PREFILL matrix's questions.
        self.validate_decode_envelope(values, *routes.tensors(), *(() if decay is None else decay.dials))
        out, _state = run_step(routes, values, state, decay=decay, dependent=True)
        return out

    def _project(self, out: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """The output projection, bf16 operands, in the caller's dtype: ``out`` is the op's ``y`` at ``op_d_v`` a head,
        read as it stands against the weight's zero-padded columns."""
        weight = self.o_proj.weight
        if weight.dtype != torch.bfloat16:
            weight = weight.bfloat16()
        with torch.autocast(out.device.type, enabled=False):
            return nn.functional.linear(out.bfloat16().contiguous(), weight).to(dtype)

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

    def _prefill(self, x: torch.Tensor, state, decay, *, output="projected"):
        """Select before projecting. The projected measurement and the public layer share all step work."""
        execution = self._execution(x, state is not None, output)
        plan = execution.plan
        if state is not None:
            self._check_state(state, execution.context)
        weights = self._weights(x)
        full = output == "full"
        if plan.steps == 1 and plan.block_sequences == plan.batch and plan.block_heads == plan.heads:
            y, state = self._prefill_step(x, weights, state, decay)
        elif isinstance(execution.strategy, TokenFirst) and plan.steps > 1:
            return self._token_first(plan, x, weights, state, decay, full), state
        else:
            y = self._head_first(plan, x, weights, state, decay)
        if full:
            y = self._project(y.flatten(2), x.dtype)
        return y, state

    def _check_state(self, state, context):
        # Validate the entire state before any view can advance a prefix of it.
        expected = (context.batch, self.num_heads, self.routing.topology.N, self.op_d_v + 1)
        if state.shape != expected or state.device != context.device:
            raise ValueError(f"expected continuation state {expected} on {context.device}, "
                             f"got {state.shape} on {state.device}")
        state.format.check(format_of(self.routing.topology, batch_heads=context.batch * self.num_heads, d_v=self.op_d_v))

    def _head_first(self, plan, x, weights, state, decay):
        out = x.new_empty((plan.batch, plan.length, plan.heads, self.op_d_v), dtype=torch.bfloat16)
        bounds = plan.bounds()
        for block in plan.blocks():
            batch, heads = slice(*block.batch), slice(*block.heads)
            live = None if state is None else state._view(block.batch, block.heads)
            if live is None and plan.steps > 1:
                live = dense_state(self.routing, batch=batch.stop - batch.start, write_heads=heads.stop - heads.start,
                                   d_v=self.op_d_v, device=x.device)
            for start, end in bounds:
                out[batch, start:end, heads] = self._block_step(x, weights, block, start, end, live, decay)
            del live
        return out

    def _token_first(self, plan, x, weights, state, decay, full):
        blocks = plan.blocks()
        live = state if state is not None else self.new_state(plan.batch, x.device)
        out = (torch.empty_like(x, memory_format=torch.contiguous_format) if full
               else x.new_empty((plan.batch, plan.length, plan.heads, self.op_d_v), dtype=torch.bfloat16))
        for start, end in plan.bounds():
            if full and len(blocks) == 1:
                vectors = self._block_step(x, weights, blocks[0], start, end, live, decay)
            else:
                vectors = (x.new_empty((plan.batch, end - start, plan.heads, self.op_d_v), dtype=torch.bfloat16)
                           if full else out[:, start:end])
                for block in blocks:
                    target = vectors[slice(*block.batch), :, slice(*block.heads)]
                    target.copy_(self._block_step(x, weights, block, start, end, live._view(block.batch, block.heads),
                                                  decay))
                    del target
            if full:
                out[:, start:end].copy_(self._project(vectors.flatten(2), x.dtype))
            del vectors
        return out

    def _block_step(self, x, weights, block, start, end, state, decay):
        part = x[slice(*block.batch), start:end]
        return self._prefill_step(part, self._block_weights(weights, block), state, self._block_decay(decay, block))[0]

    def _prefill_step(self, x: torch.Tensor, weights: ProducerWeights, state, decay):
        """One step: one stretch of tokens through the producer, over the heads ``weights`` hold, and the op."""
        routes, values, masks, density = self._produce(x, weights, whole_tiles=True)
        refuse_backward(
            routes, values, decay
        )  #: the gradient clause speaks before the descriptor's, so a training call is told why
        out, state = prefill(routes, values, masks, density, state=state, decay=decay)
        return (out if out.shape[1] == x.shape[1] else out[:, :x.shape[1]]), state

    def _block_weights(self, weights: ProducerWeights, block: HeadBlock) -> ProducerWeights:
        """The weights of a head block's write heads: each per-head weight's rows of those heads, ``v_W``'s ``op_d_v`` rows a
        head. A write head's ``route_W`` slice holds the columns of all its read terms."""
        first, last = block.heads
        if (first, last) == (0, self.num_heads):
            return weights
        heads = slice(first, last)
        return ProducerWeights(route_W=weights.route_W[heads],
                               route_bias=None if weights.route_bias is None else weights.route_bias[heads],
                               gain_bias=weights.gain_bias[heads],
                               v_W=weights.v_W[first * self.op_d_v:last * self.op_d_v])

    def _block_decay(self, decay, block: HeadBlock):
        """The decay dials of a head block's write heads."""
        first, last = block.heads
        if decay is None or (first, last) == (0, self.num_heads):
            return decay
        return LeafMassDecay(dials=tuple(dial[first:last] for dial in decay.dials))

    def _segment_context(self, x: torch.Tensor) -> SegmentContext:
        """What a handle is told of this call: the levels' digits, each side's maskable levels (a read level any read term of
        which can make zeros), the batch, the heads per sequence and terms per head, the value width, the device and the
        length."""
        topology = self.routing.topology
        masked = tuple(sum(1 << level for level in range(topology.D) if topology.can_zero(side, level))
                       for side in ("read", "write"))
        #: the ALIGNED widths: a step's bytes are its data's (docs/specs/state/format.md#two-topologies)
        return SegmentContext(widths=tuple(self.routing.topology.padded_widths), masked=masked, batch=x.shape[0],
                              write_heads=self.num_heads, read_terms=self.read_terms, value_width=self.op_d_v,
                              device=x.device, length=x.shape[1])

    def _execution_context(self, x: torch.Tensor, *, stateful: bool, output: str) -> ExecutionContext:
        """Read only declaration, tensor metadata and device properties."""
        from fsla.ops._ext import device_index
        from fsla.ops.window import _window_of

        context = self._segment_context(x)
        layout = self.routing.layout()
        fmt = format_of(self.routing.topology, batch_heads=1, d_v=self.op_d_v)
        props = torch.cuda.get_device_properties(x.device) if x.is_cuda else None
        shared = sum(width for i, width in enumerate(context.widths)
                     if context.masked[0] & (1 << i) and layout.read_support_offsets[i] < 0)
        rows = (1 + self.read_terms) * len(context.widths) - sum(
            len(layout.tied_terms(i)) for i in range(len(context.widths)))
        return ExecutionContext(
            widths=context.widths, masked=context.masked, batch=context.batch, write_heads=context.write_heads,
            read_terms=context.read_terms, value_width=context.value_width, device=context.device, length=context.length,
            logical_widths=tuple(self.routing.topology.widths), hidden_width=self.hidden_size,
            logical_value_width=self.d_v, stored_value_width=fmt.DV, state_bytes_per_head=fmt.atoms_per_bh * fmt.page_bytes,
            input_dtype=x.dtype, output_dtype=x.dtype if output == "full" else torch.bfloat16,
            input_strides=tuple(x.stride()), stateful=stateful, output=output, projection_dtype=self.o_proj.weight.dtype,
            capability=(props.major, props.minor) if props else (0, 0),
            multiprocessors=props.multi_processor_count if props else 0,
            window=_window_of(device_index(x.device)) if x.is_cuda else 0,
            producer_rows=rows, aliased_mask_digits=shared * self.read_terms)

    def _execution(self, x, stateful, output):
        context = self._execution_context(x, stateful=stateful, output=output)
        selector = self.execution
        if selector is None:
            return _select(context, lambda c: _legacy_choice(self.segments, c))
        return _select(context, selector)

    def _segment_plan(self, x: torch.Tensor) -> SegmentPlan:
        """Compatibility inspection for a stateless forward. The executor resolves each invocation independently."""
        return self._execution(x, False, "full").plan

    # --- state accounting (zoology's Hybrid.state_size reads these) ----------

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
