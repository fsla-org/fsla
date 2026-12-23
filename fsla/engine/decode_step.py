# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The single-token decode step, its validation and its per-sequence scratch."""
from __future__ import annotations

from weakref import WeakKeyDictionary

import torch

from fsla._state import stored_width
from fsla.engine.plan import DecodeLaunch, DecodeOperands, DecodeWorkspace
from fsla.engine.trace import span
from fsla.ops import decode as bodies
from fsla.ops._ext import device_index
from fsla.ops.prefill import VALUE_PIECE
from fsla.ops.produce import _decode_descriptor

#: ONE scratch per sequence: state -> {descriptor: DecodeScratch}, weak on the state so a dropped sequence drops its
#: buffers and two live sequences never share one (the owner, 2026-11-27: the scratch is decode's implementation, which
#: the caller does not own, so the state's interface holds none of it).
_SCRATCH: WeakKeyDictionary = WeakKeyDictionary()


def descriptor_of(routes, values, state, *, stamp=0):
    """THE STEP'S DESCRIPTOR, from what the step is handed: the declaration, the value width, the term count, the state's level
    order, ``B H_w`` and the device. Memoized by the call
    (:func:`fsla.ops.produce._decode_descriptor`): after a call's first, a host dictionary lookup, no
    device memory read and no allocation, which keeps the step capturable."""
    device = device_index(routes.device)
    return _decode_descriptor(routes.aligned_topology, values.shape[-1], routes.read_terms, state.format.order,
                              routes.batch * routes.write_heads, device, stamp)


def scratch(state, descriptor, write_heads: int, channels: int, device):
    """Reuse eager scratch. Zeroing captured on a cold miss executes only on replay, so it stays private."""
    held = _SCRATCH.get(state)
    if held is not None and descriptor in held:
        return held[descriptor]
    with span("scratch"):
        made = bodies.DecodeScratch.build(write_heads, channels, device)
    if torch.device(device).type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return made
    _SCRATCH.setdefault(state, {})[descriptor] = made
    return made


def backing(state, routes, values):
    """The state's own plane, which the kernel updates in place, after the state checks the step against its format."""
    with span("backing"):
        return state._entry(routes, d_v=values.shape[-1])


def prepare(routes, values, state, *, stamp=0):
    """WHAT A STEP IS HANDED BESIDE ITS OPERANDS: its descriptor, the sequence's scratch (made on its first step and held
    against the state) and the state's plane it updates in place -- ``(descriptor, held, plane)``, the one form of it, which
    a caller that holds a sequence ready before its first step (a timing entry) calls as the step does."""
    descriptor = descriptor_of(routes, values, state, stamp=stamp)
    held = scratch(state, descriptor, routes.batch * routes.write_heads, stored_width(values.shape[-1]), routes.device)
    return descriptor, held, backing(state, routes, values)


def build_launch(descriptor, routes, values, plane, held):
    """The launch's three named parts over the bundle's OWN tile-major rows and scales and the raw values: the descriptor, the
    operands and the workspace (:class:`fsla.engine.plan.DecodeLaunch`)."""
    with span("build_launch"):
        return DecodeLaunch(
            descriptor=descriptor,
            operands=DecodeOperands(
                read=tuple(block.data for block in routes.read), write=tuple(block.data for block in routes.write),
                read_scale=routes.scales("read"),
                write_scale=routes.scales("write"), v=values.contiguous(), state_plane=plane),
            workspace=DecodeWorkspace(scratch=held))


def step(launch, *, dependent=False):
    """Launch a prepared step, updating the state plane in place."""
    with span("step"):
        return bodies.step(launch, dependent=dependent)


def validate_context(routes, values, state, decay) -> None:
    """THE FAST-FAIL, in ONE call: everything a decode step can be refused for before its descriptor is made -- a decay,
    one token, the values' form and extent, the state's type, no gradient. The state's own checks against the call are
    :func:`backing`'s, the contract's the descriptor's."""
    from fsla._state import FSLAState

    #: THE DECAY IS REFUSED BY NAME: it stays in the interface and no v1 call runs it (docs/specs/interface/decay.md)
    if decay is not None:
        raise NotImplementedError(
            f"decode_step refuses a decay (got {type(decay).__name__}): no FSLA v1 call runs a decaying recurrence -- "
            "decay is in the interface and outside the first paper's scope (docs/specs/interface/decay.md). Pass decay=None.")
    if routes.tokens != 1:
        raise ValueError(f"the decode step consumes exactly one token, got T={routes.tokens}")
    if not isinstance(values, torch.Tensor) or values.dtype != torch.bfloat16:
        raise TypeError("the decode step's values are v_proj's output RAW: a bf16 torch.Tensor [B, 1, H_w, d_v] "
                        f"(docs/specs/precision/formats.md), got {getattr(values, 'dtype', type(values).__name__)}")
    expected = (routes.batch, 1, routes.write_heads)
    if values.dim() != 4 or tuple(values.shape[:3]) != expected:
        raise ValueError(f"the decode step's values are [B, 1, H_w, d_v] with [B, 1, H_w]={expected} (a write head's) to "
                         f"match the routing bundle, got {tuple(values.shape)}")
    d_v = values.shape[-1]
    if not VALUE_PIECE <= d_v <= bodies.MAX_VALUE_WIDTH or d_v % VALUE_PIECE:
        hint = (" Pad each head's values with zero channels and use the same width for the state."
                if 0 < d_v < bodies.MAX_VALUE_WIDTH else "")
        raise ValueError(
            f"decode_step takes a value width d_v that is a multiple of {VALUE_PIECE} up to {bodies.MAX_VALUE_WIDTH}, "
            f"got d_v={d_v}.{hint}")
    if values.device != routes.device:
        raise ValueError(f"the values are on {values.device} but the routing bundle is on {routes.device}")
    if not isinstance(state, FSLAState):
        raise TypeError(f"the decode step's state is a fsla.FSLAState (fsla.dense_state(...), or a layer's new_state), got "
                        f"{type(state).__name__}")
    if state.shape[:2] != (routes.batch, routes.write_heads):
        raise ValueError(f"decode_step needs state [B, H_w]={(routes.batch, routes.write_heads)} to match the routing "
                         f"bundle, got {state.shape[:2]}")
    bodies.guard_no_grad((values, *routes.tensors()))


def decode_step(routes, values, state, *, decay=None):
    """Advance the state in place and return the token output and the same state.

    Values are raw bf16 ``[B, 1, H_w, d_v]`` with ``d_v`` a multiple of 8 through 128. The state must
    match the routing, batch, write heads and value width. A decay is refused by name.
    """
    return run_step(routes, values, state, decay=decay, dependent=False)


def run_step(routes, values, state, *, decay, dependent):
    """Only the layer chains this launch to its token producer on the same stream."""
    validate_context(routes, values, state, decay)
    descriptor, held, plane = prepare(routes, values, state)
    return step(build_launch(descriptor, routes, values, plane, held), dependent=dependent), state
