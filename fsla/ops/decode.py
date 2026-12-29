# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Single-token validation, capture-safe scratch and prepared decode launches."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from weakref import WeakKeyDictionary

import torch

from fsla._state import FSLAState, stored_width
from fsla.operands.factors import RouteFactors
from fsla.ops._ext import call_passes, device_index, extension
from fsla.ops.constants import READOUT_EPS
from fsla.ops.descriptor import Descriptor, _decode_descriptor
from fsla.ops.prefill import VALUE_PIECE
from fsla.ops.trace import span
from fsla.ops.validation import refuse_backward

#: The widest stored value row served by the decode arms.
MAX_VALUE_WIDTH = 128


#: a joint row's columns past its channels: the mass, then the pad that keeps a row whole in the kernel's four-wide adds
ROW_PAD = 4


def arms() -> list[list[int]]:
    """The arms this binary carries, a row an arm in the order of the family's key (csrc/fsla/src/decode/blackwell/arms.bzl):
    the stored value width, depth and stamp level."""
    return [list(row) for row in extension().fsla_decode_arms()]


@dataclass(slots=True)
class DecodeScratch:
    """Per-sequence scratch, allocated once and reused across steps.

    Both are zeroed exactly once here: a head's last CTA to arrive clears its row and its count, so no ``memset`` launch ever
    stands between two decode steps and the whole step stays capturable in a CUDA graph (docs/specs/kernels/decode.md).
    """

    #: `[B H_w, DV + ROW_PAD]` fp32, a write head's JOINT ROW: its channels' sums, then its mass, added into by every CTA that
    #: shares the head (a head one CTA holds is finished from that CTA's own sums).
    joint: torch.Tensor
    #: `[B H_w]` int32, the CTAs that have added into a head's row this step.
    arrivals: torch.Tensor

    @staticmethod
    def build(write_heads: int, channels: int, device) -> DecodeScratch:
        """``write_heads`` the call's ``B H_w``, ``channels`` the state's stored width ``DV``."""
        return DecodeScratch(joint=torch.zeros(write_heads, channels + ROW_PAD, dtype=torch.float32, device=device),
                             arrivals=torch.zeros(write_heads, dtype=torch.int32, device=device))


# Scratch follows state ownership. Cold graph allocations remain private to capture.
_SCRATCH: WeakKeyDictionary = WeakKeyDictionary()


def descriptor_of(routes, values, state, *, stamp=0):
    """THE STEP'S DESCRIPTOR, from what the step is handed: the declaration, the value width, the term count, the state's level
    order, ``B H_w`` and the device. Memoized by the call
    (:func:`fsla.ops.descriptor._decode_descriptor`): after a call's first, a host dictionary lookup, no
    device memory read and no allocation, which keeps the step capturable."""
    device = device_index(routes.device)
    return _decode_descriptor(routes.topology.padded_widths, values.shape[-1], routes.read_terms, state.format.order,
                              routes.batch * routes.write_heads, device, stamp)


def _acquire(state, descriptor, write_heads: int, channels: int, device):
    """Reuse eager scratch. Zeroing captured on a cold miss executes only on replay, so it stays private."""
    held = _SCRATCH.get(state)
    if held is not None and descriptor in held:
        return held[descriptor], False
    with span("scratch"):
        made = DecodeScratch.build(write_heads, channels, device)
    if torch.device(device).type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return made, False
    return made, True


def scratch(state, descriptor, write_heads: int, channels: int, device):
    """Explicitly warm scratch for a prepared launch outside the stopwatch."""
    held, publish = _acquire(state, descriptor, write_heads, channels, device)
    if publish:
        _SCRATCH.setdefault(state, {})[descriptor] = held
    return held


def backing(state, routes, values):
    """The state's own plane, which the kernel updates in place, after the state checks the step against its format."""
    with span("backing"):
        return state._entry(routes, d_v=values.shape[-1])


def prepare(routes, values, state, *, stamp=0):
    """Bind reusable scratch and the state plane to the selected descriptor."""
    plane = backing(state, routes, values)
    descriptor = descriptor_of(routes, values, state, stamp=stamp)
    held = scratch(state, descriptor, routes.batch * routes.write_heads, stored_width(values.shape[-1]), routes.device)
    return descriptor, held, plane


@dataclass(frozen=True, slots=True)
class DecodeLaunch:
    """One prepared token, reusable by the kernel timing boundary."""

    descriptor: Descriptor
    scratch: DecodeScratch
    state_plane: torch.Tensor
    read: tuple[torch.Tensor, ...]
    write: tuple[torch.Tensor, ...]
    read_scale: tuple[torch.Tensor, ...]
    write_scale: tuple[torch.Tensor, ...]
    v: torch.Tensor


def build_launch(descriptor, routes, values, plane, held):
    """Bind the supplied values, stored rows and scales directly for native validation."""
    with span("build_launch"):
        return DecodeLaunch(
            descriptor=descriptor, scratch=held, state_plane=plane,
            read=tuple(block.data for block in routes.read), write=tuple(block.data for block in routes.write),
            read_scale=routes.scales("read"), write_scale=routes.scales("write"), v=values)


def step(
    launch: DecodeLaunch,
    *,
    ctas: int | None = None,  #: reserved: geometry checks force distinct grid sizes for identical operands
    dependent: bool = False,
) -> torch.Tensor:
    """THE STEP, in ONE launch, in place on ``launch.state_plane``: ``y`` bf16 ``[B, 1, H_w, d_v]`` over the write
    heads (docs/specs/kernels/decode.md)."""
    scratch = launch.scratch
    # The caller orders consecutive steps. A continuation can be dropped as soon
    # as this step is enqueued, even if its buffers were allocated on another stream.
    if launch.state_plane.is_cuda:
        stream = torch.cuda.current_stream(launch.state_plane.device)
        launch.state_plane.record_stream(stream)
        scratch.joint.record_stream(stream)
        scratch.arrivals.record_stream(stream)
    y = torch.empty_like(launch.v)
    run = partial(extension().decode, y, launch.state_plane, scratch.joint, scratch.arrivals, list(launch.read),
                  list(launch.write), list(launch.read_scale), list(launch.write_scale), launch.v, READOUT_EPS, ctas or 0,
                  list(launch.descriptor.words), dependent)
    with span("step"):
        call_passes(launch.descriptor, run)
    return y


def validate_context(routes, values, state) -> None:
    """Validate the token and gradient contract before selecting a kernel."""
    if type(routes) is not RouteFactors:
        raise TypeError(f"decode_step's first argument must be a RouteFactors bundle, got {type(routes).__name__}")
    if routes.tokens != 1:
        raise ValueError(f"the decode step consumes exactly one token, got T={routes.tokens}")
    if not routes.compact:
        raise ValueError("decode_step requires compact routing rows [B, P, 1, W] from produce_decode or decode=True")
    if not isinstance(values, torch.Tensor) or values.dtype != torch.bfloat16:
        raise TypeError("the decode step's values are v_proj's output RAW: a bf16 torch.Tensor [B, 1, H_w, d_v] "
                        f"(docs/specs/precision/formats.md), got {getattr(values, 'dtype', type(values).__name__)}")
    expected = (routes.batch, 1, routes.write_heads)
    if values.dim() != 4 or tuple(values.shape[:3]) != expected:
        raise ValueError(f"the decode step's values are [B, 1, H_w, d_v] with [B, 1, H_w]={expected} (a write head's) to "
                         f"match the routing bundle, got {tuple(values.shape)}")
    d_v = values.shape[-1]
    if not VALUE_PIECE <= d_v <= MAX_VALUE_WIDTH or d_v % VALUE_PIECE:
        hint = (" Pad each head's values with zero channels and use the same width for the state."
                if 0 < d_v < MAX_VALUE_WIDTH else "")
        raise ValueError(
            f"decode_step takes a value width d_v that is a multiple of {VALUE_PIECE} up to {MAX_VALUE_WIDTH}, "
            f"got d_v={d_v}.{hint}")
    if values.device != routes.device:
        raise ValueError(f"the values are on {values.device} but the routing bundle is on {routes.device}")
    if not isinstance(state, FSLAState):
        raise TypeError(f"the decode step's state is a fsla.FSLAState (fsla.dense_state(...), or a layer's new_state), got "
                        f"{type(state).__name__}")
    if state.shape[:2] != (routes.batch, routes.write_heads):
        raise ValueError(f"decode_step needs state [B, H_w]={(routes.batch, routes.write_heads)} to match the routing "
                         f"bundle, got {state.shape[:2]}")
    refuse_backward(routes, values, operation="decode")


def decode_step(routes, values, state):
    """Advance the state in place and return the token output and the same state.

    Routing digits must have shape [B, P, 1, W]. Use produce_decode or RouteFactors.from_levels(..., decode=True).
    Values are raw bf16 ``[B, 1, H_w, d_v]`` with ``d_v`` a multiple of 8 through 128. The state must
    match the routing, batch, write heads and value width.
    """
    return run_step(routes, values, state, dependent=False)


def run_step(routes, values, state, *, dependent):
    """Only the layer chains this launch to its token producer on the same stream."""
    validate_context(routes, values, state)
    plane = backing(state, routes, values)
    descriptor = descriptor_of(routes, values, state)
    writers = routes.batch * routes.write_heads
    held, publish = _acquire(state, descriptor, writers, stored_width(values.shape[-1]), routes.device)
    output = step(build_launch(descriptor, routes, values, plane, held), dependent=dependent)
    if publish:
        _SCRATCH.setdefault(state, {})[descriptor] = held
    return output, state
