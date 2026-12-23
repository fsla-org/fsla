# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0

"""The T=1 decode family's BODIES: the arms, the scratch, the launch.

The decode step (:mod:`fsla.engine.decode_step`) calls these in order; the function lives there. What is here is one
function per thing that is done.

THE STEP IS ONE LAUNCH. Every per-token operand is folded inside the step kernel from the producer's own views, its
digits balloted into the step's own masks (the step takes none), so there is no operand plane between them
(docs/specs/kernels/decode.md).

FORWARD ONLY. The decode kernels have no backward; the guard below is defence in depth behind the layer's own envelope
check (docs/specs/kernels/decode.md).

THE STATE IS THE DENSE PLANE: every atom of the leaf space is a page of it, in the state's own level order, addressed
by its atom index (docs/specs/state/format.md).

The Blackwell implementation is docs/specs/kernels/decode/blackwell.md. :func:`arms` names the arms this binary carries.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch

from fsla.engine.plan import DecodeLaunch
from fsla.ops._ext import call_passes, extension
from fsla.ops.constants import READOUT_EPS

__all__ = ["MAX_VALUE_WIDTH", "DecodeScratch", "arms", "fold_levels", "guard_no_grad", "step"]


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


def _fold(t: torch.Tensor) -> torch.Tensor:
    """``[B, 1, H, W] -> [B*H, W]`` with ``bh = b * H + h``: the consumer's own order (``h = bh % H`` in the kernel)."""
    B, T, H, W = t.shape
    if T != 1:
        raise ValueError(f"the decode op consumes exactly one token, got T={T}")
    return t.permute(0, 2, 1, 3).reshape(B * H, W).contiguous()


def fold_levels(levels) -> list[torch.Tensor]:
    """The per-level RAW coefficient values, in torch: ``[BH, width_l]`` fp32, each stored u8 digit as its integer, the
    values the step kernel's fold sums and scales. AN ENUMERATED REFERENCE -- ITS ONLY CALLERS ARE GATES: the shipped path
    folds inside the step kernel (docs/specs/kernels/decode.md)."""
    return [_fold(rows).float() for rows in levels]


def guard_no_grad(operands) -> None:
    if not torch.is_grad_enabled():
        return
    if any(t is not None and torch.is_tensor(t) and t.requires_grad for t in operands):
        from fsla.interface import BackwardNotImplemented

        raise BackwardNotImplemented(
            "fsla decode is forward-only: the single-token arm has no reverse pass. Reaching it from a grad-requiring "
            "context would return a tensor with no grad_fn and silently sever the graph (the x.grad-is-None failure "
            "class). Use eval mode / torch.no_grad.")


def step(  #: reserved: ``ctas`` is a gate's forced CTA count (None: the launch's own grid), ``eps`` the readout's constant
    launch: DecodeLaunch, *, ctas: int | None = None, eps: float = READOUT_EPS, dependent: bool = False
) -> torch.Tensor:
    """THE STEP, in ONE launch, in place on ``launch.operands.state_plane``: ``y`` bf16 ``[B, 1, H_w, d_v]`` over the write
    heads (docs/specs/kernels/decode.md)."""
    operands, scratch = launch.operands, launch.workspace.scratch
    # The caller orders consecutive steps. A continuation can be dropped as soon
    # as this step is enqueued, even if its buffers were allocated on another stream.
    if operands.state_plane.is_cuda:
        stream = torch.cuda.current_stream(operands.state_plane.device)
        operands.state_plane.record_stream(stream)
        scratch.joint.record_stream(stream)
        scratch.arrivals.record_stream(stream)
    y = torch.empty_like(operands.v)
    run = partial(extension().decode, y, operands.state_plane, scratch.joint, scratch.arrivals, list(operands.read),
                  list(operands.write), list(operands.read_scale), list(operands.write_scale), operands.v, eps, ctas or 0,
                  list(launch.descriptor.words), dependent)
    call_passes(launch.descriptor, run)
    return y
