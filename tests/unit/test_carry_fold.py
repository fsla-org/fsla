# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S FOLD (csrc/fsla/src/carry/carry_kernel.cuh, docs/specs/kernels/carry.md), on a card: ITS STATE. A stateful
call loads each CTA's box from the state's plane into its folds' accumulators at entry and stores it at exit, so where the
write side's rows are zero (every step adds nothing) the plane handed out is the plane handed in, bit for bit: every
leaf of every box loaded and stored
once, a (leaf, 32-channel group)'s mantissas at the exponent of its largest magnitude and its mass, at either channel
share, for a head of two slices, and where a fold tile is both fold warpgroups'.

Symbols: ``N`` the state's leaves, ``DV`` the stored width (``d_v`` to its 32-channel group)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tests.unit import test_carry_supply as supply  # noqa: E402

pytestmark = pytest.mark.cuda

#: the cells: a name, the levels' digits, the write side's kinds and each read head's, the tokens, the value width, a
#: sparse level's live digits a token, and whether the carry runs on a fold tile both fold warpgroups share
CELLS = [
    ("a 64-channel share", [64, 64], "sd", ("ds",), 2048, 64, 8, False),
    ("a 32-channel share", [64, 64], "sd", ("ds",), 2048, 32, 8, False),
    ("a head of two slices, the second of 32 channels", [64, 64], "sd", ("ds",), 2048, 96, 8, False),
    ("the design's levels", [256, 256], "sd", ("ds",), 2048, 64, 4, False),
    ("three levels", [16, 16, 16], "sdd", ("dds",), 2048, 64, 4, False),
    ("a fold tile both warpgroups share", [64, 64], "dd", ("dd",), 2048, 64, 4, True),
    ("a state of one box", [16, 16], "sd", ("ds",), 2048, 64, 4, False),
    ("one level", [256], "d", ("d",), 2048, 64, 4, False),
    ("a state under a block's leaves", [16], "d", ("d",), 2048, 32, 4, False),
]


def _state(leaves: int, stored: int, seed: int) -> torch.Tensor:
    """A drawn state's plane, uint8 ``[1, N / 16, page bytes]``: values of every magnitude, whole leaves and whole
    channel groups of zeros among them, each leaf's mass."""
    from fsla.ops.state_format import encode_pages

    gen = torch.Generator().manual_seed(seed)
    logical = torch.randn(1, leaves // 16, 16, stored + 1, generator=gen)
    logical[..., :stored] *= torch.exp2(torch.randint(-40, 40, (1, leaves // 16, 16, 1), generator=gen).float())
    logical[..., :stored].view(1, leaves // 16, 16, stored // 32, 32)[
        torch.rand(1, leaves // 16, 16, stored // 32, generator=gen) < 0.1] = 0.0
    logical[torch.rand(1, leaves // 16, 16, generator=gen) < 0.05] = 0.0
    return encode_pages(logical).cuda()


@pytest.mark.parametrize("name, widths, write, read, tokens, dv, live, shared", CELLS, ids=[c[0] for c in CELLS])
def test_a_call_whose_writes_are_zero_hands_its_entry_state_back_bit_for_bit(name, widths, write, read, tokens, dv, live,
                                                                               shared):
    from fsla.ops._ext import extension
    from fsla.ops.carry_plan import plan_workspace, present_masks, read_plan

    G, levels, order = len(read), len(widths), list(range(len(widths)))
    masks, density, _, planes = supply._call(widths, write, read, tokens, dv, live)
    #: the write side's rows zero: every coefficient is zero, so the folds' steps run on real slots and add nothing
    planes["write"] = [torch.zeros_like(p) for p in planes["write"]]
    tensors, slots, masked = present_masks(masks)
    workspace = plan_workspace(widths, masked, (G, 1), tokens, "cuda")
    leaves = 1
    for w in widths:
        leaves *= w
    state_in = _state(leaves, -(-dv // 32) * 32, seed=len(name))
    state_out = torch.zeros_like(state_in)
    num = torch.zeros(1, tokens, G, dv, device="cuda")
    den = torch.zeros(1, tokens, G, device="cuda")
    descriptor = list(supply._descriptor(widths, G, tokens, dv, stateful=1).words)
    operands = (tensors, slots, [p.cuda() for p in planes["read"]], [p.cuda() for p in planes["write"]],
                [s.cuda() for s in planes["scales"]], widths, planes["values"].cuda(), density, order[-1], order,
                state_in, state_out, workspace, num, den, descriptor, None)
    if shared:
        extension().carry_plan(tensors, slots, widths, [G, 1], tokens, order[-1], 32 if dv <= 32 else 64, -1, density,
                               workspace, descriptor)
        torch.cuda.synchronize()
        supply._force_fold_tile(workspace, supply._shared_tile(read_plan(workspace), levels), widths, masks, masked,
                                (G, 1), tokens)
        extension().carry_launch(*operands)
    else:
        extension().carry(*operands)
    torch.cuda.synchronize()
    differ = (state_out != state_in).nonzero()
    assert differ.numel() == 0, (name, read_plan(workspace), differ.shape[0], differ[:8].tolist())
