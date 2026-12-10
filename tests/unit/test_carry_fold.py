# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S FOLD (csrc/fsla/src/carry/carry_kernel.cuh, docs/specs/kernels/carry.md), on a card: ITS STATE. A stateful
call loads each CTA's box from the state's plane into its folds' accumulators at entry and stores it at exit, so where the
write side's rows are zero (every step adds nothing) the plane handed out is the plane handed in, bit for bit: every
leaf of every box loaded and stored
once, a (leaf, 32-channel group)'s mantissas at the exponent of its largest magnitude and its mass, at either channel
share, for a head of two slices, and where a fold tile is both fold warpgroups'. AND ITS IMAGE: the folds publish their
state each window as bf16 rows in the readout's order (docs/specs/kernels/carry.md#image-publish), so the same call's last
image is every leaf's entry row, rounded to bf16, at its place.

Symbols: ``N`` the state's leaves, ``DV`` the stored width (``d_v`` to its 32-channel group)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tests.unit import test_carry_supply as supply  # noqa: E402

#: the image (docs/specs/kernels/carry.md#image-layout): a 16-byte line, a piece's 8 rows, and the most bytes an image is
#: (the 32-channel share's 64 runs, a row its 4 pieces and its den's)
LINE, PIECE_ROWS, IMAGE = 16, 128, 64 * 11 * 128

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
    stored = -(-dv // 32) * 32
    state_in = _state(leaves, stored, seed=len(name))
    state_out = torch.zeros_like(state_in)
    share, slices = (32 if dv <= 32 else 64), -(-dv // 64)
    boxes = max(1, leaves // (2 * 128 * 128 // share))
    dump = torch.zeros(boxes * slices, supply.RINGS + 1, IMAGE, dtype=torch.uint8, device="cuda")
    num = torch.zeros(1, tokens, G, dv, device="cuda")
    den = torch.zeros(1, tokens, G, device="cuda")
    descriptor = list(supply._descriptor(widths, G, tokens, dv, stateful=1).words)
    operands = (tensors, slots, [p.cuda() for p in planes["read"]], [p.cuda() for p in planes["write"]],
                [s.cuda() for s in planes["scales"]], widths, planes["values"].cuda(), density, order[-1], order,
                state_in, state_out, workspace, num, den, descriptor, dump)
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
    _image_is_the_entry_state(name, read_plan(workspace), widths, state_in, stored, share, boxes, dump[:, supply.RINGS].cpu())


def _bits(extent: list[int]) -> list[int]:
    return [e.bit_length() - 1 for e in extent]


def _fields(bits: list[int]) -> tuple[list[int], int]:
    """A tile's place fields (the kernel's ``tile_fields``): its batch level -- the last of at least 4 bits, or of the whole
    tile's under 16 leaves; the first level where none is -- lowest, the other levels above it, the last lowest."""
    need = min(4, sum(bits))
    batch = max((level for level in range(len(bits)) if bits[level] >= need), default=0)
    at, below = [0] * len(bits), bits[batch]
    for level in reversed(range(len(bits))):
        if level != batch:
            at[level], below = below, below + bits[level]
    return at, batch


def _image_rows(plan: dict, widths: list[int], box: int, share: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A box's leaves, in the state's order (the levels as declared here), and where each one's row starts in the image, in
    bytes. The readout's order: a leaf's PLACE is its read tile among the box's (the last level's tiles fastest), then its
    place in the tile. A RUN is 16 places; in its run a place's row is at the column a readout step's batch load hands its
    digit (a line's byte ``4 t + j`` the column ``2 t + (j & 1) + 8 (j >> 1)``), a line a row, rows 8-15 a line past rows
    0-7's pieces. A row is skewed by the bits 1 to 3 of its digit on the FOLD'S batch level that lie above a run."""
    levels, extent = len(widths), plan["box"]
    start, rest = [0] * levels, box
    for level in reversed(range(levels)):
        count = widths[level] // extent[level]
        start[level], rest = (rest % count) * extent[level], rest // count
    bits = _bits(plan["read_tile"])
    stride, tiles = [0] * levels, 0
    for level in reversed(range(levels)):
        stride[level], tiles = tiles, tiles + (extent[level].bit_length() - 1) - bits[level]
    at, _ = _fields(bits)
    _, fold_batch = _fields(_bits(plan["fold_tile"]))
    grid = torch.cartesian_prod(*[torch.arange(e) for e in extent]).reshape(-1, levels)
    leaf = torch.zeros(grid.shape[0], dtype=torch.long)
    place = torch.zeros(grid.shape[0], dtype=torch.long)
    for level in range(levels):
        x = grid[:, level]
        leaf = leaf * widths[level] + start[level] + x
        place += ((x >> bits[level]) << (stride[level] + sum(bits))) + ((x & ((1 << bits[level]) - 1)) << at[level])
    digit = start[fold_batch] + grid[:, fold_batch]
    skew = torch.zeros_like(place)
    for bit in (1, 2, 3):
        lies = sum(bits) + stride[fold_batch] + bit - bits[fold_batch] if bit >= bits[fold_batch] else at[fold_batch] + bit
        if lies >= 4:
            skew |= ((digit >> bit) & 1) << (bit - 1)
    pieces = share * 2 // LINE + 1
    run_bytes, half = (2 * pieces + 1) * PIECE_ROWS, pieces * PIECE_ROWS + LINE
    low = place & 15
    column = (low >> 2) * 2 + (low & 1) + (low & 2) * 4
    return leaf, (place >> 4) * run_bytes + (column >> 3) * half + ((column & 7) + skew) * LINE


def _image_is_the_entry_state(name: str, plan: dict, widths: list[int], state_in: torch.Tensor, stored: int, share: int,
                              boxes: int, images: torch.Tensor) -> None:
    """Each CTA's image (its record's last region) against the entry state: a leaf's row is its slice's channels rounded
    to bf16, an 8-channel piece a 16-byte line, a row's pieces ``PIECE_ROWS`` lines apart, and after them its DEN's piece:
    the leaf's mass rounded to bf16 in its first column (every column at the 32-channel share), slice 0's alone; no two rows
    share a line."""
    from fsla.ops.state_format import decode_pages

    pages = decode_pages(state_in.cpu(), stored).reshape(-1, stored + 1)
    values, mass = pages[:, :stored], pages[:, stored]
    pieces = share * 2 // LINE
    for cta in range(images.shape[0]):
        slice_, box = divmod(cta, boxes)
        leaf, row = _image_rows(plan, widths, box, share)
        at = row[:, None] + torch.arange(pieces + 1)[None, :] * PIECE_ROWS
        assert at.unique().numel() == at.numel() and int(at.max()) + LINE <= IMAGE, (name, plan, cta, "two rows on a line")
        den_at, at = at[:, pieces], at[:, :pieces]
        got = images[cta][(at[:, :, None] + torch.arange(LINE)[None, None, :]).reshape(leaf.shape[0], -1)]
        want = torch.zeros(leaf.shape[0], share)
        have = values[leaf, slice_ * 64:slice_ * 64 + share]
        want[:, :have.shape[1]] = have
        want = want.to(torch.bfloat16).view(torch.int16).reshape(-1, share).contiguous().view(torch.uint8)
        want = want.reshape(-1, share * 2)
        assert want.any(1).float().mean() > 0.5, (name, cta, "the entry state is mostly zero: the check compares little")
        differ = (got != want).any(1).nonzero()
        assert differ.numel() == 0, (name, plan, cta, differ.shape[0], leaf[differ[:4, 0]].tolist(),
                                     row[differ[:4, 0]].tolist())
        columns = 1 if share == 64 else 8
        den = images[cta][den_at[:, None] + torch.arange(2 * columns)[None, :]]
        held = (mass[leaf] if slice_ == 0 else torch.zeros(leaf.shape[0])).to(torch.bfloat16).view(torch.int16)
        held = held.reshape(-1, 1).expand(-1, columns).contiguous().view(torch.uint8).reshape(-1, 2 * columns)
        differ = (den != held).any(1).nonzero()
        assert differ.numel() == 0, (name, plan, cta, "den", differ.shape[0], leaf[differ[:4, 0]].tolist())
