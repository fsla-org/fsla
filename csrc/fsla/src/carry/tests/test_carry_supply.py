# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S SUPPLY (csrc/fsla/src/carry/carry_kernel.cuh, docs/specs/kernels/carry-supply.md), on a card: every slot each
ring's first consumer takes, as the stub consumers record it, against the call's own operands, exactly -- a (tile, window)'s
list is the AND of its side's masks over the tile's digits (a dense level-side every token), compacted in token order, 64
listed tokens a slot; a slot holds its tokens' value lines (the write side's, a row's 16-byte pieces swizzled), routing lines
and scales, written for its count's whole steps of 16 tokens (a place past the count in its last step zero bytes, a place
past that step not written: no step reads it); its word is its count, its tile and whether it ends its tile and its window;
its tokens' indices are its region of the ring's token list (a stub records them behind the slot); a tile with no live token
in a window closes no slot, and a window in which a ring has none ends in one empty slot.

Symbols: ``w`` a level's digits, ``G`` the read heads a write head, ``W`` the window's tokens."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

from fsla.routing.masks import PREFILL, Masks  # noqa: E402

pytestmark = pytest.mark.cuda

W, SLOT, LINE, RINGS = 1024, 64, 16, 3
TILE_ENDS, WINDOW_ENDS = 1, 2


def _descriptor(widths, read_heads, tokens, dv, stateful=0):
    from fsla.ops.descriptor import descriptor

    D = len(widths)
    facts = {"d_v": dv, "decay": 0, "tokens": tokens, "batch_heads": read_heads, "stateful": stateful, "levels": D,
             "stamp": 0}
    for k in range(4):
        facts[f"width_bits_{k + 1}"] = int(widths[k]).bit_length() - 1 if k < D else 0
        facts[f"stored_level_{k + 1}"] = k + 1 if k < D else 0
    return descriptor(kernel="prefill", device="cuda", **facts)


def _words(bits: torch.Tensor) -> torch.Tensor:
    word = (bits.to(torch.int64) << torch.arange(32)).sum(-1)
    return word.where(word < 2**31, word - 2**32).to(torch.int32)


def _call(widths, write, read, tokens, dv, live, seed=0):
    """A call of one batch and one write head: its masks' bits ``[row][level]`` (bool ``[tokens, w]``, None a dense
    (head, level): a kinds string a row, `s` a mask of each bit live at ``live / w``, `d` none), its density, and the bundle's
    planes -- each side's rows a level, the write side's scales, the values -- of random bytes."""
    gen = torch.Generator().manual_seed(seed)
    words, G = tokens // 32, len(read)
    bits, rows = [], []
    density = torch.empty(G + 1, len(widths), dtype=torch.uint8)
    for row, kinds in enumerate((*read, write)):
        level_bits, level_masks = [], []
        for level, (w, kind) in enumerate(zip(widths, kinds)):
            if kind == "d":
                level_bits.append(None)
                level_masks.append(None)
                density[row, level] = 255
                continue
            b = torch.rand(tokens, w, generator=gen) < live / w
            level_bits.append(b)
            level_masks.append(_words(b.view(words, 32, w).permute(0, 2, 1)).view(1, 1, words, w).cuda())
            density[row, level] = min(255, max(0, round(256 * live / w) - 1))
        bits.append(level_bits)
        rows.append(tuple(level_masks))
    masks = Masks(PREFILL, tuple(rows[:-1]), rows[-1])

    def plane(heads, w):
        return torch.randint(0, 256, (heads, tokens // 64, w // 16, 64, 16), dtype=torch.uint8, generator=gen)

    planes = {
        "read": [plane(G, w) for w in widths],
        "write": [plane(1, w) for w in widths],
        "scales": [torch.rand(1, tokens, generator=gen) for _ in widths],
        "values": torch.randn(1, tokens, 1, dv, generator=gen).to(torch.bfloat16),
    }
    return masks, density.cuda(), bits, planes


def _geometry(plan, widths, order, cta, boxes, dv, G, levels):
    """The CTA's box and each side's tiles and slot, as the kernel lays them out (`geometry_of`): (side: 0 the read side's,
    1 the write side's)."""
    start, rest = [0] * levels, cta % boxes
    for level in reversed(order):
        n = widths[level] // plan["box"][level]
        start[level], rest = (rest % n) * plan["box"][level], rest // n
    halved = [level for level in range(levels) if plan["fold_box"][level] != plan["box"][level]]
    half = halved[-1] if halved else 0
    split = bool(halved) and plan["fold_tile"][half] > plan["fold_box"][half]
    sides = {}
    for side, tile in ((0, plan["read_tile"]), (1, plan["fold_tile"])):
        count = [plan["box"][level] // tile[level] for level in range(levels)]
        stride, tiles = [0] * levels, 1
        for level in reversed(range(levels)):
            stride[level], tiles = tiles, tiles * count[level]
        lines = sum(max(1, tile[level] // LINE) for level in range(levels))
        routing_at = SLOT * dv * 4 if side == 1 else 0
        scales_at = routing_at + lines * SLOT * LINE
        #: a write slot's scales are token-major, a token's place a power of two (carry_kernel.cuh's `kScaleStride`)
        word_at = scales_at + (SLOT * _scale_stride(levels) if side == 1 else 0)
        #: whole 128-byte lines; a write slot whole 8-row groups of its value lines (the step's operand)
        grain = 8 * dv * 2 if side == 1 else 128
        slot_bytes = -(-(word_at + 128) // grain) * grain
        #: a stub's record of a slot: the slot, then its tokens' indices (2 bytes each) from the ring's token list
        sides[side] = dict(tile=tile, first=[start[level] // tile[level] for level in range(levels)], count=count,
                           stride=stride, tiles=tiles, lines=lines, routing_at=routing_at, scales_at=scales_at,
                           index_at=slot_bytes, word_at=word_at, slot_bytes=slot_bytes,
                           record_bytes=slot_bytes + SLOT * 2)
    return sides, split, half


def _ring_of(sides, split, half, side, tile):
    s = sides[side]
    if side == 0:
        return 2
    if split:
        return 0
    return int((tile // s["stride"][half]) % s["count"][half] >= s["count"][half] // 2)


def _listed(bits, sides, side, tile, window, tokens, G):
    """A (tile, window)'s listed tokens: the read side's ``g W + token`` head-major, the write side's ``token``."""
    s, listed = sides[side], []
    for g in range(G if side == 0 else 1):
        live = torch.zeros(W, dtype=torch.bool)
        live[: max(0, min(W, tokens - window * W))] = True
        for level, t in enumerate(s["tile"]):
            b = bits[g if side == 0 else G][level]
            if b is None:
                continue
            digit = (s["first"][level] + (tile // s["stride"][level]) % s["count"][level]) * t
            #: a call that ends inside the window has the window's first tokens alone
            seen = b[window * W:(window + 1) * W, digit:digit + t].any(-1)
            live[:len(seen)] &= seen
        listed += [g * W + int(i) for i in live.nonzero().flatten()]
    return listed


def _expected_slot(planes, sides, side, tile, window, listed, last, ends, widths, dv, levels, place=0):
    """The record of the slot for `listed` (at most 64) of a (tile, window): the slot's bytes, then its tokens' indices."""
    s = sides[side]
    slot = torch.zeros(s["record_bytes"], dtype=torch.uint8)
    pieces = dv * 2 // LINE
    if side == 1:
        for i in range(SLOT):
            at = (SLOT + i) * dv * 2 + ((i * dv * 2 >> 7) % pieces) * LINE
            slot[at:at + LINE].view(torch.bfloat16).fill_(1)
    for i, entry in enumerate(listed):
        g, token = divmod(entry, W)
        t = window * W + token
        if side == 1:
            line = planes["values"][0, t, 0].contiguous().view(torch.uint8).view(pieces, LINE)
            for p in range(pieces):
                #: a row's pieces turn by its address's bits 7 on: its index at 128-byte rows, half its index at 64
                at = i * dv * 2 + (p ^ ((i * dv * 2 >> 7) % pieces)) * LINE
                slot[at:at + LINE] = line[p]
        plane = 0
        for level in range(levels):
            under = max(1, s["tile"][level] // LINE)
            block = (s["first"][level] + (tile // s["stride"][level]) % s["count"][level]) * s["tile"][level] // LINE
            for k in range(under):
                at = s["routing_at"] + plane * SLOT * LINE + i * LINE
                slot[at:at + LINE] = planes["read" if side == 0 else "write"][level][g, t // 64, block + k, t % 64]
                plane += 1
            if side == 1:
                at = s["scales_at"] + i * _scale_stride(len(s["tile"])) + level * 4
                slot[at:at + 4] = planes["scales"][level][0, t].view(1).view(torch.uint8)
        at = s["index_at"] + 2 * i
        slot[at:at + 2] = torch.tensor(list(struct.pack("<H", entry)), dtype=torch.uint8)
    flags = (TILE_ENDS if last else 0) | (WINDOW_ENDS if last and ends else 0)
    #: the word names the tile both ways: among the box's, and (`place`) in its ring's order
    slot[s["word_at"]:s["word_at"] + 16] = torch.tensor(list(struct.pack("<4I", len(listed), tile, flags, place)),
                                                         dtype=torch.uint8)
    return slot


def _written(sides, side, count, dv, levels):
    """The record's bytes a slot of `count` listed tokens writes: its whole steps' tokens' places in each part, its word, and
    its tokens' indices."""
    s = sides[side]
    written = torch.zeros(s["record_bytes"], dtype=torch.bool)
    stepped = -(-count // 16) * 16
    if side == 1:
        written[:stepped * dv * 2] = True
        written[SLOT * dv * 2:s["routing_at"]] = True
    for plane in range(s["lines"]):
        at = s["routing_at"] + plane * SLOT * LINE
        written[at:at + stepped * LINE] = True
    if side == 1:
        for level in range(levels):
            for token in range(stepped):
                at = s["scales_at"] + token * _scale_stride(levels) + level * 4
                written[at:at + 4] = True
    #: the tokens' indices are the count's alone: a place past the count is whatever the list held
    written[s["index_at"]:s["index_at"] + count * 2] = True
    #: an empty window's slot names no tile of its ring
    written[s["word_at"]:s["word_at"] + (16 if count else 12)] = True
    return written


def _expected_ring(bits, planes, sides, split, half, ring, tokens, widths, dv, G, levels):
    """Every slot ring `ring` closes over the call, in order: ``(bytes, count)``."""
    side, out = (1 if ring < 2 else 0), []
    if split and ring == 1:
        return out
    for window in range(-(-tokens // W)):
        mine = [(tile, _listed(bits, sides, side, tile, window, tokens, G)) for tile in range(sides[side]["tiles"])
                if _ring_of(sides, split, half, side, tile) == ring]
        order = [tile for tile, _ in mine]
        mine = [(tile, listed) for tile, listed in mine if listed]
        if not mine:
            out.append((_expected_slot(planes, sides, side, 0, window, [], True, True, widths, dv, levels), 0))
        for n, (tile, listed) in enumerate(mine):
            for at in range(0, len(listed), SLOT):
                last = at + SLOT >= len(listed)
                out.append((_expected_slot(planes, sides, side, tile, window, listed[at:at + SLOT], last,
                                           n == len(mine) - 1, widths, dv, levels, order.index(tile)),
                            len(listed[at:at + SLOT])))
    return out


#: the cells: a name, the levels' digits, the write side's kinds and each read head's, the tokens, the value width, a
#: sparse level's live digits a token, and the CTAs checked (each CTA runs and records; the check of one is a Python loop)
CELLS = [
    ("design: sparse on a level a side", [256, 256], "sd", ("ds",), 2048, 64, 4, (0, 37, 127)),
    ("sparse on both levels, two read heads", [64, 64], "ss", ("ss", "sd"), 2048, 64, 8, (0, 5)),
    ("dense", [64, 64], "dd", ("dd",), 2048, 64, 4, (0, 7)),
    ("a call ending inside a window, a 32-channel share", [64, 64], "sd", ("ds",), 1536, 32, 8, (1, 2)),
]


#: each cell's ring form as its run met it: whether the folds read one ring (a fold tile both warpgroups share) or a ring each
RING_FORMS: dict[str, bool] = {}


#: the workspace's layout (csrc/fsla/src/common/plan/carry_plan.h): the record, then a region a masked level-side, whole lines
PLAN_HEAD, PLAN_LINE, FOLD_TILE_AT = 256, 128, 32


def _shared_tile(plan, levels):
    """A fold tile both fold warpgroups share, for the plan's box: the box's whole extent on the level the folds halve, and
    on the other levels what keeps the tile within 256 leaves."""
    half = [level for level in range(levels) if plan["fold_box"][level] != plan["box"][level]][-1]
    tile, left = list(plan["fold_tile"]), 256 // plan["box"][half]
    tile[half] = plan["box"][half]
    for level in range(levels):
        if level != half:
            tile[level] = min(plan["box"][level], left)
            left //= tile[level]
    return tile


def _scale_stride(levels):
    """A token's place in a write slot's scales: its levels' scales side by side, 4, 8 or 16 bytes a token."""
    return {1: 4, 2: 8}.get(levels, 16)


def _force_fold_tile(workspace, tile, widths, masks, masked, heads, tokens):
    """The workspace of a planning launch rewritten for the fold tile `tile`: the record's fold tile, and each masked write
    level's range words -- a (range, token word) the OR of the level's mask over the range's digits, a range a run of the
    tile's extent (a batch-head's ranges, a range's token words)."""
    words = -(-tokens // W) * (W // 32)
    workspace[FOLD_TILE_AT:FOLD_TILE_AT + 16] = torch.tensor(
        list(struct.pack("<4i", *tile, *([0] * (4 - len(tile))))), dtype=torch.uint8, device=workspace.device)
    at = PLAN_HEAD
    for side in range(2):
        for level in range(4):
            if level >= len(widths) or not masked[side] >> level & 1:
                continue
            size = heads[side] * widths[level] * words * 4
            if side == 1:
                mask = masks.write[level].view(-1, widths[level])  # [token words, digits]
                ranges = mask.view(mask.shape[0], widths[level] // tile[level], tile[level])
                merged = ranges[..., 0].clone()
                for digit in range(1, tile[level]):
                    merged |= ranges[..., digit]
                region = torch.zeros(merged.shape[1], words, dtype=torch.int32, device=workspace.device)
                region[:, :merged.shape[0]] = merged.t()
                raw = region.contiguous().view(-1).view(torch.uint8)
                workspace[at:at + raw.numel()] = raw
            at += -(-size // PLAN_LINE) * PLAN_LINE


def _slots_are_exact(name, widths, write, read, tokens, dv, live, checked, shared):
    """A call's slots against its operands; `shared`: the carry launched on a workspace rewritten for a fold tile both fold
    warpgroups share (the carry is generic to its plan: the planning launch emits no such tile)."""
    from fsla.ops._ext import extension
    from fsla.ops.carry_plan import plan_workspace, present_masks, read_plan

    G, levels, order = len(read), len(widths), list(range(len(widths)))
    masks, density, bits, planes = _call(widths, write, read, tokens, dv, live)
    tensors, slots, masked = present_masks(masks)
    workspace = plan_workspace(widths, masked, (G, 1), tokens, "cuda")
    leaves = 1
    for w in widths:
        leaves *= w
    boxes = max(1, leaves // (2 * 128 * 128 // dv))
    #: a CTA's record: a ring's slots each, then the image (a stateful call's: the fold's test reads it)
    dump = torch.zeros(boxes, RINGS + 1, 1 << 21, dtype=torch.uint8, device="cuda")
    num = torch.zeros(1, tokens, G, dv, device="cuda")
    den = torch.zeros(1, tokens, G, device="cuda")
    descriptor = list(_descriptor(widths, G, tokens, dv).words)
    operands = (tensors, slots, [p.cuda() for p in planes["read"]], [p.cuda() for p in planes["write"]],
                [s.cuda() for s in planes["scales"]], widths, planes["values"].cuda(), density, order[-1], order,
                None, None, workspace, num, den, descriptor, dump)
    if shared:
        extension().carry_plan(tensors, slots, widths, [G, 1], tokens, order[-1], 32 if dv <= 32 else 64, -1, density,
                               workspace, descriptor)
        torch.cuda.synchronize()
        _force_fold_tile(workspace, _shared_tile(read_plan(workspace), levels), widths, masks, masked, (G, 1), tokens)
        extension().carry_launch(*operands)
    else:
        extension().carry(*operands)
    torch.cuda.synchronize()
    plan = read_plan(workspace)
    dump = dump.cpu()
    assert max(checked) < boxes
    for cta in checked:
        sides, split, half = _geometry(plan, widths, order, cta, boxes, dv, G, levels)
        RING_FORMS[name] = split
        for ring in range(RINGS):
            s = sides[1 if ring < 2 else 0]
            want = _expected_ring(bits, planes, sides, split, half, ring, tokens, widths, dv, G, levels)
            assert len(want) * s["record_bytes"] <= dump.shape[2], "the test's record holds the ring's slots"
            for n, (slot, count) in enumerate(want):
                got = dump[cta, ring, n * s["record_bytes"]:(n + 1) * s["record_bytes"]]
                word = slice(s["word_at"], s["word_at"] + 12)
                assert torch.equal(got[word], slot[word]), (name, cta, ring, n, "the slot's word")
                written = _written(sides, 1 if ring < 2 else 0, count, dv, levels)
                assert torch.equal(got[written], slot[written]), (name, cta, ring, n, "the slot's bytes")
            after = dump[cta, ring, len(want) * s["record_bytes"]:(len(want) + 1) * s["record_bytes"]]
            assert not after.any(), (name, cta, ring, "a slot past the ring's last")
    assert not num.any() and not den.any()


@pytest.mark.parametrize("name, widths, write, read, tokens, dv, live, checked", CELLS, ids=[c[0] for c in CELLS])
def test_every_slot_a_ring_closes_is_its_tiles_listed_tokens_operands(name, widths, write, read, tokens, dv, live,
                                                                      checked):
    _slots_are_exact(name, widths, write, read, tokens, dv, live, checked, shared=False)


#: the cells run again on a fold tile both fold warpgroups share: a dense write side (no range word) and a masked one
SHARED = [cell for cell in CELLS if cell[0] in ("dense", "sparse on both levels, two read heads")]


@pytest.mark.parametrize("name, widths, write, read, tokens, dv, live, checked", SHARED, ids=[c[0] for c in SHARED])
def test_a_fold_tile_both_warpgroups_share_is_one_ring_of_the_same_slots(name, widths, write, read, tokens, dv, live,
                                                                         checked):
    _slots_are_exact(name + ", shared", widths, write, read, tokens, dv, live, checked, shared=True)


def test_the_cells_meet_both_ring_forms():
    """The cells above cover the folds reading one ring and a ring each (docs/specs/kernels/carry.md#rings): the plan is the
    device's, so the cover is checked on what the runs met."""
    if len(RING_FORMS) < len(CELLS) + len(SHARED):
        pytest.skip("not every cell ran in this session")
    assert set(RING_FORMS.values()) == {False, True}, RING_FORMS
