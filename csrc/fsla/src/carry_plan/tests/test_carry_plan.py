# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The plan record, mask ownership and range words (docs/specs/kernels/carry_plan/blackwell.md)."""
from __future__ import annotations

import math
import struct
from types import SimpleNamespace

import pytest
import torch

from fsla.ops._ext import extension
from fsla.ops.carry_plan import plan_carry, present_masks
from fsla.ops.descriptor import descriptor
from fsla.routing.masks import PREFILL, Masks


def test_query_groups_and_offset_mask_storage_reach_the_launch(monkeypatch):
    misaligned = torch.arange(33, dtype=torch.int32)[1:].reshape(1, 1, 1, 32)
    regular = torch.zeros(1, 1, 1, 16, dtype=torch.int32)
    masks = Masks(PREFILL, ((regular, None), (None, misaligned)), (regular, None))
    density = torch.full((3, 2), 255, dtype=torch.uint8)
    seen = []

    def record(workspace, supplied, planes, slots, widths, *shape):
        assert supplied is density and slots == [0, 5, 8] and widths == [16, 32]
        assert planes[0] is regular and planes[2] is regular
        assert torch.equal(planes[1], misaligned) and planes[1].data_ptr() % 16 == 0
        assert shape == (2, 1, 1, 72, [123])
        seen.append(workspace)

    monkeypatch.setattr("fsla.ops.carry_plan.extension", lambda: SimpleNamespace(carry_plan=record))
    monkeypatch.setattr("fsla.ops.carry_plan.plan_workspace", lambda *a: torch.empty(256, dtype=torch.uint8))
    out = plan_carry(masks, density, (16, 32), (2, 1), 1, 72, SimpleNamespace(words=(123,)))
    assert len(seen) == 1 and seen[0] is out
    with pytest.raises(ValueError, match="group"):
        plan_carry(masks, density, (16, 32), (3, 1), 1, 72, None)
    with pytest.raises(ValueError, match="level"):
        plan_carry(masks, density, (16,), (2, 1), 1, 72, None)


def _call(widths, dv, tokens, readers, order):
    facts = {f"width_bits_{i + 1}": w.bit_length() - 1 for i, w in enumerate(widths)}
    facts.update({f"stored_level_{i + 1}": v + 1 for i, v in enumerate(order)})
    for i in range(len(widths), 4):
        facts[f"width_bits_{i + 1}"] = facts[f"stored_level_{i + 1}"] = 0
    return descriptor(kernel="prefill", device="cuda", serving="carry_plan", levels=len(widths),
                      d_v=dv, tokens=tokens, batch_heads=readers, stateful=0, stamp=0, decay=0, **facts)


def _traversal(record, offset, depth):
    *fields, lines = struct.unpack_from("<4H4Bi", record, offset)
    extents = tuple(fields[:depth])
    assert lines == sum(-(-e // 16) for e in extents)
    return extents, tuple(fields[4:4 + depth])


def _packed(width, tokens, heads, seed):
    count = heads * ((tokens + 31) // 32) * width
    x = torch.arange(count, dtype=torch.int64)
    bits = ((x * 7 + seed) % 32).int()
    data = ((1 << bits) * ((x + seed) % 5 == 0)).int().view(1, heads, -1, width)
    if tokens % 32:
        data[:, :, -1] &= (1 << (tokens % 32)) - 1
    return data.cuda()


def _check(widths, dv, tokens, density, absent=(), order=None, writers=1):
    depth, group = len(widths), len(density) - 1
    order = tuple(range(depth)) if order is None else order
    heads = (writers * group, writers)
    rows = [tuple(None if (r, i) in absent else _packed(w, tokens, writers, r * depth + i)
                  for i, w in enumerate(widths)) for r in range(group + 1)]
    masks = Masks(PREFILL, tuple(rows[:-1]), rows[-1])
    d = torch.tensor(density, dtype=torch.uint8, device="cuda")
    call = _call(widths, dv, tokens, heads[0], order)
    packed = plan_carry(masks, d, widths, heads, tokens, dv, call).cpu()
    record = bytes(packed[:256].tolist())
    box = struct.unpack_from("<4H", record)[:depth]
    fold, f_order = _traversal(record, 8, depth)
    read, r_order = _traversal(record, 24, depth)
    assert math.prod(box) == min(math.prod(widths), 1024 if dv <= 32 else 512)
    for w, b, f, r in zip(widths, box, fold, read, strict=True):
        assert w % b == 0 and b % f == 0 and b % r == 0
    for tile, traversal in ((fold, f_order), (read, r_order)):
        assert sorted(traversal) == list(range(depth)) and tile[traversal[0]] >= 16
    first, second, readers, batch, remaining = struct.unpack_from("<5i", record, 40)
    assert batch in (16, 32, 64) and first * 16 >= 2 * batch and readers >= 8 and remaining >= 0
    assert (second == 0) == (fold == box)
    bases = struct.unpack_from("<36I", record, 60)
    output = packed[256:].view(torch.int32)
    planes, slots, _ = present_masks(masks)
    offset = 0
    for plane, slot in zip(planes, slots, strict=True):
        row, level = divmod(slot, 4)
        extent = (read if row < group else fold)[level]
        assert bases[slot] == offset
        start = offset * writers * ((tokens + 31) // 32)
        if extent > 1:
            reduced = plane.cpu().reshape(-1, extent)
            while reduced.shape[1] > 1:
                reduced = reduced[:, 0::2] | reduced[:, 1::2]
            assert torch.equal(output[start:start + reduced.numel()], reduced.flatten()), (row, level)
        offset += widths[level]
    return box, fold, read, f_order, r_order


@pytest.mark.cuda
@pytest.mark.parametrize("dv", [8, 32, 40, 64, 72, 128])
@pytest.mark.parametrize("widths", [(16,), (256,), (256, 256), (16, 32, 64), (16, 16, 16, 16)])
def test_dense_ties_fill_the_innermost_axis_first(widths, dv):
    order = tuple(reversed(range(len(widths))))
    box, fold, read, f_order, r_order = _check(widths, dv, 65, [[255] * len(widths)] * 2, order=order)
    assert fold == read == box and f_order == r_order == tuple(reversed(order))
    volume = min(math.prod(widths), 1024 if dv <= 32 else 512)
    for w, b in zip(widths, box, strict=True):
        assert b == min(w, volume)
        volume //= b


@pytest.mark.cuda
@pytest.mark.parametrize("width", [16, 32, 64, 128, 256])
def test_strip_tails_and_all_reduction_widths(width):
    _check((256, width), 64, 33, [[255, 255]] * 2, writers=3)


@pytest.mark.cuda
def test_opposing_batch_axes_and_grid_stride():
    box, fold, read, *_ = _check((256, 256), 64, 65536, [[3, 255], [255, 3]], writers=2)
    assert (box, fold, read) == ((16, 32), (16, 1), (1, 32))


@pytest.mark.cuda
def test_absent_planes_and_the_ninth_density_row():
    _check((16, 32, 64, 256), 32, 1, [[0, h, 1, 255] for h in range(9)],
           absent={(2, 0), (3, 1), (7, 2), (8, 3)})
    _check((16, 16), 40, 1, [[0, 0]] * 2, absent={(0, 0), (0, 1), (1, 0), (1, 1)})


@pytest.mark.cuda
def test_descriptor_and_payload_mismatches_are_refused_before_launch():
    call = _call((16,), 64, 32, 1, (0,))
    density = torch.zeros((2, 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match="d_v"):
        plan_carry(Masks(PREFILL, ((None,),), (None,)), density, [16], (1, 1), 32, 32, call)
    with pytest.raises(RuntimeError, match="workspace"):
        extension().carry_plan(torch.zeros(255, dtype=torch.uint8, device="cuda"), density, [], [],
                               [16], 1, 1, 32, 64, list(call.words))


@pytest.mark.cuda
def test_one_cta_range_and_publication():
    _check((16,), 64, 33, [[0], [255]], absent={(0, 0)})
