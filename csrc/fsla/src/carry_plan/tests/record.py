# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Check the geometry and exact range words without reproducing the planner's scoring policy."""
from __future__ import annotations

import math
import struct

import torch

#: The record's range bases, one a level of each read term and of the write, then the aligned route.
_BASES = struct.Struct("<68I")
_BASES_AT, _RECORD = 60, 384
_ROUTE_AT = 336


def _traversal(record, offset, depth):
    *fields, lines = struct.unpack_from("<4H4Bi", record, offset)
    extents = tuple(fields[:depth])
    assert lines == sum(-(-e // 16) for e in extents)
    return extents, tuple(fields[4:4 + depth])


def check_plan(packed, masks, widths, dv, tokens, writers):
    """Compare the published ranges with pairwise ORs of the original mask words."""
    depth, read_terms = len(widths), masks.read_terms
    record = bytes(packed[:_RECORD].tolist())
    box = struct.unpack_from("<4H", record)[:depth]
    fold, f_order = _traversal(record, 8, depth)
    read, r_order = _traversal(record, 24, depth)
    assert 0 < dv <= 128 and dv % 8 == 0
    assert math.prod(box) == min(math.prod(widths), 1024)
    read_box = struct.unpack_from("<4H", record, 40)[:depth]
    group, = struct.unpack_from("<I", record, 48)
    assert group in (1, 2, 4)
    assert math.prod(read_box) == math.prod(box)
    assert math.prod(map(max, box, read_box)) == group * math.prod(box)
    for w, b, other, f, r in zip(widths, box, read_box, fold, read, strict=True):
        assert min(b, other, f, r) > 0 and w % b == w % other == 0 and b % f == other % r == 0
    if group > 1:
        assert math.prod(fold) * math.prod(read) == group * 1024
        assert all(min(f, r) == 1 for f, r in zip(fold, read, strict=True))
    for tile, traversal in ((fold, f_order), (read, r_order)):
        assert sorted(traversal) == list(range(depth)) and tile[traversal[0]] >= 16
    v, f, r, n, active, split, band, groups, panel, fp, rp, end = struct.unpack_from("<12I", record, _ROUTE_AT)
    assert (v, f, r) == tuple(map(math.prod, (box, fold, read)))
    assert n == min(f, 128) and panel == 128 * n
    assert active == min(4, -(-v // (4 * n)))
    assert split in (min(fold[f_order[0]], n) // 2, n // 2)
    assert band in (16, 32, 64, 128) and band <= r and groups in (1, 2)
    assert end <= 224 * 1024

    def row_bytes(shape, order, count):
        size = 0
        for axis in order:
            size += max(32, min(shape[axis], count))
            count = max(1, count // shape[axis])
        return size

    assert rp == max(4096, 128 * row_bytes(read, r_order, band))
    assert fp == 64 * row_bytes(fold, f_order, n)

    def allocation(count):
        return 112 * 1024 + sum(max(panel + fp if team < active * count else 0,
                                    rp + 4096 * (team == 3 and team < active)) for team in range(4))

    assert groups == (2 if 2 * active <= 4 and allocation(2) <= 224 * 1024 else 1)
    assert end == allocation(groups)
    bases = _BASES.unpack_from(record, _BASES_AT)
    output = packed[_RECORD:].view(torch.int32)
    offset = 0
    present = ((row, level, plane) for row, side in enumerate((*masks.read, masks.write))
               for level, plane in enumerate(side) if plane is not None)
    for row, level, plane in present:
        slot = 4 * row + level
        extent = (read if row < read_terms else fold)[level]
        assert bases[slot] == offset
        start = offset * writers * ((tokens + 31) // 32)
        if extent > 1:
            reduced = plane.cpu().reshape(-1, extent)
            while reduced.shape[1] > 1:
                reduced = reduced[:, 0::2] | reduced[:, 1::2]
            assert torch.equal(output[start:start + reduced.numel()], reduced.flatten()), (row, level)
        offset += widths[level]
    return box, fold, read, f_order, r_order
