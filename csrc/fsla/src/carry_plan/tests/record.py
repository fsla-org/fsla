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
    parts = 2 if dv >= 64 else 1
    volume = 1024 // parts
    assert math.prod(box) == min(math.prod(widths), volume)
    read_box = struct.unpack_from("<4H", record, 40)[:depth]
    group, = struct.unpack_from("<I", record, 48)
    assert group in (1, 2, 4)
    assert math.prod(read_box) == math.prod(box)
    assert math.prod(map(max, box, read_box)) == group * math.prod(box)
    for w, b, other, f, r in zip(widths, box, read_box, fold, read, strict=True):
        assert min(b, other, f, r) > 0 and w % b == w % other == 0 and b % f == other % r == 0
    if group > 1:
        assert math.prod(fold) * math.prod(read) == group * volume
        assert all(min(f, r) == 1 for f, r in zip(fold, read, strict=True))
    for tile, traversal in ((fold, f_order), (read, r_order)):
        assert sorted(traversal) == list(range(depth)) and tile[traversal[0]] >= 16
    v, f, r, n, workers, split, band, banks, panel, fp, rp, end = struct.unpack_from("<12I", record, _ROUTE_AT)
    assert (v, f, r) == tuple(map(math.prod, (box, fold, read)))
    full = 4 // parts
    assert banks == full
    assert n == min(f, 64 * parts) and panel == (32 * banks * n if n == 128 else 128 * n)
    intervals = -(-v // (banks * n))
    assert workers == (2 if intervals < 4 else 4)
    span = max(8, n * banks // 4)
    assert split == max(8, span // 2)
    assert band in (16, 32, 64, 128) and band <= r
    assert end <= 224 * 1024

    def row_bytes(shape, order, count):
        size = 0
        for axis in order:
            size += max(32, min(shape[axis], count))
            count = max(1, count // shape[axis])
        return size

    assert rp == max(4096, 128 * row_bytes(read, r_order, band))
    assert fp == 64 * row_bytes(fold, f_order, span)

    pitch = max(2 * panel + fp, rp)
    footprint = 2 * (2 * panel + fp + rp) if workers == 2 else 3 * pitch + max(pitch, rp + 4096 * (parts == 1))
    assert end == 118 * 1024 + footprint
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
