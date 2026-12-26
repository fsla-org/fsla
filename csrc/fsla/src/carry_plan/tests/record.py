# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Check the geometry and exact range words without reproducing the planner's scoring policy."""
from __future__ import annotations

import math
import struct

import torch

#: The record's range bases, one a level of each read term and of the write, then its cluster and read boxes.
_BASES = struct.Struct("<68I")
_BASES_AT, _RECORD = 60, 384
_BOXES_AT = _BASES_AT + _BASES.size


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
    assert math.prod(box) == min(math.prod(widths), 2048 if dv <= 32 else 1024 if dv <= 64 else 512)
    cluster, read_box = (struct.unpack_from("<4H", record, at)[:depth] for at in (_BOXES_AT, _BOXES_AT + 8))
    assert math.prod(read_box) == math.prod(box)
    #: the cluster box is the CTAs that exchange rows: a level, the larger of the two boxes
    assert cluster == tuple(max(b, s) for b, s in zip(box, read_box, strict=True))
    for w, c, b, s, f, r in zip(widths, cluster, box, read_box, fold, read, strict=True):
        assert min(c, b, s, f, r) > 0 and w % c == 0 and c % b == 0 and c % s == 0 and b % f == 0 and s % r == 0
    for tile, traversal in ((fold, f_order), (read, r_order)):
        assert sorted(traversal) == list(range(depth)) and tile[traversal[0]] >= 16
    windows, slots, mask_bytes, digit_bytes, spare = struct.unpack_from("<5i", record, 40)
    share = 16 if dv <= 32 else 32 if dv <= 64 else 64
    n = min(math.prod(fold), 64 if share == 64 else 128)
    assert math.prod(cluster) // math.prod(box) in (1, 2, 4)
    assert windows == 2 and mask_bytes == 16384 and spare >= 0
    assert slots == (4 if share == 64 or n == 128 else 8)
    code, fs, rs, a, b, f_raw, r_raw, end = struct.unpack_from("<8I", record, 352)
    assert end and (16 << (code & 3)) == n
    assert (16 << (code >> 2 & 7)) == math.prod(fold)
    assert (16 << (code >> 5 & 7)) == math.prod(read)
    band, group = 16 << (code >> 8 & 7), 1 << (code >> 11 & 3)
    assert band <= math.prod(read) and 16 * group <= band
    assert (16 << (code >> 19 & 7)) == math.prod(box)
    assert a == 56 * 1024 + math.prod(box) * (2 * share + 24)
    assert b == a + 4096 * group and f_raw == b + slots * n * 32
    assert r_raw == f_raw + fs * (2 << (code >> 13 & 3))
    assert end == r_raw + rs * (2 << (code >> 15 & 3))
    assert digit_bytes == n * 32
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
    return box, fold, read, f_order, r_order, read_box
