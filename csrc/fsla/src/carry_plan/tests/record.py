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
    assert math.prod(box) == min(math.prod(widths), 1024 if dv <= 32 else 512)
    cluster, read_box = (struct.unpack_from("<4H", record, at)[:depth] for at in (_BOXES_AT, _BOXES_AT + 8))
    assert math.prod(read_box) == math.prod(box)
    for w, c, b, s, f, r in zip(widths, cluster, box, read_box, fold, read, strict=True):
        assert min(c, b, s, f, r) > 0 and w % c == 0 and c % b == 0 and c % s == 0 and b % f == 0 and s % r == 0
    for tile, traversal in ((fold, f_order), (read, r_order)):
        assert sorted(traversal) == list(range(depth)) and tile[traversal[0]] >= 16
    first, second, read_units, batch, remaining = struct.unpack_from("<5i", record, 40)
    assert batch in (16, 32, 64, 128) and first * 16 == 2 * batch and read_units == 24 and remaining >= 0
    assert second == 0 if fold == box else second * 16 >= 2 * batch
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
