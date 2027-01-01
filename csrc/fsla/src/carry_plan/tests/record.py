# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Check the geometry and exact range words without reproducing the planner's scoring policy."""
from __future__ import annotations

import math
import struct

import torch

#: One aligned record per writer precedes the plane-major range storage.
_RECORD = 128


def publication_group(packed, writer):
    """Read a writer's actual subgroup from the published records."""
    return struct.unpack_from("<I", packed, writer * _RECORD + 40)[0]


def _traversal(record, offset, depth):
    fields = struct.unpack_from("<4H4B", record, offset)
    return tuple(fields[:depth]), tuple(fields[4:4 + depth])


def check_plan(packed, masks, widths, dv, tokens, writers):
    """Decode every writer and independently check all its published OR ranges."""
    data = bytes(packed[:writers * _RECORD].tolist())
    plans = [_check_geometry(data[i:i + _RECORD], widths, dv) for i in range(0, len(data), _RECORD)]
    assert len(plans) == writers
    output = packed[writers * _RECORD:].view(torch.int32)
    offset = 0
    for row, side in enumerate((*masks.read, masks.write)):
        for level, plane in enumerate(side):
            if plane is None:
                continue
            words = widths[level] * ((tokens + 31) // 32)
            source = plane.cpu().view(writers, words)
            projected = output[offset:offset + writers * words].view(writers, words)
            for writer, (_, fold, read, _, _) in enumerate(plans):
                extent = (read if row < masks.read_terms else fold)[level]
                if extent == 1:
                    assert not projected[writer].any()
                    continue
                reduced = source[writer].reshape(-1, extent)
                while reduced.shape[1] > 1:
                    reduced = reduced[:, 0::2] | reduced[:, 1::2]
                count = reduced.numel()
                assert torch.equal(projected[writer, :count], reduced.flatten()), (writer, row, level)
                assert not projected[writer, count:].any()
            offset += writers * words
    return plans


def _check_geometry(record, widths, dv):
    depth = len(widths)
    box = struct.unpack_from("<4H", record)[:depth]
    fold, f_order = _traversal(record, 16, depth)
    read, r_order = _traversal(record, 28, depth)
    assert 0 < dv <= 128 and dv % 8 == 0
    parts = 2 if dv >= 64 else 1
    volume = 1024 // parts
    assert math.prod(box) == min(math.prod(widths), volume)
    read_box = struct.unpack_from("<4H", record, 8)[:depth]
    group = publication_group(record, 0)
    assert group in (1, 2, 4, 8, 16)
    assert math.prod(read_box) == math.prod(box)
    assert math.prod(map(max, box, read_box)) == group * math.prod(box)
    for w, b, other, f, r in zip(widths, box, read_box, fold, read, strict=True):
        assert min(b, other, f, r) > 0 and w % b == w % other == 0 and b % f == other % r == 0
    if group > 1:
        f, r = map(math.prod, (fold, read))
        assert 16 <= f <= 128 and 16 <= r <= 256 and f * r == group * volume
        assert all(min(f, r) == 1 for f, r in zip(fold, read, strict=True))
    for tile, traversal in ((fold, f_order), (read, r_order)):
        assert sorted(traversal) == list(range(depth)) and tile[traversal[0]] >= 16
    v, f, r, n, workers, split, band, banks, panel, fp, rp, end = struct.unpack_from("<12I", record, 48)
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

    batch = min(216 // (16 * workers), (106 * 1024) // (2 * workers * panel))
    assert batch > 0 and 2 * fp * workers <= (32768 // (32 * parts)) * (32 * parts + 8) * 2
    fold_bytes = 2 * batch * workers * panel
    read_bytes = 2 * 2 * rp
    assert end == 118 * 1024 + max(fold_bytes, read_bytes)
    return box, fold, read, f_order, r_order
