# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Replay the Blackwell decode visits, per-set piece cuts and first-owner rule on the host.

Each set is a product of live digit lists. Its share of a visit starts at the corresponding
fraction of its pieces, rounded down. See docs/specs/kernels/decode/blackwell.md.
"""
from __future__ import annotations

import itertools
import math
import random

import pytest


def _cut(pieces, edge, ctas):
    """Mirror the two corrected high products in Lists::shares."""
    inverse = min((1 << 32) // ctas, (1 << 32) - 1)
    whole = (pieces * inverse) >> 32
    remainder = pieces - whole * ctas
    if remainder >= ctas:
        whole += 1
        remainder -= ctas
    numerator = remainder * edge
    assert 0 <= numerator < 1 << 32
    part = (numerator * inverse) >> 32
    return whole * edge + part + (numerator - part * ctas >= ctas)


def test_equal_shares_when_each_cta_can_take_one_piece():
    """Four heads, 148 CTAs, four leaves a piece. The former reciprocal gave 0, 35 ones, then 2."""
    pieces = (3 * 7 * 7 * 1 + 3) // 4
    assert [_cut(pieces, edge, 148) for edge in range(0, 149, 4)] == list(range(38))


def test_cuts_match_integer_division_through_the_largest_grid():
    rng = random.Random(7433)
    for ctas in range(1, 1 << 16):
        for pieces in (0, ctas, (1 << 30) - 1, 1 << 30, rng.randrange(1 << 30)):
            for edge in (0, ctas - 1, ctas, rng.randrange(ctas)):
                assert _cut(pieces, edge, ctas) == pieces * edge // ctas


def _records(counts, piece, left, right, ctas):
    """One 16-byte record per set followed by the visit's total. Empty spans have no live payload."""
    mask = (1 << 32) - 1
    start = 0
    for levels in counts:
        leaves = math.prod(levels)
        pieces = (leaves + piece - 1) // piece
        lo, hi = (_cut(pieces, edge, ctas) for edge in (left, right))
        last = (leaves - 1) % piece if hi == pieces else piece - 1
        packed = sum(((n - 1) & 255) << (8 * k) for k, n in enumerate(levels))
        yield start & mask, start >> 32, (lo * piece + last) & mask, packed
        start += hi - lo
    yield start & mask, start >> 32, 0, 0


def _start(record):
    return record[0] + (record[1] << 32)


@pytest.mark.parametrize("piece", [2, 4, 8])
def test_dense_and_empty_sets_are_distinct_at_full_width(piece):
    full = [256] * 4
    rows = list(_records([full] * 17, piece, 0, 1, 1))
    for i, row in enumerate(rows):
        assert _start(row) == i * (1 << 32) // piece
        if i < 17:
            assert row[2:] == (piece - 1, 0xFFFFFFFF)
    empty, dense, end = _records([[0, 256, 256, 256], full], piece, 0, 1, 1)
    assert _start(empty) == _start(dense) == 0
    assert _start(end) == (1 << 32) // piece


def _owned(rows, piece, left, right, ctas):
    counts = [[len(level) for level in row] for row in rows]
    records = list(_records(counts, piece, left, right, ctas))
    for s, row in enumerate(rows):
        record = records[s]
        take = _start(records[s + 1]) - _start(record)
        if not take:
            continue
        radices = [1 + ((record[3] >> (k * 8)) & 255) for k in range(len(row))]
        assert radices == counts[s]
        if any(all(set(a) <= set(b) for a, b in zip(row, other, strict=True)) for other in rows[:s]):
            continue
        first, tail = divmod(record[2], piece)
        levels = list(zip(row, radices, strict=True))
        for i in range(first * piece, (first + take - 1) * piece + tail + 1):
            digits = []
            for level, radix in reversed(levels):
                i, rank = divmod(i, radix)
                digits.append(level[rank])
            assert i == 0
            leaf = tuple(reversed(digits))
            if not any(all(x in level for x, level in zip(leaf, other, strict=True)) for other in rows[:s]):
                yield s, leaf


@pytest.mark.parametrize("seed", range(24))
def test_across_visits_every_touched_leaf_has_one_owner(seed):
    rng = random.Random(seed)
    depth = rng.randint(1, 4)
    terms = rng.choice((1, 2, 4, 8, 16))
    widths = [rng.choice((16, 32, 64, 128, 256)) for _ in range(depth)]
    rows = [[sorted(rng.sample(range(w), rng.randint(0, 6))) for w in widths] for _ in range(terms + 1)]
    if terms >= 2:
        rows[-1] = rows[0]
    expected = {}
    for s, row in enumerate(rows):
        for leaf in itertools.product(*row):
            expected.setdefault(leaf, s)
    heads, ctas = rng.randint(1, 9), rng.choice((1, 3, 7, 37, 148))
    for head in range(heads):
        got = {}
        for cta in range(head * ctas // heads, ((head + 1) * ctas - 1) // heads + 1):
            left = max(0, cta * heads - head * ctas)
            right = min(ctas, (cta + 1) * heads - head * ctas)
            for owner, leaf in _owned(rows, (2, 4, 8)[seed % 3], left, right, ctas):
                assert leaf not in got
                got[leaf] = owner
        assert got == expected


@pytest.mark.parametrize("piece", [2, 4, 8])
def test_warp_deal_keeps_skipped_positions_and_crosses_the_low_word(piece):
    """Compare Walk::deal's first and last ranks with the unbounded positions in a visit."""
    mask = (1 << 32) - 1
    levels = [[13], [256] * 4, [0], [29], *([[256] * 4] * 13)]
    records = list(_records(levels, piece, 0, 1, 1))
    assert _start(records[-1]) > mask
    for warp in range(16):
        end = 0
        for s, (record, following) in enumerate(itertools.pairwise(records)):
            start, stop = _start(record), _start(following)
            length = (following[0] - record[0]) & mask
            assert length == stop - start
            skip = (warp - record[0]) & 15
            if s in (1, 5, 12):
                continue
            positions = range(start + (warp - start) % 16, stop, 16)
            n = (length + 15 - skip) // 16
            assert n == len(positions)
            bias = ((record[2] & -piece) + (skip - end * 16) * piece) & mask
            for i in (0, n - 1) if n else ():
                at = (bias + (end + i) * 16 * piece) & mask
                assert at == (record[2] // piece + positions[i] - start) * piece
                assert at <= record[2] + (length - 1) * piece
            end += n
        assert end < 1 << 31


def test_live_radix_reciprocal_is_exact_at_digit_boundaries():
    """The full rank needs a correction. The remaining ranks fit in 24 bits."""
    for n in range(1, 257):
        inverse = ((1 << 32) - 1) // n
        for bits in (24, 32):
            last = (1 << bits) - 1
            multiple = last // n * n
            for index in (0, n - 1, n, n + 1, multiple - 1, multiple, last):
                if bits == 24:
                    q = (index + 1) * inverse >> 32
                else:
                    low = index * inverse >> 32
                    q = low + (index - low * n >= n)
                assert (q, index - q * n) == divmod(index, n)


@pytest.mark.parametrize("channels", [32, 64, 96, 128])
def test_round_trip_of_the_walk_slots(channels):
    """A warp reuses four slots, with two newer copy groups outstanding at each read."""
    group = 16 if channels > 64 else channels // 8
    ring = {}
    for issue in range(15):
        if issue < 13:
            slot = issue % 4 * 1024
            for lane in range(32):
                owner, part = divmod(lane, group)
                if part * 8 >= channels:
                    continue
                for offset, width, plane in ((0, 16, "hi"), (512, 8, "lo"), (768, 8, "tail")):
                    for byte in range(width):
                        address = slot + offset + lane * width + byte
                        assert address not in ring
                        ring[address] = (issue, owner, part, plane, byte)
        if issue < 2:
            continue
        take = issue - 2
        base = take % 4 * 1024
        for leaf in range(32 // group):
            for channel in range(channels):
                part, c = divmod(channel, 8)
                lane = leaf * group + part
                for b in (0, 1):
                    assert ring.pop(base + 16 * lane + 2 * c + b) == (take, leaf, part, "hi", 2 * c + b)
                assert ring.pop(base + 512 + 8 * lane + c) == (take, leaf, part, "lo", c)
                assert ring.pop(base + 768 + 8 * lane + c) == (take, leaf, part, "tail", c)
    assert not ring
