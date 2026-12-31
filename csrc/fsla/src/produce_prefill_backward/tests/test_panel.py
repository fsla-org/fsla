# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The native activation panel fits the offer and the payload determines every launch."""
import subprocess
from pathlib import Path

from fsla.ops.workspace import Workspace


def _query(cases):
    probe = Path(__file__).resolve().parents[5] / "tests" / "producer_panel"
    rows = "".join(" ".join(map(str, case)) + "\n" for case in cases)
    run = subprocess.run([str(probe)], input=rows, capture_output=True, text=True, timeout=30, check=True)
    return [None if line == "refused" else tuple(map(int, line.split())) for line in run.stdout.splitlines()]


def test_panel_balance():
    mib = 2**20
    first = (1, 65536, 4, 320, 5, 31)
    tail = (1, 8256, 4, 240, 5, 31)
    tile = 64 * 992 * 2 + 4 * 245 * 4
    whole, two, uneven = _query([(*first, 2**63 - 1), (*first, 98 * mib), (*tail, 128 * tile + 127)])
    assert whole == (164 * mib + 4 * 1300 * 1024, 128, 1312, 164 * mib, 0, 1024)
    assert two == (82 * mib + 4 * 1300 * 512, 128, 1312, 82 * mib, 0, 512, 512, 512)
    assert uneven == (65 * tile, 128, 992, 65 * 64 * 992 * 2, 0, 65, 65, 64)


def test_selected_edges_and_allowances():
    """Cover every nonempty gradient subset, odd columns and panels straddling batches."""
    cases = []
    for routed, gains in ((3, 0), (15, 1), (512, 2), (16 * 256 * 4 + 1024, 17)):
        for edges in range(1, 32):
            if not gains and edges & 8:
                continue
            base = (3, 320, 3, routed, gains, edges)
            size, alignment, _, _ = _tile(base)
            reserved = Workspace(size, alignment).reserved
            for limit in (-1, 0, reserved - 1, reserved, reserved + 6 * size, 2**63 - 1):
                cases.append((*base, limit))
    for case, actual in zip(cases, _query(cases), strict=True):
        size, alignment, pitch, tiles = _tile(case[:-1])
        limit = case[-1]
        if limit != -1 and limit < Workspace(size, alignment).reserved:
            assert actual is None
            continue
        payload, align, stride, bias_start, *ranges = actual
        assert (align, stride) == (alignment, pitch)
        assert limit == -1 or Workspace(payload, align).reserved <= limit
        starts, counts = ranges[::2], ranges[1::2]
        assert starts == [sum(counts[:i]) for i in range(len(counts))]
        assert sum(counts) == tiles and min(counts) > 0 and max(counts) - min(counts) <= 1
        assert payload == max(counts) * size and bias_start == max(counts) * 64 * pitch * 2
        if limit == -1:
            assert payload == size
        elif len(counts) > 1:
            fewer = -(-tiles // (len(counts) - 1))
            assert Workspace(fewer * size, align).reserved > limit


def _tile(base):
    batch, tokens, heads, routed, gains, edges = base
    pitch = -(-(heads * (routed + gains)) // 16) * 16 if edges & 3 else 0
    partials = heads * ((routed if edges & 4 else 0) + (gains if edges & 8 else 0))
    size = 2 * 64 * pitch + 4 * partials
    return size, 128 if pitch else 4 if partials else 1, pitch, batch * tokens // 64
