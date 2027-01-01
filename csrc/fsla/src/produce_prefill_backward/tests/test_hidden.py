# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Replay the hidden pullback from packed BF16 operands through the additive store."""
import pytest
import torch


def _cases():
    # batch, logical rows, packed K, value K, hidden, panel tiles, scalar offset
    return [
        (1, 1, 1, 2, 8, 1, 1),
        (2, 65, 63, 6, 136, 2, 0),
        (2, 129, 1300, 256, 128, 3, 0),
        (3, 67, 980, 256, 264, 3, 1),
        (1, 64, 4104, 256, 256, 1, 0),
        (2, 191, 65, 514, 24, 1, 1),
        (1, 128, 192, 192, 128, 2, 0),
        (2, 65, 129, 68, 136, 2, 0),
    ]


def _operands(case):
    b, logical, k, v, d, _, offset = case
    rows = (logical + 63) // 64 * 64
    pitch = (k + 15) // 16 * 16
    generator = torch.Generator().manual_seed(755)

    def exact(*shape):
        return torch.randint(-4, 5, shape, generator=generator).float() / 8

    z = exact(b, rows, pitch).bfloat16()
    z[..., k:] = 0
    # Perturb the exact dyadics on both sides of halfway before conversion.
    dv = exact(b * rows * v + offset)
    dv += torch.randint(-3, 4, dv.shape, generator=generator).float() / 2048
    wr, wv = exact(k, d).bfloat16(), exact(v, d).bfloat16()
    stride = (logical + 3) * d + offset
    prior = exact(b * stride + offset)
    return z, dv, wr, wv, prior


def _views(case, dv, prior):
    b, logical, _, v, d, _, offset = case
    return (dv[offset:].view(b, -1, v),
            prior.as_strided((b, logical, d), ((logical + 3) * d + offset, d, 1), offset))


def _expected(case, operands, visits):
    z, source, wr, wv, prior = operands
    result = prior.clone()
    dv, dx = _views(case, source, result)
    update = z[..., :wr.shape[0]].double() @ wr.double() + dv.bfloat16().double() @ wv.double()
    for _ in range(visits):
        dx.add_(update[:, :dx.shape[1]].float())
    return result


@pytest.mark.parametrize("case", _cases())
def test_hidden_program(case):
    operands = _operands(case)
    z, source, wr, wv, prior = operands
    result = prior.clone()
    dv, dx = _views(case, source, result)
    b, logical, _, _, d, capacity, _ = case
    rows = z.shape[1]
    total = b * rows // 64
    panels = (total + capacity - 1) // capacity
    visited = torch.zeros_like(dx, dtype=torch.int32)
    first = 0
    for p in range(panels):
        count = total // panels + int(p < total % panels)
        stop = first + count * 64
        for start in range(first, stop, 128):
            for col in range(0, d, 128):
                end = min(start + 128, stop)
                right = min(col + 128, d)
                acc = torch.zeros(end - start, right - col)
                for a, w in ((z, wr), (dv, wv)):
                    x = a.flatten(0, 1)[start:end, :w.shape[0]].bfloat16().float()
                    weight = w[:, col:right].float()
                    for k in range(0, len(w), 16):
                        acc.add_(x[:, k:k + 16] @ weight[k:k + 16])
                for row in range(start, end, 32):
                    batch, token = divmod(row, rows)
                    live = max(0, min(32, logical - token))
                    target = batch, slice(token, token + live), slice(col, right)
                    dx[target].add_(acc[row - start:row - start + live])
                    visited[target] += 1
        first = stop
    assert torch.all(visited == 1)
    assert torch.equal(result, _expected(case, operands, 1))


def test_shared_layout():
    # Eight lanes per 128-byte wavefront. Both the value operand and
    # the FP32 drain use this permutation on eight 16-byte vectors.
    for i in range(8):
        assert sorted(i ^ lane for lane in range(8)) == list(range(8))
    for rows in (32, 64, 128):
        writes = {(r, j ^ (r % 8)): (r, j) for r in range(rows) for j in range(8)}
        for lane in range(32):
            for i in range(rows // 4):
                r = lane // 8 + 4 * i
                assert writes[r, lane % 8 ^ (r % 8)] == (r, lane % 8)
    # Each half warp writes sixteen packed 8-byte halves. The tensor
    # reader sees complete 16-byte vectors in the same row permutation.
    for i in range(16):
        for half in range(2):
            r = 2 * i + half
            offsets = [16 * (g // 2 ^ (r % 8)) + 8 * (g % 2) for g in range(16)]
            assert sorted(offsets) == list(range(0, 128, 8))
            for g, offset in enumerate(offsets):
                assert offset == (8 * g) ^ ((r % 8) << 4)
    # Two MN-major 64-column slabs read in 16-row steps.
    for k in range(64):
        for n in range(128):
            tma = n // 64 * 512 + k * 8 + ((n % 64 // 8) ^ (k % 8))
            step = k // 16 * 128
            descriptor = step + 512 * (n // 64) + 64 * (k % 16 // 8)
            assert descriptor + (k % 8) * 8 + (n % 64 // 8 ^ (k % 8)) == tma


def test_slot_join():
    # Allow any number of the last in-flight routing MMAs to have retired
    # when the converter joins. A stage can lag by at most one release.
    for route in range(1, 71):
        for lag in range(min(3, route) + 1):
            released = [sum(i % 3 == j for i in range(route - lag)) for j in range(3)]
            converted = [0] * 3
            for v in range(12):
                visit = route + v
                phase, slot = divmod(visit, 3)
                if released[slot] % 2 != phase % 2:
                    released[slot] += 1
                assert released[slot] == phase
                assert converted[v % 3] == v // 3
                converted[v % 3] += 1
                released[slot] += 1
