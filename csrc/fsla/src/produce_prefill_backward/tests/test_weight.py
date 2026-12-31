# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Replay weight owners and additive panel order against a logical FP64 product."""
import pytest
import torch


def cases():
    return [(2, 65, 129, 68, 136, 3), (1, 1, 1, 2, 8, 1), (2, 129, 1300, 256, 128, 3),
            (1, 64, 4104, 256, 256, 1), (3, 67, 127, 6, 72, 2), (1, 513, 65, 134, 64, 9),
            (1, 513, 65, 132, 64, 9)]


def operands(case):
    b, length, k, v, d, _ = case
    t = (length + 63) // 64 * 64
    rng = torch.Generator().manual_seed(927)

    def draw(*shape):
        return torch.randint(-4, 5, shape, generator=rng).float() / 8

    x = draw(b, length + 3, d).bfloat16()
    z = draw(b, t, (k + 15) // 16 * 16).bfloat16()
    dv = draw(b, t, v) + 1 / 1024
    return x, z, dv, draw(k, d), draw(v, d)


def reference(case, inputs):
    _, length, k, _, _, _ = case
    x, z, dv, _, _ = inputs
    hidden = x[:, :length].flatten(0, 1).double()
    return tuple(a[:, :length].flatten(0, 1).double().T @ hidden for a in (z[..., :k], dv.bfloat16()))


@pytest.mark.parametrize("case", cases())
@pytest.mark.parametrize("width", [64, 128])
def test_weight_program(case, width):
    b, length, k, v, d, capacity = case
    inputs = operands(case)
    x, z, dv, dr, dw = inputs
    expected = reference(case, inputs)
    out = dr.clone(), dw.clone()
    n = (d + width - 1) // width
    r = (k + 127) // 128
    tiles = z.shape[1] // 64
    for first in range(0, tiles * b, capacity):
        for block in range(n * (r + (v + 127) // 128)):
            tile, col = divmod(block, n)
            value = tile >= r
            row = 128 * (tile - r if value else tile)
            count = v if value else k
            rows = slice(row, min(row + 128, count))
            cols = slice(width * col, width * (col + 1))
            dest = out[value][rows, cols]
            acc = torch.zeros_like(dest)
            for j in range(first, min(first + capacity, b * tiles)):
                batch, t = divmod(j, tiles)
                for i in range(4):
                    start = 64 * t + 16 * i
                    tokens = slice(start, min(length, start + 16))
                    a = (dv if value else z)[batch, tokens, rows].bfloat16()
                    acc += a.float().T @ x[batch, tokens, cols].float()
            dest += acc
    for actual, prior, delta in zip(out, (dr, dw), expected, strict=True):
        assert torch.equal(actual.double(), prior.double() + delta)
