# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Exact additive gradients through the isolated intra pullback."""
import pytest
import torch

from fsla.ops import backward
from fsla.ops._ext import extension
from fsla.ops.window import window_of

pytestmark = pytest.mark.cuda


def _operands(widths, logical, g, c, heads, b=1):
    t = (logical + 63) // 64 * 64
    device = torch.cuda.current_device()
    words = backward.attention_descriptor(widths, b, heads, g, c, logical, False,
                                          tuple(range(len(widths))), device, "intra_backward").words

    def planes(a, dtype):
        return [torch.full((b, a, t, w), 3, dtype=dtype, device=device) for w in widths]

    def scales(a):
        return [torch.full((b, a, t), 0.25, device=device) for _ in widths]

    v = torch.full((b, t, heads, c), 0.125, dtype=torch.bfloat16, device=device)
    density = torch.full((b, heads, g + 1, len(widths)), 255, dtype=torch.uint8, device=device)
    r = torch.ones((b, heads, t), device=device)
    r[:, :, logical:] = 0
    dd = torch.full_like(r, -0.5)
    scratch = torch.empty(0, device=device, dtype=torch.uint8)
    outputs = (planes(heads * g, torch.float32), planes(heads, torch.float32),
               torch.full_like(v, 3.0, dtype=torch.float32))
    return (planes(heads * g, torch.uint8), planes(heads, torch.uint8), scales(heads * g), scales(heads),
            [], [], list(widths), density, v, v, r, dd, *outputs, scratch, list(words))


@pytest.mark.parametrize("widths,logical,g,c,heads", [
    ((16,), 40, 1, 8, 1),
    ((16, 16, 16), 8256, 4, 64, 4),
    ((16, 16, 16, 16), 4160, 16, 64, 1),
    ((16, 128, 32), 2112, 5, 88, 1),
    ((256, 256), 2048, 4, 64, 1),
    ((16, 256, 128), 4096, 1, 64, 1),
    ((256, 256, 256, 256), 192, 2, 128, 1),
    ((16, 16, 16, 16), 16384, 4, 64, 4),
])
def test_supply(widths, logical, g, c, heads):
    """Exact dyadic gradients, including split families, grouped owners and replacement."""
    _check_gradients(widths, logical, g, c, heads)


def test_partial_second_window():
    _check_gradients((16, 32), 4133, 2, 24, 3, b=2)


def test_short_masked_tail():
    _check_gradients((16, 16), 37, 2, 24, 1, masked=True)


def test_masked_addition():
    _check_gradients((16, 16), 73, 5, 24, 2, b=2, masked=True)


def _check_gradients(widths, logical, g, c, heads, b=1, masked=False):
    args = list(_operands(widths, logical, g, c, heads, b))
    read, write, rs, ws, masks, slots = args[:6]
    v, _, r, dd, dr, dw, dv = args[8:15]
    t = v.size(1)
    dev = v.device
    # Unit Grams. Two unmatched digits have zero high on the differentiated side.
    for side, column in ((read, 2), (write, 1)):
        for plane in side:
            plane.zero_()
            plane[:, :, :logical, (0, column)] = 64
    for scale in rs + ws:
        scale.fill_(255 / 64)
    weights = 0.5 ** (torch.arange(g, device=dev) % 4)
    rs[0].view(b, heads, g, t).mul_(weights[:, None])
    ws[-1].mul_(0.5)
    v.zero_()
    dy = args[9] = torch.zeros_like(v)
    tag = torch.arange(1, b * heads + 1, device=dev).view(b, heads, 1).float()
    dy[:, :logical, :, -1] = tag.transpose(1, 2)
    r[:, :, :logical] = 0.5
    dd.zero_()
    dd[:, :, :logical] = -0.25 * tag
    if masked:
        args[6] = [5] * len(widths)
        for term in range(g + 1):
            m = torch.full((b, heads, t // 32, widths[0]), -1, device=dev, dtype=torch.int32)
            # Select bit 31 or bit zero by writer, term and 32-token group.
            choose = (tag.int() + term + torch.arange(t // 32, device=dev)) % 2
            m[..., 2 if term == g else 1] = torch.where(choose.bool(), -(2**31), 1)
            masks.append(m)
            slots.append(term * 4)
    extension().intra_backward(*args)

    pos = torch.arange(logical, device=dev)
    window = window_of()
    q = (pos % window + 1).float() * (-0.25 * tag)
    k = torch.minimum(logical - pos, window - pos % window).float() * weights.sum() * tag

    def check(plane, column, result):
        expected = torch.full_like(plane, 3.0)
        expected[..., :logical, column] += result
        torch.testing.assert_close(plane, expected, atol=0, rtol=0)

    for level, (dq, dk) in enumerate(zip(dr, dw, strict=True)):
        for plane, col, amount in (
            (dq.view(b, heads, g, t, -1), 1, q.unsqueeze(2) * 0.5 * (weights[:, None] if level else 1)),
            (dk, 2, k * (-0.25 if level == len(widths) - 1 else -0.125)),
        ):
            expected = torch.full_like(plane, 3.0)
            expected[..., :logical, 0] += amount
            if masked and level == 0:
                term = torch.arange(g, device=dev)[:, None] if col == 1 else g
                writer = tag.unsqueeze(2) if col == 1 else tag
                selected = (writer + term + pos // 32) % 2
                amount = amount * (pos % 32 == 31 * selected)
            expected[..., :logical, col] += amount
            torch.testing.assert_close(plane, expected, atol=0, rtol=0)
    check(dv.transpose(1, 2), -1, k * 0.25)


@pytest.mark.parametrize("widths", [(16, 64, 256, 256), (256,) * 4], ids=["mixed", "replacement"])
def test_wide_digit_gradients(widths):
    """Exercise every digit across 32-digit slices and both halves of a 256-digit level."""
    args = list(_operands(widths, 256, 2, 24, 1))
    read, write, rs, ws = args[:4]
    v, _, r, dd, dr, dw, dv = args[8:15]
    row = torch.arange(256, device=v.device)
    dy = args[9] = torch.zeros_like(v)
    v.zero_()
    v[0, :, 0, 0] = row % 7 + 1
    v[0, :, 0, -1] = 1
    dy[0, :, 0, 0] = 1
    dy[0, :, 0, -1] = row % 5 + 1
    r.fill_(0.5)
    dd.fill_(0.25)
    for scale in rs + ws:
        scale.fill_(255 / 64)

    # Odd strides permute each level. Term zero matches this row, term one the previous row.
    digits = [((2 * i + 1) * row + 17 * i) % w for i, w in enumerate(widths)]
    for q, k, digit in zip(read, write, digits, strict=True):
        k.zero_()
        q.zero_()
        k[0, 0, row, digit] = 64
        q[0, 0, row, digit] = 64
        q[0, 1, row, digit.roll(1)] = 64
    extension().intra_backward(*args)

    # Even after omitting any differentiated level, a 256-wide level uniquely identifies
    # the key. Each surviving factor is one. Causality excludes the wrap from row 0 to 255.
    er = [torch.full_like(x, 3) for x in dr]
    ew = [torch.full_like(x, 3) for x in dw]
    ev = torch.full_like(dv, 3)
    for term in range(2):
        query = row[term:]
        key = query - term
        score_grad = 0.5 * (key % 7 + query % 5 + 2) + 0.25
        for dq, dk, digit in zip(er, ew, digits, strict=True):
            dq[0, term, query, digit[key]] += score_grad
            dk[0, 0, key, digit[key]] += score_grad
        ev[0, key, 0] += 0.5 * dy[0, query, 0].float()
    for actual, expected in zip([*dr, *dw, dv], [*er, *ew, ev], strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_alias():
    """Reject a write alias before the first launch."""
    args = list(_operands((16,), 64, 1, 16, 1))
    args[12] = args[13]
    with pytest.raises(RuntimeError, match="overlaps"):
        extension().intra_backward(*args)


def test_workspace_allowance():
    args = _operands((16,), 64, 1, 16, 1)
    query = extension().intra_backward_bytes
    inputs = (args[8].device.index, [0, 0], args[6], args[-1])
    assert query(*inputs) == [0, 1]
    for limit in (0, 8192):
        assert query(*inputs, limit) == [0, 1]
    with pytest.raises(RuntimeError, match="negative workspace allowance"):
        query(*inputs, -1)
