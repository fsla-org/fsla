# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Signed state, structural writer support, value ownership and tail-only loss."""
from __future__ import annotations

import pytest
import torch

import fsla
from fsla.operands.factors import RouteFactors
from fsla.ops import backward
from fsla.ops.produce import Produced
from fsla.topology import Topology

pytestmark = pytest.mark.cuda


def _draw(widths, channels, terms, logical, *, heads=1, sparse=False):
    tokens = -(-logical // 64) * 64
    topology = Topology(widths)
    read = [torch.ones(1, tokens, heads * terms, w, device="cuda") for w in widths]
    write = [torch.ones(1, tokens, heads, w, device="cuda") for w in widths]
    for g in range(terms):
        read[0][:, :, g::terms] *= 2 ** (g % 3)
    if sparse:
        # Unequal packet lengths, including an empty list, with a different pattern per term.
        for g in range(terms):
            t = torch.arange(tokens, device="cuda")[:, None]
            i = torch.arange(widths[-1], device="cuda")[None, :]
            read[-1][0, :, g::terms, :] *= (((t + 3 * g) % 19 > i % 13) & (i != 0))[:, None, :]
    for rows in read + write:
        rows[:, logical:] = 0
    routes = RouteFactors.from_levels(topology, read, write)
    masks, density = fsla.masks_and_density(routes)
    v = torch.zeros(1, tokens, heads, channels, dtype=torch.bfloat16, device="cuda")
    v[:, :logical, :, 0], v[:, :logical, :, -1] = 1, -2
    return Produced(routes, v, masks, density, None, None, None)


def _terms(made):
    r = made.routes
    dn = torch.zeros(1, r.write_heads, r.tokens, made.values.shape[-1], device="cuda")
    dd = torch.zeros(dn.shape[:-1], device="cuda")
    dw = [torch.full_like(level.data, 3, dtype=torch.float32) for level in r.write]
    dv = torch.full_like(made.values, 5, dtype=torch.float32)
    return dn, dd, dw, dv


def _segment(widths, channels, terms, logical, *, sparse=False, dense_reads=False):
    made = _draw(widths, channels, terms, logical, sparse=sparse)
    r = made.routes
    if dense_reads:
        dense = [[True] * len(widths)] * terms + [[False] * len(widths)]
        masks, density = fsla.masks_and_density(r, dense=dense)
        made = Produced(r, made.values, masks, density, None, None, None)
    dn, dd, dw, dv = _terms(made)
    dn[:, :, :logical, 0], dn[:, :, :logical, -1] = 1, -0.5
    dd[:, :, :logical] = 1 - 2 * (torch.arange(logical, device="cuda") % 2)
    state = torch.zeros(1, 1, r.topology.N, channels + 1, device="cuda")
    state[..., 0], state[..., -2], state[..., -1] = 0.5, -0.25, -0.25
    order = tuple(reversed(range(len(widths))))
    backward.bind_carry_backward_write(made, dn, dd, dw, dv, state, order=order, logical_tokens=logical)()
    expected = torch.full_like(dv, 5)
    expected[:, :logical, :, 0] += r.topology.N * 0.5
    expected[:, :logical, :, -1] -= r.topology.N * 0.25
    assert torch.equal(dv, expected)
    for width, plane in zip(widths, dw, strict=True):
        want = torch.full_like(plane, 3)
        want[:, :, :logical] += 0.75 * (r.topology.N // width)
        assert torch.equal(plane, want)

    # Only the last level varies over leaves. It is the outer storage coordinate.
    weights = r.read[-1].data[0, :, :logical].float() / 255
    weights *= torch.tensor([2 ** (g % 3) for g in range(terms)], device="cuda")[:, None, None]
    total = weights.sum(0).T
    want = torch.zeros_like(state)
    span = r.topology.N // widths[-1]
    count = total.sum(1).repeat_interleave(span)
    mass = (total * dd[0, 0, :logical]).sum(1).repeat_interleave(span)
    want[..., 0], want[..., -2], want[..., -1] = count + 0.5, -count * 0.5 - 0.25, mass - 0.25
    assert torch.equal(state, want)


def test_one_cta_adjoint():
    _segment((16,), 32, 3, 47)
    _segment((16, 16), 64, 1, 63, sparse=True)


@pytest.mark.parametrize(("widths", "channels", "terms", "logical"), [
    ((16,), 72, 3, 47),
    ((16, 16), 8, 16, 257),
    ((32, 32), 40, 3, 63),
    ((16, 16, 16), 64, 2, 527),
    ((16, 16, 16, 16), 128, 1, 63),
])
def test_signed_tokens_and_term_ownership(widths, channels, terms, logical):
    _segment(widths, channels, terms, logical, sparse=True)


def test_whole_window_shares_digit_rows_across_ranks_only_within_each_term():
    _segment((16, 16, 16), 64, 3, 4096, dense_reads=True)


def test_loss_on_tail_only():
    made = _draw((16,), 32, 3, 4160, heads=2)
    dn, dd, dw, dv = _terms(made)
    dn[0, :, 4096:, 0] = torch.tensor([1, -2], device="cuda")[:, None]
    dd[:, :, 4096:] = -0.5
    backward.bind_carry_backward_write(made, dn, dd, dw, dv, None, order=(0,), logical_tokens=4160)()
    expected = torch.full_like(dv, 5)
    expected[0, :4096, 0, 0] += 16 * 7 * 64
    expected[0, :4096, 1, 0] -= 16 * 7 * 128
    assert torch.equal(dv, expected)
    expected = torch.full_like(dw[0], 3)
    expected[0, 0, :4096] += 7 * 32
    expected[0, 1, :4096] -= 7 * 160
    assert torch.equal(dw[0], expected)


def test_single_row_tail_then_full_window():
    window = 4096
    logical = 2 * window + 1
    made = _draw((16, 16, 16), 72, 3, logical)
    dn, dd, dw, dv = _terms(made)
    # Reverse visits the one-row tail first. The middle window cancels half its contribution.
    for row, gain in ((2 * window, 1), (window, -0.5)):
        dn[0, 0, row, 0] = gain
        dn[0, 0, row, -1] = -0.5 * gain
        dd[0, 0, row] = -0.5 * gain
    backward.bind_carry_backward_write(made, dn, dd, dw, dv, None, order=(2, 1, 0), logical_tokens=logical)()

    # Read terms weigh 1, 2 and 4. The writer dot including signed mass is 1 + 1 - 0.5.
    leaves = made.routes.topology.N
    values = torch.full_like(dv, 5)
    digits = torch.full_like(dw[0], 3)
    for start, gain in ((0, 0.5), (window, 1)):
        rows = slice(start, start + window)
        values[0, rows, 0, 0] += 7 * gain * leaves
        values[0, rows, 0, -1] -= 0.5 * 7 * gain * leaves
        digits[0, 0, rows] += 1.5 * 7 * gain * (leaves // 16)
    assert torch.equal(dv, values)
    for plane in dw:
        assert torch.equal(plane, digits)


def test_writer_zero_keeps_structural_gradient_and_distinct_channels():
    from fsla.operands.masks import PREFILL, Masks, density_of_masks, pack_tokens

    made = _draw((16,), 72, 16, 64)
    r = made.routes
    r.write[0].data[..., :2] = 0
    live = torch.ones(1, 64, 1, 16, dtype=torch.bool, device="cuda")
    live[..., 1] = False
    masks = Masks(PREFILL, made.masks.read, (pack_tokens(live),))
    made = Produced(r, made.values, masks, density_of_masks(r, masks), None, None, None)
    dn, dd, dw, dv = _terms(made)
    state = torch.zeros(1, 1, 16, 73, device="cuda")
    state[..., :72] = torch.arange(72, device="cuda")
    state[..., 0] = torch.arange(16, device="cuda")
    state[..., -2:] = -1
    initial = state.clone()
    backward.bind_carry_backward_write(made, dn, dd, dw, dv, state, order=(0,), logical_tokens=64)()
    expected = torch.arange(16, device="cuda", dtype=torch.float32) + 4
    expected[1] = 3
    assert torch.equal(dw[0], expected.expand_as(dw[0]))
    assert torch.equal(dv, (5 + initial[0, 0, 2:, :72].sum(0)).expand_as(dv))
    assert torch.equal(state, initial)
