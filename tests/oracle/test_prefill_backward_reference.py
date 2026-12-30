# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Prefill backward splits at the forward window boundary.

The CARRY half plus the INTRA half of every cotangent equals ``torch.autograd``
through the whole operator, in fp64 -- so a window-grid disagreement, a
double-counted diagonal or a dropped tile pair in the GRADIENT has nowhere to hide
either.
"""
from __future__ import annotations

import math

import pytest
import torch

from fsla.ops.constants import READOUT_EPS
from fsla.oracle.naive import naive_fsla
from fsla.topology import Topology
from tests.oracle.backward_reference import (
    carry_backward_reference,
    intra_backward_reference,
    readout_seeds,
)
from tests.oracle.cells import simplex, with_gain
from tests.oracle.reference import inter_reference, intra_reference

CELLS = [
    #: (widths, T, W, d_v, k_tok, gain_is_one)
    ((16, 16), 32, 8, 4, None, True),
    ((16, 16), 32, 8, 4, None, False),
    ((16, 16), 24, 8, 4, 3, False),
    ((8, 8, 8), 16, 8, 4, None, False),
    ((8, 8, 8), 16, 8, 4, 2, False),
]


def _draw(widths, T, d_v, k_tok, gain_is_one, seed, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    shape = (1, T, 1)
    read = tuple(simplex(shape + (w,), k_tok, gen, device) for w in widths)
    write = tuple(simplex(shape + (w,), k_tok, gen, device) for w in widths)
    if gain_is_one:
        gw = torch.ones(*shape, device=device, dtype=torch.float64)
    else:
        gw = torch.rand(*shape, device=device, dtype=torch.float64, generator=gen) + 0.5
    v = torch.randn(*shape, d_v, device=device, dtype=torch.float64, generator=gen)
    return read, write, gw, v, gen


def _combined(read, write, v, widths, window, state_in):
    num, den, state = inter_reference(read, write, v, widths, window, state_in)
    n_i, d_i = intra_reference(read, write, v, widths, window)
    return num + n_i, den + d_i, state


@pytest.mark.parametrize("widths,T,window,d_v,k_tok,gain_is_one", CELLS)
@pytest.mark.parametrize("chained", [False, True])
def test_backward_decomposition_is_exact(widths, T, window, d_v, k_tok, gain_is_one, chained):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    read, write, gw, v, gen = _draw(widths, T, d_v, k_tok, gain_is_one, 7, device)
    #: the drawn gain a producer's, folded into write level 0: its gradient is that level's
    write = with_gain(write, gw)
    N = 1
    for w in widths:
        N *= w
    state_in = (0.1 * torch.randn(1, 1, N, d_v + 1, device=device, dtype=torch.float64,
                                 generator=gen)) if chained else None

    leaves = [t.clone().requires_grad_(True) for t in read + write]
    vv = v.clone().requires_grad_(True)
    sv = None if state_in is None else state_in.clone().requires_grad_(True)
    D = len(widths)
    num, den, state = _combined(tuple(leaves[:D]), tuple(leaves[D:]), vv, widths, window, sv)

    d_num = torch.randn_like(num)
    d_den = torch.randn_like(den)
    d_state_out = torch.randn_like(state)
    inputs = leaves + [vv] + ([sv] if sv is not None else [])
    got = torch.autograd.grad((num, den, state), inputs, (d_num, d_den, d_state_out))

    c_read, c_write, c_v, c_sin = carry_backward_reference(
        read, write, v, widths, window, d_num, d_den, state_in, d_state_out)
    i_read, i_write, i_v = intra_backward_reference(read, write, v, widths, window, d_num, d_den)

    want = ([c_read[l] + i_read[l] for l in range(D)]
            + [c_write[l] + i_write[l] for l in range(D)]
            + [c_v + i_v] + ([c_sin] if sv is not None else []))
    names = ([f"d_read[{l}]" for l in range(D)] + [f"d_write[{l}]" for l in range(D)]
             + ["d_v"] + (["d_state_in"] if sv is not None else []))
    for name, a, b in zip(names, got, want):
        scale = max(1e-30, float(b.abs().max()))
        err = float((a - b).abs().max()) / scale
        assert err < 1e-12, f"{name}: relative {err:.3e}"


def test_readout_seeds_match_autograd_through_the_divide():
    """The seam's own formulas, against autograd through ``num/(den+eps)``."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=device).manual_seed(3)
    num = torch.randn(2, 5, 3, 4, device=device, dtype=torch.float64, generator=gen)
    den = torch.rand(2, 5, 3, device=device, dtype=torch.float64, generator=gen)
    dy = torch.randn_like(num)
    n = num.clone().requires_grad_(True)
    d = den.clone().requires_grad_(True)
    y = n / (d[..., None] + READOUT_EPS)
    g_num, g_den = torch.autograd.grad(y, (n, d), dy)
    s_num, s_den = readout_seeds(num, den, dy, READOUT_EPS)
    assert float((g_num - s_num).abs().max()) < 1e-14
    assert float((g_den - s_den).abs().max()) / max(1e-30, float(g_den.abs().max())) < 1e-12


def _split_carry(read, write, v, widths, window, seeds, state, ds):
    """Replay the first segment, then pass the tail's entry adjoint back across the split."""
    def arguments(sl):
        return tuple(x[:, sl] for x in read), tuple(x[:, sl] for x in write), v[:, sl], widths, window

    first = arguments(slice(0, window))
    _, _, boundary = inter_reference(*first, state)
    tail = carry_backward_reference(*arguments(slice(window, None)), *(x[:, window:] for x in seeds), boundary, ds)
    head = carry_backward_reference(*first, *(x[:, :window] for x in seeds), state, tail[-1])

    def join(a, b):
        return tuple(torch.cat(pair, 1) for pair in zip(a, b, strict=True))

    return join(head[0], tail[0]), join(head[1], tail[1]), torch.cat((head[2], tail[2]), 1), head[3]


@pytest.mark.parametrize("terms,tokens,window", [(1, 7, 8), (2, 17, 8), (4, 8, 8), (16, 9, 8)])
@pytest.mark.parametrize("seed_output,seed_state", [(True, False), (False, True), (True, True)])
def test_joint_normalized_derivative_against_naive(terms, tokens, window, seed_output, seed_state):
    """The same seed reaches every term. A tail-only loss must reach earlier writes and values."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=device).manual_seed(73)
    B, H, C, widths = 2, 2, 3, (3, 5)
    read = tuple(simplex((B, tokens, H * terms, w), None, gen, device) for w in widths)
    write = tuple(simplex((B, tokens, H, w), None, gen, device) for w in widths)
    options = dict(generator=gen, device=device, dtype=torch.float64)
    read = with_gain(read, 0.1 + torch.rand(B, tokens, H * terms, **options))
    write = with_gain(write, 0.5 + torch.rand(B, tokens, H, **options))
    v = torch.randn(B, tokens, H, C, **options)
    state = torch.rand(B, H, math.prod(widths), C + 1, **options)

    num, den, _ = _combined(read, write, v, widths, window, state)
    num = num.unflatten(2, (H, terms)).sum(3)
    den = den.unflatten(2, (H, terms)).sum(3)
    dy = torch.zeros_like(num)
    if seed_output:
        dy[:, -1] = torch.randn(B, H, C, **options)
    ds = torch.randn(state.shape, **options) if seed_state else torch.zeros_like(state)
    seeds = readout_seeds(num, den, dy, READOUT_EPS)
    scans = [carry_backward_reference(read, write, v, widths, window, *seeds, state, ds)]
    if tokens > window:
        scans.append(_split_carry(read, write, v, widths, window, seeds, state, ds))
    ir, iw, iv = intra_backward_reference(read, write, v, widths, window, *seeds)

    inputs = [x.requires_grad_() for x in (*read, *write, v, state)]
    y, final = naive_fsla(v, read, write, Topology(widths), None, initial_state=state, output_final_state=True)
    torch.testing.assert_close(y, num / (den[..., None] + READOUT_EPS), rtol=1e-12, atol=1e-14)
    expected = torch.autograd.grad((y, final), inputs, (dy, ds))
    for cr, cw, cv, cs in scans:
        actual = [c + i for c, i in zip((*cr, *cw, cv), (*ir, *iw, iv), strict=True)] + [cs]
        for value, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(value, reference, rtol=1e-12, atol=1e-14)
    if seed_output and not seed_state and tokens > window:
        assert torch.count_nonzero(expected[len(widths)][:, :window])
        assert torch.count_nonzero(expected[-2][:, :window])


@pytest.mark.parametrize("window", [1, 2])
def test_zero_mass_allows_gradients_into_zero_factors(window):
    """The final read and first write are disjoint. One omitted factor restores the path."""
    read = (torch.tensor([[[[0., 0.]], [[0., 1.]]]], dtype=torch.float64),)
    write = (torch.tensor([[[[1., 0.]], [[0., 0.]]]], dtype=torch.float64),)
    v = torch.tensor([[[[2.]], [[0.]]]], dtype=torch.float64)
    num, den, _ = _combined(read, write, v, (2,), window, None)
    assert not den.any()
    seeds = readout_seeds(num, den, torch.ones_like(v), READOUT_EPS)
    cr, cw, *_ = carry_backward_reference(read, write, v, (2,), window, *seeds)
    ir, iw, _ = intra_backward_reference(read, write, v, (2,), window, *seeds)
    assert (cr[0] + ir[0])[0, 1, 0, 0] == 2 / READOUT_EPS
    assert (cw[0] + iw[0])[0, 0, 0, 1] == 2 / READOUT_EPS
