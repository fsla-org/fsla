# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A multi-term read sums unnormalized term contractions and divides once."""
from __future__ import annotations

import pytest
import torch
from fsla_devtools.compare import allowances

from fsla.ops.constants import READOUT_EPS
from fsla.oracle.contract import LeafMassDecay
from fsla.oracle.naive import naive_fsla
from fsla.routing.factors import RouteFactors
from fsla.routing.types import Topology
from tests.oracle.cells import prefill_readout_cell, with_gain
from tests.oracle.draws import _decay_dials, _simplex, _topology
from tests.oracle.tolerances import PREFILL_READOUT, PREFILL_READOUT_ROUNDING, readout_share

_B, _T, _DV = 2, 12, 5
_RTOL, _ATOL = 1e-12, 1e-14


def _draw(widths, H, H_w, decayed, seed):
    gen = torch.Generator().manual_seed(seed)
    read = tuple(_simplex((_B, _T, H, w), 0.5, gen, "cpu") for w in widths)
    write = tuple(_simplex((_B, _T, H_w, w), 1.0, gen, "cpu") for w in widths)
    v = torch.randn((_B, _T, H_w, _DV), generator=gen, dtype=torch.float64)
    g_write = 0.5 + torch.rand((_B, _T, H_w), generator=gen, dtype=torch.float64)
    N = 1
    for w in widths:
        N *= w
    state = torch.rand((_B, H_w, N, _DV + 1), generator=gen, dtype=torch.float64)
    dials = _decay_dials(widths, H_w, gen, "cpu") if decayed else None
    return read, write, v, g_write, state, dials


def _run(widths, read, write, v, g_write, state, dials):
    decay = None if dials is None else LeafMassDecay(dials=dials)
    return naive_fsla(
        v, read, with_gain(write, g_write), _topology(widths, read[0].shape[2] // v.shape[2]), decay,
        initial_state=state, output_final_state=True
    )


@pytest.mark.parametrize("widths", [(4, 4), (3, 5)])
@pytest.mark.parametrize("H_w,read_terms", [(1, 1), (2, 2), (1, 3), (2, 4), (2, 8)])
@pytest.mark.parametrize("decayed", [False, True])
def test_one_ratio_from_the_terms_of_each_head(widths, H_w, read_terms, decayed):
    draw = _draw(widths, H_w * read_terms, H_w, decayed, seed=17 + 7 * read_terms + H_w)
    read, write, v, gain, state, dials = draw
    #: Give each term a different magnitude. Include cold tokens and non-unit-sum levels.
    factors = torch.linspace(0.125, 3.5, read_terms, dtype=torch.float64).repeat(H_w)
    factors = factors.expand(_B, _T, -1).clone()
    factors[:, 0] = 0
    read = with_gain(read, factors)
    y, final = _run(widths, read, write, v, gain, state, dials)
    assert y.shape == (_B, _T, H_w, _DV)
    for t in range(_T):
        sl = slice(t, t + 1)
        first = tuple(x[:, sl, ::read_terms] for x in read)
        _, state = _run(widths, first, tuple(x[:, sl] for x in write), v[:, sl], gain[:, sl], state, dials)
        sums = torch.zeros(_B, H_w, _DV + 1, dtype=torch.float64)
        for g in range(read_terms):
            a, b = (x[:, t, g::read_terms] for x in read)
            weights = (a.unsqueeze(-1) * b.unsqueeze(-2)).flatten(-2)
            sums += (weights.unsqueeze(-1) * state).sum(dim=2)
        expected = sums[..., :-1] / (sums[..., -1:] + READOUT_EPS)
        torch.testing.assert_close(y[:, t], expected, rtol=_RTOL, atol=_ATOL)
    torch.testing.assert_close(final, state, rtol=_RTOL, atol=_ATOL)


def test_an_interleaved_term_assignment_changes_the_output():
    widths = (4, 4)
    read, *rest = _draw(widths, 4, 2, True, seed=5)
    y, _ = _run(widths, read, *rest)
    wrong, _ = _run(widths, tuple(x[:, :, [0, 2, 1, 3]] for x in read), *rest)
    assert not torch.allclose(y, wrong, rtol=_RTOL, atol=_ATOL)


def test_the_write_heads_must_divide_the_term_planes():
    read, write, v, g_write, state, _ = _draw((4, 4), 3, 2, False, seed=3)
    with pytest.raises(ValueError, match="must divide the term planes"):
        _run((4, 4), read, write, v, g_write, state, None)


def test_the_decay_is_the_write_heads():
    read, write, v, g_write, state, _ = _draw((4, 4), 4, 2, False, seed=4)
    dials = _decay_dials((4, 4), 4, torch.Generator().manual_seed(4), "cpu")
    with pytest.raises(ValueError, match="write heads H_w=2"):
        _run((4, 4), read, write, v, g_write, state, dials)


@pytest.mark.parametrize("window", [1, 2])
def test_opposite_terms_cancel_but_their_magnitudes_add(monkeypatch, window):
    monkeypatch.setattr("fsla.ops.window.window_of", lambda: window)
    topology = Topology.opaque((2,), read_terms=2)
    reads = torch.eye(2).expand(1, 2, 2, 2)
    writes = torch.eye(2).reshape(1, 2, 1, 2)
    routes = RouteFactors.from_levels(topology, (reads,), (writes,))
    values = torch.tensor([-1., 1.]).reshape(1, 2, 1, 1)
    read, write = routes.dequantized()
    y, _ = naive_fsla(values, read, write, topology, None, output_final_state=False)
    assert y[0, 1, 0, 0] == 0
    allowance, _ = allowances(y, PREFILL_READOUT, prefill_readout_cell(routes, values, y))
    error = readout_share(2)
    expected = (1 + PREFILL_READOUT_ROUNDING) * 2 * error / ((1 - error) * (2 + READOUT_EPS))
    assert allowance.shape == y.shape
    assert allowance[0, 1, 0, 0].item() == pytest.approx(expected)


@pytest.mark.parametrize("declared", [1, 3])
def test_the_topologys_read_terms_must_be_the_planes_ratio(declared):
    read, write, v, g_write, state, _ = _draw((4, 4), 4, 2, False, seed=6)
    with pytest.raises(ValueError, match=f"read_terms={declared}"):
        naive_fsla(v, read, with_gain(write, g_write), _topology((4, 4), declared), None, initial_state=state)
