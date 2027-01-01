# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE INTRA'S ROLES TOGETHER (docs/guides/blackwell/intra.md#hand-offs), on a card: a launch returns on every shape of
the nest -- one tile pair, half a window, a whole window with both read blocks, two write stages a tile pair, four
terms over a whole window (a group a term, a row reduced between the drain's two passes), swapped slices across both passes
and four terms of four 16-digit levels in one group over a whole window -- and its sums are the fp64
within-window term's, slot by slot under the intra's rule. The oracle's arms grade every cell
(`csrc/fsla/src/intra/tests/oracle_pair.py`); these are the kernel's first run of a change."""
from __future__ import annotations

import math

import pytest
import torch
from fsla_devtools.compare import Cell, assert_slots_close

from csrc.fsla.src.intra.tests.shapes import SWAPPED, shaped

pytestmark = [pytest.mark.cuda]

#: a cell, and the tokens it is run at where they are not its own
CELLS = (("carry-alt-k4-16x16-T64-s45259", 0), ("carry-alt-k4-256x256-T1024-s26361", 0),
         ("carry-alt-k4-256x256-T4096-s39032", 0), ("carry-alt-k2-16x16x16x16-T2048-carried-s41239", 0),
         ("carry-alt-k4-256x256-T1024-q4-s63104", 4096), ("carry-alt-k2-16x16x16x16-T65536-q4-s30517", 4096),
         SWAPPED)


def _reference(read, write, values, widths, window):
    """The oracle's within-window term, a digit of the outermost level at a time where a card cannot hold every leaf at
    once: the term is a sum over leaves, so each digit's share is the oracle's own over the levels inside it."""
    from tests.oracle import reference as oracle

    if math.prod(widths) <= 2**16:
        return oracle.intra_reference(read, write, values, widths, window)
    num, den = 0, 0
    for digit in range(widths[0]):
        r, w = ([side[0][..., digit:digit + 1] * side[1], *side[2:]] for side in (read, write))
        share, mass = oracle.intra_reference(r, w, values, widths[1:], window)
        num, den = num + share, den + mass
    return num, den


@pytest.mark.parametrize(("cell", "tokens"), CELLS)
def test_a_launch_returns_the_within_window_term(cell, tokens):
    """Into zeroed planes, against the reference at the window the intra's arms are compiled for."""
    from measure.cells import realize
    from measure.subjects import bundle_of

    spec = shaped(cell, tokens)
    routes, values, _masks, _density = bundle_of(spec, realize(spec))
    _check_intra(routes, values)


@pytest.mark.parametrize("widths", [(13, 35), (25, 95), (129, 193)])
@torch.no_grad()
def test_intra_consumes_padded_producer_rows(widths):
    """A tied term, two planes per sequence and a partial tile. Two 256-wide levels force separate term groups."""
    from fsla.ops.produce import produce_prefill
    from fsla.routing.types import entmax, softmax, tied
    from tests.oracle.producer_inputs import biased_layer

    layer, routing = biased_layer(widths, (entmax(1.5), softmax()),
                                  ((tied(), entmax(2.0)), (softmax(), entmax(1.5))),
                                  hidden=72, heads=2, d_v=32, seed=53)
    x = torch.randn(2, 143, 72, device="cuda", dtype=torch.bfloat16)
    routes, values, _, _ = produce_prefill(x, routing, layer._weights(x), whole_tiles=True)
    assert routes.tokens == 192
    _check_intra(routes, values)


@pytest.mark.parametrize(("widths", "terms", "channels", "tokens"), [
    ((16, 128, 32), 5, 88, 2112),
    ((16, 16), 16, 8, 192),
])
@torch.no_grad()
def test_short_final_term_group(widths, terms, channels, tokens):
    """Groups of 2+2+1 across both drain passes and 11+5 at the smallest value width."""
    from fsla.ops.produce import produce_prefill
    from fsla.routing.types import softmax
    from tests.oracle.producer_inputs import biased_layer

    levels = (softmax(),) * len(widths)
    layer, routing = biased_layer(widths, levels, (levels,) * terms, hidden=64, heads=1, d_v=channels, seed=41)
    x = torch.randn(1, tokens, 64, device="cuda", dtype=torch.bfloat16)
    routes, values, _, _ = produce_prefill(x, routing, layer._weights(x), whole_tiles=True)
    _check_intra(routes, values)


def _check_intra(routes, values):
    from fsla.ops import intra as intra_ops
    from fsla.ops.window import window_of
    from tests.descriptors import call_descriptor
    from tests.oracle.cells import sum_terms
    from tests.oracle.tolerances import INTRA_DEN, INTRA_NUM

    B, T, H = routes.batch, routes.tokens, routes.write_heads
    num = torch.zeros((B, H, T, values.shape[-1]), dtype=torch.float32, device=values.device)
    den = torch.zeros((B, H, T), dtype=torch.float32, device=values.device)
    intra_ops.bind_intra(routes, values, num, den, call_descriptor(routes, values, serving="intra"))()
    torch.cuda.synchronize()

    window = window_of()
    read, write = routes.dequantized()
    read, write = tuple(x.double() for x in read), tuple(x.double() for x in write)
    widths = routes.topology.widths
    want_num, want_den = _reference(read, write, values.double(), widths, window)
    magnitude, _ = _reference(read, write, values.double().abs(), widths, window)
    want_num, want_den, magnitude = (sum_terms(routes, x) for x in (want_num, want_den, magnitude))
    got_num, got_den = num.transpose(1, 2).double(), den.transpose(1, 2).double()
    assert bool((want_den > 0).any()), "the cell has no within-window mass to compare"
    assert_slots_close(got_den, want_den, rule=INTRA_DEN, cell=Cell(magnitudes=want_den), what="intra denominator")
    assert_slots_close(got_num, want_num, rule=INTRA_NUM, cell=Cell(magnitudes=magnitude), what="intra numerator")
