# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DECOMPOSITION THE KERNELS' GATES REST ON, checked on the references alone: ``inter(W) + intra(W)`` is the same full
recurrence for every ``W`` and equals the canonical fp64 oracle, the reason an inter-only kernel (the carry) can be
gated at all; the composed prefill's gate (`tests/oracle/tolerances.py`: PREFILL_READOUT) fails the inter term alone, so
a call that dropped the intra could not pass it; and that gate, per slot, fails what a global max passes
(docs/guides/testing.md). None runs a kernel.

Symbols: ``W`` the window in tokens.
"""
from __future__ import annotations

import pytest
import torch
from fsla_devtools.compare import allowances, assert_slots_close

from fsla.ops.naive import naive_fsla
from fsla.ops.window import window_of
from measure.cells import by_name, carry_cells, realize
from measure.subjects import bundle_of
from tests.oracle import reference
from tests.oracle.fixtures import prefill_readout_cell, relative, with_gain
from tests.oracle.tolerances import PREFILL_READOUT

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda required")


def test_the_decomposition_is_exact():
    """``inter(W) + intra(W)`` is the SAME full recurrence for every ``W``, and equals the canonical fp64 oracle: the
    no-double-count claim, and the reason an inter-only kernel can be gated at all. It runs no kernel."""
    from fsla.ops.constants import READOUT_EPS
    from tests.oracle.oracle_fixtures import _topology

    spec = next(c for c in carry_cells(tier="oracle") if c.name == "carry-dense-16x16-T1024-s3777")
    read, write, gain, v = realize(spec).doubles()
    tot = None
    for W in (1, 8, 64):
        ni, di, _ = reference.inter_reference(read, with_gain(write, gain), v, spec.routing.topology, W)
        na, da = reference.intra_reference(read, with_gain(write, gain), v, spec.routing.topology, W)
        cur = (ni + na, di + da)
        if tot is None:
            tot = cur
        else:
            assert relative(cur[0], tot[0]) < 1e-12
            assert relative(cur[1], tot[1]) < 1e-12
    topology = _topology(spec.routing.topology)
    y, _ = naive_fsla(v, read, with_gain(write, gain), topology, None, output_final_state=False)
    assert relative(tot[0] / (tot[1][..., None] + READOUT_EPS), y) < 1e-10


def _oracle(routes, values):
    """`fsla.ops.naive.naive_fsla` on the bundle's own operands: ``(y, state)``."""
    read, write = routes.dequantized()
    return naive_fsla(values.double(), tuple(x.double() for x in read), tuple(x.double() for x in write), routes.topology,
                      None, output_final_state=True)


def test_the_per_slot_rule_fails_what_a_global_max_passes():
    """The rule the cells are graded in can fail (docs/guides/testing.md): the slot held tightest moved by a hundredth
    of the readout's largest magnitude passes a global max-relative test at 2% and fails per slot."""
    spec = by_name("carry-alt-k4-256x256-T1024-s26361")
    routes, values, _masks, _density = bundle_of(spec, realize(spec))
    want_y, _ = _oracle(routes, values)
    cell = prefill_readout_cell(routes, values, want_y)
    allowance, _ = allowances(want_y, PREFILL_READOUT, cell)
    i = int(torch.argmin(allowance.flatten()))
    moved = 0.01 * float(want_y.abs().max())
    assert float(allowance.flatten()[i]) < moved, "the tightest slot's allowance is under a hundredth of the readout's largest"
    planted = want_y.clone()
    planted.view(-1)[i] += moved
    assert float((planted - want_y).abs().max()) <= 0.02 * float(want_y.abs().max())
    with pytest.raises(AssertionError, match="off the oracle"):
        assert_slots_close(planted, want_y, rule=PREFILL_READOUT, what="planted", cell=cell)


def test_the_intra_term_is_actually_present():
    """NON-VACUITY: the inter term alone fails the op's gate on a multi-window cell, so a call that dropped the intra
    (or the carry) could not pass. Runs no kernel."""
    spec = by_name("carry-alt-k4-256x256-T1024-s26361")
    routes, values, _masks, _density = bundle_of(spec, realize(spec))
    read, write = routes.dequantized()
    num, den, _ = reference.inter_reference(
        tuple(x.double() for x in read), tuple(x.double() for x in write), values.double(), routes.topology.widths, window_of()
    )
    want_y, _ = _oracle(routes, values)
    with pytest.raises(AssertionError, match="off the oracle"):
        assert_slots_close(num / (den[..., None] + 1e-5), want_y, rule=PREFILL_READOUT, what="inter alone",
                           cell=prefill_readout_cell(routes, values, want_y))
