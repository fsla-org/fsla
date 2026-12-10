# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DECOMPOSITION THE KERNELS' GATES REST ON, checked on the references alone: ``inter(W) + intra(W)`` is the same full
recurrence for every ``W`` and equals the canonical fp64 oracle, the reason an inter-only kernel (the carry) can be
gated at all. It runs no kernel.

Symbols: ``W`` the window in tokens.
"""
from __future__ import annotations

import pytest
import torch

from measure.cells import carry_cells, realize
from tests.oracle import reference
from tests.oracle.fixtures import relative, with_gain

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda required")


def test_the_decomposition_is_exact():
    """``inter(W) + intra(W)`` is the SAME full recurrence for every ``W``, and equals the canonical fp64 oracle: the
    no-double-count claim, and the reason an inter-only kernel can be gated at all. It runs no kernel."""
    from fsla.ops.constants import READOUT_EPS
    from fsla.ops.naive import naive_fsla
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
