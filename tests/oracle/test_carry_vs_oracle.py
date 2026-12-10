# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S EXIT STATE AGAINST THE fp64 RECURRENCE, on every carried central cell, and the decomposition the carry's
gate rests on.

The carry's oracle is its arms (`csrc/fsla/src/carry/BUILD.bazel`'s `kernel_oracle`, its pair
`csrc/fsla/src/carry/tests/oracle_pair.py`): ``num``, ``den`` and the state at exit, each a slot under the carry's rule. While the
readout is a stub, an arm whose ``num`` the stub fails is owed whole, so this file holds the one slot the fold writes,
the state at exit of every carried cell: the entry loaded, every window's writes folded, stored once at the page
format's rounding, against the recurrence's state after the call's last window (`CARRY_STATE`), through the pair's own
call and reference. The decomposition test runs no kernel.

Symbols: ``W`` the window (`fsla.ops.window.window_of`, the device's), ``L`` tokens, ``C`` value channels.
"""
from __future__ import annotations

import pytest
import torch
from fsla_devtools.compare import assert_slots_close

from measure.cells import carry_cells, realize
from tests.oracle import reference
from tests.oracle.fixtures import relative, with_gain
from csrc.fsla.src.carry.tests.oracle_pair import carry
from tests.oracle.tolerances import CARRY_STATE

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda required")

#: the cells entering with a drawn state, whose exit state is held to the reference's
CARRIED = [c for c in carry_cells(tier="oracle") if c.state == "carried"]

#: OUTSIDE THE CONTRACT: a call that is not whole 64-token row tiles is refused by the kernel's entry by name; the layer pads
#: (docs/specs/interface/two-contracts.md)
_RAGGED = pytest.mark.xfail(strict=True, raises=RuntimeError, reason="the carry takes whole 64-token row tiles")


#: OWED to the planning launch: the depth-4 descriptors wait on it, and the call's descriptor check refuses them by name
_DEPTH4 = pytest.mark.xfail(strict=True, raises=RuntimeError, reason="the depth-4 descriptors are owed to carry_plan")


def _marked(cell):
    """A carried cell with the mark its refusal owes: a call not of whole 64-token tiles, a depth the planner lacks."""
    if cell.tokens % 64:
        return pytest.param(cell, marks=_RAGGED)
    return pytest.param(cell, marks=_DEPTH4) if len(cell.routing.topology) == 4 else cell


@pytest.mark.parametrize("spec", [_marked(c) for c in CARRIED], ids=[c.name for c in CARRIED])
def test_the_exit_state_is_the_fp64_reference(spec):
    """A carried cell's state at exit, every leaf's channels and mass as its planes hold them, against the recurrence's
    state after the call's last window."""
    call = carry.prepare(spec, {})
    got = carry.subject(call)
    want, cells = carry.reference(call)
    assert_slots_close(got["state"], want["state"], rule=CARRY_STATE, what=f"{spec.name} state", cell=cells["state"])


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
