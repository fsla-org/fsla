# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE INTRA'S CALL CONTRACT (docs/specs/kernels/intra.md#same-plane), on a card: the intra ADDS into the planes it is
given, never overwrites them -- a slot is one item's, added once, so a launch into planes of ones is bit for bit a
launch into zeros plus one (the same fp32 add of the same sum) -- and a call past what its grid holds is refused by name
before any launch (`hardware/kernels/prefill/parts/call.json`'s `batch_terms`). The intra against the fp64 within-window
term is its oracle (`csrc/fsla/src/intra/tests/oracle_pair.py`)."""
from __future__ import annotations

import dataclasses

import pytest
import torch

pytestmark = [pytest.mark.cuda]


def _run(spec, fill: float):
    """``(num, den)``: one intra launch over the cell's bundle into fp32 planes of ``fill`` at the values' width."""
    from fsla.ops import intra as intra_ops
    from measure.cells import realize
    from measure.subjects import bundle_of
    from tests.descriptors import call_descriptor

    routes, values, _masks, _density = bundle_of(spec, realize(spec))
    B, T, H = routes.batch, routes.tokens, routes.write_heads
    num = torch.full((B, H, T, values.shape[-1]), fill, dtype=torch.float32, device=values.device)
    den = torch.full((B, H, T), fill, dtype=torch.float32, device=values.device)
    intra_ops.intra(routes, values, num, den, call_descriptor(routes, values, serving="intra"))
    torch.cuda.synchronize()
    return num, den


#: one tile pair; then whole windows, each stage of every ring used again: four terms in one group, and two groups
#: with slices through the swap slots (a cell, and the tokens it is run at where they are not its own)
CELLS = (("carry-alt-k4-16x16-T64-s45259", 0), ("carry-alt-k2-16x16x16x16-T65536-q4-s30517", 4096),
         ("carry-alt-k4-256x256-T1024-q4-s63104", 4096))


@pytest.mark.parametrize(("cell", "tokens"), CELLS)
def test_the_intra_adds_into_the_planes_it_is_given(cell, tokens):
    """Into planes of ones, bit for bit the launch into zeros plus one."""
    from measure.cells import by_name

    spec = by_name(cell)
    if tokens:
        spec = dataclasses.replace(spec, tokens=tokens)
    num0, den0 = _run(spec, 0.0)
    num1, den1 = _run(spec, 1.0)
    assert torch.equal(num1, num0 + 1.0)
    assert torch.equal(den1, den0 + 1.0)


@pytest.mark.parametrize(("batch", "heads", "named"), ((65_536, 1, "sequences"), (1, 65_536, "write heads")))
def test_a_call_past_the_grids_axes_is_refused_by_name(batch, heads, named):
    """One more sequence, or write head, than a grid's axis holds: every operand is the call's own shape, so the refusal
    is the axis's alone, and the planes are as they were."""
    from fsla.ops._ext import extension
    from fsla.routing.types import Topology
    from tests.descriptors import prefill_descriptor

    T, width, d_v = 64, 16, 8
    descriptor = prefill_descriptor(Topology.opaque((width,), read_terms=1), d_v=d_v, decay=False, tokens=T,
                                    batch_terms=batch * heads, stateful=False, serving="intra")
    rows = torch.zeros((batch, heads, 1, 1, T, width), dtype=torch.uint8, device="cuda")
    factors = torch.ones((batch, heads, T), device="cuda")
    values = torch.zeros((batch, T, heads, d_v), dtype=torch.bfloat16, device="cuda")
    num = torch.ones((batch, heads, T, d_v), device="cuda")
    den = torch.ones((batch, heads, T), device="cuda")
    with pytest.raises(RuntimeError, match=f"intra takes 1 to 65535 {named}, got 65536"):
        extension().intra(num, den, [rows], [rows], factors, factors, values, list(descriptor.words), False)
    torch.cuda.synchronize()
    assert bool((num == 1).all()) and bool((den == 1).all())
