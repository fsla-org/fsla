# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE INTRA'S CALL CONTRACT (docs/specs/kernels/intra.md#same-plane), on a card: the intra ADDS into the planes it is
given, never overwrites them -- a slot is one item's, added once, so a launch into planes of ones is bit for bit a
launch into zeros plus one (the same fp32 add of the same sum). The intra against the fp64 within-window term is its
oracle (`csrc/fsla/src/intra/tests/oracle_pair.py`)."""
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
