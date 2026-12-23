# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE INTRA'S CALL CONTRACT (docs/specs/kernels/intra.md#same-plane), on a card: the intra ADDS into the planes it is
given, never overwrites them -- a slot is one item's, added once, so a launch into planes of ones is bit for bit a
launch into zeros plus one (the same fp32 add of the same sum). The intra against the fp64 within-window term is its
oracle (`csrc/fsla/src/intra/tests/oracle_pair.py`)."""
from __future__ import annotations

import pytest
import torch

from csrc.fsla.src.intra.tests.shapes import SWAPPED, shaped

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


ONE_TILE = "carry-alt-k4-16x16-T64-s45259"
#: One tile pair, whole windows with four terms in one group or a group per term, then swaps across both drain passes.
CELLS = ((ONE_TILE, 0), ("carry-alt-k2-16x16x16x16-T65536-q4-s30517", 4096),
         ("carry-alt-k4-256x256-T1024-q4-s63104", 4096), SWAPPED)


@pytest.mark.parametrize(("cell", "tokens"), CELLS)
def test_the_intra_adds_into_the_planes_it_is_given(cell, tokens):
    """Into planes of ones, bit for bit the launch into zeros plus one."""
    spec = shaped(cell, tokens)
    num0, den0 = _run(spec, 0.0)
    num1, den1 = _run(spec, 1.0)
    assert torch.equal(num1, num0 + 1.0)
    assert torch.equal(den1, den0 + 1.0)


def test_only_the_play_pass_adds_to_the_planes():
    """The internal stamped descriptor reaches the same unstamped intra arm as the ordinary descriptor."""
    from fsla.engine.prefill_call import PrefillContext, descriptor_of
    from fsla.ops import intra as intra_ops
    from fsla.ops.carry import output_planes
    from measure.cells import realize
    from measure.subjects import bundle_of

    spec = shaped(ONE_TILE, 0)
    routes, values, masks, density = bundle_of(spec, realize(spec))
    num, den = output_planes(routes, values)
    plain = descriptor_of(PrefillContext(routes, values, masks, density), serving="intra")
    stamped = descriptor_of(PrefillContext(routes, values, masks, density, stamp=1), serving="intra")
    intra_ops.intra(routes, values, num, den, plain)
    assert torch.any(den > 0)
    storage = num.new_zeros(num.numel() + den.numel())
    actual_num = storage[:num.numel()].view_as(num)
    actual_den = storage[num.numel():].view_as(den)
    intra_ops.intra(routes, values, actual_num, actual_den, stamped)
    assert torch.equal(actual_num, num)
    assert torch.equal(actual_den, den)


def test_writes_cannot_overlap_inputs_or_each_other():
    """Even aligned, contiguous views with different base pointers can overlap."""
    from fsla.ops import intra as intra_ops
    from fsla.ops.carry import output_planes, scale_products
    from measure.cells import realize
    from measure.subjects import bundle_of
    from tests.descriptors import call_descriptor

    spec = shaped(ONE_TILE, 0)
    routes, values, _masks, _density = bundle_of(spec, realize(spec))
    descriptor = call_descriptor(routes, values, serving="intra")
    num, den = output_planes(routes, values)
    products = scale_products(routes)
    with pytest.raises(RuntimeError, match="intra den overlaps intra writer factor"):
        intra_ops.intra(routes, values, num, products[0], descriptor, products=products)
    with pytest.raises(RuntimeError, match="intra num overlaps intra den"):
        intra_ops.intra(routes, values, num, num.flatten()[-den.numel():].view_as(den), descriptor)
    with pytest.raises(RuntimeError, match="intra den overlaps intra values"):
        intra_ops.intra(routes, values, num, values.view(torch.float32).flatten()[-den.numel():].view_as(den),
                        descriptor)
