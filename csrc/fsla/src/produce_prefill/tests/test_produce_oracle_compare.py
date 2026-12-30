# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S ORACLE COMPARISON ON THE HOST (its pair, csrc/fsla/src/produce_prefill/tests/oracle_pair.py): its plane
comparison runs to
the end on planes in the launch's storage dtypes -- u8 rows, fp32 scales, bf16 values, the masks and the density, here the
host composition's on the same bf16 inputs -- against the fp64 composition, so every comparison's operands agree in dtype
without a card. No CUDA: nothing here launches anything."""
from __future__ import annotations

import dataclasses

import pytest
import torch
from fsla_devtools.compare import assert_slots_close

from csrc.fsla.src.produce_prefill.tests.oracle_pair import SLOTS, planes
from fsla.ops.produce import Produced, produce_prefill
from measure.cells import by_name
from tests.oracle.producer import build, want_planes

#: the producer's oracle cells at alpha 1.5 and its short shape: a tied level, both sides sparse, a group of three
CELLS = {
    "tied": "layer-w.entmax1.5.softmax-r.tied.softmax-4x5-T40-w96-b3-dv32-h2-s7",
    "both_sparse": "layer-w.entmax1.5.softmax-r.entmax1.5.softmax-4x5-T40-w96-b3-dv32-h2-s7",
    "grouped": "layer-w.entmax1.5.softmax-r.tied.entmax1.5-r.softmax.softmax-r.entmax1.5.tied-4x5-T40-w96-b3-q3-dv32-h2-s7",
}


def assert_planes_are_the_compositions(made, again, ref, v_ref, levels) -> None:
    """The pair's plane comparison: ``made``'s planes (its identities asserted with ``again``) against the composition's
    and the exact ``levels`` it quantizes, slot by slot under the pair's rules."""
    got, want = planes(made, again), want_planes(ref, v_ref, levels)
    for slot in want:
        assert_slots_close(got[slot], want[slot], rule=SLOTS[slot], what=slot)


def _host_made(layer, x) -> Produced:
    """The planes the launch writes, in its storage dtypes: the host composition's on the launch's own bf16 inputs, its
    masks a bit where a stored digit is nonzero (the ruled law, the launch's and the composition's)."""
    routes, values, masks, density = produce_prefill(x, layer.routing, layer._weights(x))
    return Produced(routes=routes, values=values, masks=masks, density=density, lo=None, gain=None)


@pytest.mark.parametrize("name", ("tied", "both_sparse", "grouped"))
def test_the_oracle_comparison_runs_to_the_end_on_the_launchs_dtypes(name):
    call = build(by_name(CELLS[name]), device="cpu")
    layer, x, ref, v_ref = call.layer, call.x, call.ref, call.v_ref
    with torch.no_grad():
        made, again = _host_made(layer, x), _host_made(layer, x)
    assert made.routes.write[0].scale.dtype is torch.float32 and made.values.dtype is torch.bfloat16
    assert_planes_are_the_compositions(made, again, ref, v_ref, call.levels)


def test_the_oracle_rejects_one_padded_digit_or_mask_bit_even_on_repeatable_output():
    """A single padded byte of one is inside the digit tolerance. It must fail the exact checks independently."""
    call = build(by_name(CELLS["tied"]), device="cpu")
    with torch.no_grad():
        made = _host_made(call.layer, call.x)
    logical = made.routes.topology.widths[0]
    digits = made.routes.write[0].data
    digits[..., 0, logical] = 1
    with pytest.raises(AssertionError, match="padded digit"):
        planes(made, made)
    digits[..., 0, logical] = 0
    words = made.masks.entry(made.masks.read_terms, 0)
    words[..., logical] = 1
    with pytest.raises(AssertionError, match="padded mask column"):
        planes(made, made)
    words[..., logical] = 0
    words[..., -1, 0] |= 1 << 8
    with pytest.raises(AssertionError, match="padded token bit"):
        planes(made, made)


def test_declared_logit_gain_scales_only_the_router_weights():
    cell = by_name(CELLS["grouped"])
    one, four = (build(dataclasses.replace(cell, gain=g), device="cpu") for g in (1.0, 4.0))
    assert torch.equal(one.x, four.x)
    assert torch.equal(one.weights.route_W * 4, four.weights.route_W)
    assert torch.equal(one.weights.route_bias, four.weights.route_bias)
    assert torch.equal(one.weights.gain_bias, four.weights.gain_bias)
    assert torch.equal(one.v_ref, four.v_ref)
