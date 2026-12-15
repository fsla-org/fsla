# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S ORACLE COMPARISON ON THE HOST (its pair, csrc/fsla/src/produce/tests/oracle_pair.py): its plane
comparison runs to
the end on planes in the launch's storage dtypes -- u8 rows, fp32 scales, bf16 values, the masks and the density, here the
host composition's on the same bf16 inputs -- against the fp64 composition, so every comparison's operands agree in dtype
without a card; and a planted error in a scale, a digit or a value fails it. No CUDA: nothing here launches anything."""
from __future__ import annotations

import dataclasses

import pytest
import torch
from fsla_devtools.compare import assert_slots_close

from csrc.fsla.src.produce.tests.oracle_pair import SLOTS, build, planes, want_planes
from fsla.ops.produce import Produced, produce_prefill
from fsla.routing.quant import ScaledBlock
from measure.cells import by_name

#: the producer's oracle cells at alpha 1.5 and its short shape: a tied level, both sides sparse, a group of three
CELLS = {
    "tied": "layer-w.entmax1.5.softmax-r.tied.softmax-4x5-T40-dv32-h2-s7",
    "both_sparse": "layer-w.entmax1.5.softmax-r.entmax1.5.softmax-4x5-T40-dv32-h2-s7",
    "grouped": "layer-w.entmax1.5.softmax-r.tied.entmax1.5-r.softmax.softmax-r.entmax1.5.tied-4x5-T40-q3-dv32-h2-s7",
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


def _with_block(made: Produced, level: int, **fields) -> Produced:
    """``made`` with write level ``level``'s block's fields replaced."""
    write = list(made.routes.write)
    write[level] = dataclasses.replace(write[level], **fields)
    return dataclasses.replace(made, routes=dataclasses.replace(made.routes, write=tuple(write)))


def test_a_planted_error_fails_the_comparison():
    call = build(by_name(CELLS["both_sparse"]), device="cpu")
    layer, x, ref, v_ref = call.layer, call.x, call.ref, call.v_ref
    with torch.no_grad():
        made = _host_made(layer, x)
    block: ScaledBlock = made.routes.write[0]
    digits = block.data.clone()
    digits[digits == 0] = 2
    planted = {
        "a scale": _with_block(made, 0, scale=block.scale * 1.01),
        "a digit": _with_block(made, 0, data=digits),
        "a value": dataclasses.replace(made, values=(made.values.float() * 1.05).bfloat16()),
    }
    for what, wrong in planted.items():
        try:
            assert_planes_are_the_compositions(wrong, wrong, ref, v_ref, call.levels)
        except AssertionError:
            continue
        pytest.fail(f"{what} off by a planted error passes the comparison")
