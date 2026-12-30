# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Both scan orders at the same saved sums and actual forward operands."""
from dataclasses import replace

import torch

from fsla.ops.constants import READOUT_EPS
from fsla.ops.prefill import training_forward
from fsla.ops.prefill_backward import SavedAttention, prefill_backward
from measure.backward import prepare
from tests.oracle.backward_inputs import attention_inputs, destinations, pair, saved_fixture
from tests.oracle.backward_reference import carry_backward_reference, intra_backward_reference, readout_seeds

__all__ = ["composed"]


@torch.no_grad()
def _prepare(cell, params):
    if params:
        raise ValueError("composed prefill backward takes no extra parameters")
    fx = saved_fixture(cell)
    call = prepare("readout_backward", fx)
    layer = fx["layer"]
    order = layer.routing.layout().preferred_order
    out = call.made.values.new_empty((call.made.routes.batch, call.tokens, call.made.routes.write_heads, layer.op_d_v))
    num, den = training_forward(call.made, None, order, out)
    return call, SavedAttention(call.made, num, den, order, layer.d_v, call.tokens)


@torch.no_grad()
def _subject(fixture):
    call, saved = fixture
    result = {}
    for read_first in (True, False):
        dr, dw, dv = prefill_backward(saved, call.inputs["dy"][:, :call.tokens], read_first=read_first)
        prefix = "ascending" if read_first else "descending"
        result[prefix + ".values"] = dv
        for side, planes in (("read", dr), ("write", dw)):
            for level, plane in enumerate(planes):
                result[f"{prefix}.{side}.{level}"] = plane
    return result


def _reference(fixture):
    call, saved = fixture
    dn, dd = readout_seeds(saved.num, saved.den, call.inputs["dy"].transpose(1, 2), READOUT_EPS)
    operands = attention_inputs(replace(call, inputs={"d_num": dn, "d_den": dd}))
    cr, cw, cv, _ = carry_backward_reference(*operands)
    ir, iw, iv = intra_backward_reference(*operands)
    read = tuple(a + b for a, b in zip(cr, ir, strict=True))
    write = tuple(a + b for a, b in zip(cw, iw, strict=True))
    values = cv + iv
    values[..., saved.logical_channels:] = 0
    want = destinations(call, read=read, write=write, values=values)
    return {f"{direction}.{name}": t for direction in ("ascending", "descending") for name, t in want.items()}, {}


_base = pair("prefill_backward", _reference, ("read", "write", "values"))
composed = replace(_base, prepare=_prepare, subject=_subject,
                   slots={f"{direction}.{key}": rule for direction in ("ascending", "descending")
                          for key, rule in _base.slots.items()})
