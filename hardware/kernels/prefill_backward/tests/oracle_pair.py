# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Both scan orders at the same saved sums and actual forward operands."""
from dataclasses import replace
from math import prod

import torch

from csrc.fsla.src.carry_backward_read.tests.oracle_pair import _magnitudes as read_magnitudes
from csrc.fsla.src.carry_backward_write.tests.oracle_pair import _magnitudes as write_magnitudes
from fsla.ops.constants import READOUT_EPS
from fsla.ops.prefill import training_forward
from fsla.ops.prefill_backward import SavedAttention, prefill_backward
from measure.backward import prepare
from tests.oracle.backward_inputs import attention_inputs, destinations, pair, saved_fixture
from tests.oracle.backward_reference import carry_backward_reference, intra_backward_reference, readout_seeds
from tests.oracle.tolerances import ATTENTION_GRADIENT, AttentionGradientCell, IntraGradientCell, ReverseCell

__all__ = ["composed", "gradient_cells"]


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


def gradient_cells(call, operands, local, dots, mass, logical_channels, *, entry=None, terminal=None, total=None,
                   projection=0):
    """Propagate operand magnitudes through the same causal and cross-window partitions."""
    routes = call.made.routes
    widths = routes.topology.padded_widths
    channels = call.made.values.size(-1)
    share = 32 if channels < 64 else 64
    slices = -(-channels // share)
    leaves = prod(widths)
    absolute = (*operands[:-1], mass)
    dr, _ = read_magnitudes(absolute, entry)
    dw, dv, previous = write_magnitudes(absolute, terminal)
    dv[..., logical_channels:] = 0
    local[2][..., logical_channels:] = 0
    scanned = destinations(call, read=dr, write=dw, values=dv)
    within = destinations(call, read=local[0], write=local[1], values=local[2])
    products = destinations(call, read=dots[0], write=dots[1])

    cells = {}
    for key, plane in scanned.items():
        side = key.split(".")[0]
        pushes = leaves // 16 if side == "values" else slices * (leaves // widths[int(key.split(".")[1])])
        scan = ReverseCell(magnitudes=plane, depth=len(widths), tokens=total or routes.tokens, share=share,
                           pushes=pushes, terms=routes.read_terms, leaves=leaves)
        intra = IntraGradientCell(magnitudes=within[key], dot=products.get(key), channels=channels,
                                  depth=len(widths), terms=routes.read_terms, tokens=min(call.tokens, operands[4]),
                                  write=side == "write")
        cells[key] = AttentionGradientCell(scan=scan, intra=intra, side=side, projection=projection)
    return cells, previous


def _reference(fixture):
    call, saved = fixture
    dy = call.inputs["dy"].transpose(1, 2)
    dn, dd = readout_seeds(saved.num, saved.den, dy, READOUT_EPS)
    mass = (saved.num.double().abs() * dy.double().abs()).sum(-1) / (saved.den.double() + READOUT_EPS).square()
    mass = mass.transpose(1, 2)[:, :call.tokens]
    operands = attention_inputs(replace(call, inputs={"d_num": dn, "d_den": dd}))
    cr, cw, cv, _ = carry_backward_reference(*operands)
    (ir, iw, iv), local, dots = intra_backward_reference(*operands, with_magnitudes=True, mass_magnitude=mass)
    read = tuple(a + b for a, b in zip(cr, ir, strict=True))
    write = tuple(a + b for a, b in zip(cw, iw, strict=True))
    values = cv + iv
    values[..., saved.logical_channels:] = 0
    want = destinations(call, read=read, write=write, values=values)
    cells, _ = gradient_cells(call, operands, local, dots, mass, saved.logical_channels)
    return _both(want), _both(cells)


def _both(slots):
    return {f"{direction}.{key}": value for direction in ("ascending", "descending") for key, value in slots.items()}


_base = pair("prefill_backward", _reference, ("read", "write", "values"))
composed = replace(_base, prepare=_prepare, subject=_subject, slots=dict.fromkeys(_both(_base.slots), ATTENTION_GRADIENT))
