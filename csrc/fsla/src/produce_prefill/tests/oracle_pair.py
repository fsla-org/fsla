# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Compare the produce_prefill outputs with the FP64 layer composition."""
from __future__ import annotations

import torch
from fsla_devtools.compare import Cell
from fsla_devtools.compare.pair import Pair

from fsla.operands.masks import WORD_BITS, density_of_masks, mask_digits
from fsla.ops.produce import launch_prefill
from fsla.routing.side_gain import softplus_side_gain
from tests.oracle.producer import Call, checked_digits, layer_cells, prepare, want_planes
from tests.oracle.tolerances import (
    PRODUCE_DIGIT,
    PRODUCE_GAIN,
    PRODUCE_LEVELS,
    PRODUCE_SCALE,
    PRODUCE_VALUES,
)


def _planes(made):
    return [*(b.data for b in made.routes.read + made.routes.write), *(b.scale for b in made.routes.read + made.routes.write),
            *made.masks.tensors(), made.values, made.density]


def _check_token_tail(data, tokens, name):
    """Only prefill defines the last tile's unused token lines."""
    if tokens < data.shape[2]:
        assert not data[:, :, tokens:].any(), f"{name}: a padded token is not zero"


def planes(made, again) -> dict:
    """``made``'s planes as slots -- each level-side's scale, digits and levels as the rows dequantize them, the values --
    and its identities asserted (each fails the arm): zero padding, structural support covering every nonzero
    digit, density computed from the masks, and the same bytes across launches."""
    routes, out = made.routes, {}
    dequantized = dict(zip(("read", "write"), routes.dequantized(), strict=True))
    for side in ("read", "write"):
        for level in range(routes.topology.D):
            got = routes.side(side)[level]
            out[f"{side}.{level}.scale"] = got.scale
            out[f"{side}.{level}.digits"] = checked_digits(routes, side, level)
            out[f"{side}.{level}.levels"] = dequantized[side][level]
            _check_token_tail(got.data, routes.tokens, f"{side} level {level}")
    for row in range(made.masks.read_terms + 1):
        for level, logical in enumerate(routes.topology.widths):
            words = made.masks.entry(row, level)
            if words is None:
                continue
            assert not words[..., logical:].any(), f"padded mask column at row {row}, level {level}"
            used = routes.tokens % WORD_BITS
            if used:
                assert not (words[..., -1, :] >> used).any(), f"padded token bit at row {row}, level {level}"
            live = made.masks.live(routes, row, level)
            assert not ((mask_digits(routes, row, level) != 0) & ~live).any(), f"mask omitted digit at {row}, {level}"
    assert torch.equal(made.density, density_of_masks(routes, made.masks))
    out["values"] = made.values
    for first, second in zip(_planes(made), _planes(again), strict=True):
        assert torch.equal(first, second), "a second launch writes the same"
    return out


def subject(call: Call) -> dict[str, torch.Tensor]:
    """Check repeated prefill and training auxiliary saves on the same input."""
    x, declared, weights = call.x, call.layer.routing, call.weights
    with torch.no_grad():
        made = launch_prefill(x, declared, weights)
        again = launch_prefill(x, declared, weights)
        training = launch_prefill(x, declared, weights, save_for_backward=True)
    out = planes(made, again)
    for plain, saved in zip(_planes(made), _planes(training), strict=True):
        assert torch.equal(plain, saved), "saving solves changed a forward operand"
    layout = declared.layout()
    for slot, side in enumerate(layout.maximum_sides):
        scale = made.routes.write[0].scale if side == 0 else made.routes.read[0].scale[:, side - 1::layout.read_terms]
        gain = training.gain[:, :, layout.gain_offsets[side]]
        assert torch.equal(training.maxima[:, :, slot] * gain, scale), "saved maximum and gain disagree with scale"
    if declared.gain_columns:
        out["gain"] = training.gain
    return out


def reference(call: Call) -> tuple[dict[str, torch.Tensor], dict[str, Cell]]:
    """The composition's planes (`want_planes`), the exact levels and the exact gain."""
    want = want_planes(call.ref, call.v_ref, call.levels)
    columns = call.layer.routing.gain_columns
    if columns:
        logits = torch.einsum("bth,wch->bwct", call.x.double(), call.wide.route_W[:, -columns:])
        want["gain"] = softplus_side_gain(logits, call.wide.gain_bias[..., None])
    return want, {}


#: the most levels a routing declares: each level-side's slots are named whatever the cell's depth
MAX_LEVELS = 4
#: EACH SLOT'S RULE: a level-side's scale, digits, dequantized level, the values and the gain
SLOTS = {
    **{f"{side}.{level}.{kind}": rule for side in ("read", "write") for level in range(MAX_LEVELS)
       for kind, rule in (("scale", PRODUCE_SCALE), ("digits", PRODUCE_DIGIT), ("levels", PRODUCE_LEVELS))},
    "values": PRODUCE_VALUES,
    "gain": PRODUCE_GAIN,
}


produce_prefill = Pair(
    name="produce_prefill",
    cells=layer_cells,
    prepare=prepare,
    subject=subject,
    reference=reference,
    slots=SLOTS,
)
