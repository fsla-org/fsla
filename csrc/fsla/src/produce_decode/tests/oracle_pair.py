# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Compare the produce_decode outputs with the FP64 layer composition."""
from __future__ import annotations

import torch
from fsla_devtools.compare import Cell
from fsla_devtools.compare.pair import Pair

from fsla.ops.produce import launch_decode
from tests.oracle.producer import Call, checked_digits, layer_cells, prepare, want_planes
from tests.oracle.tolerances import (
    PRODUCE_DIGIT,
    PRODUCE_LEVELS,
    PRODUCE_SCALE,
    PRODUCE_VALUES,
)


def as_tokens(plane: torch.Tensor, batch: int, *, plane_major: bool = False) -> torch.Tensor:
    """A decode call's plane of ``batch x T`` sequences of one token as the prefill call's of ``batch`` sequences: a
    token-major ``[B T, 1, ...]`` as ``[B, T, ...]``, a plane-major ``[B T, P, 1]`` as ``[B, P, T]``."""
    if plane_major:
        return plane.reshape(batch, -1, plane.shape[1]).transpose(1, 2).contiguous()
    return plane.reshape(batch, -1, *plane.shape[2:])


def decode_planes(made, again, batch: int) -> dict:
    """Visit the compact rows in the same sequence and head order as the reference."""
    routes, out = made.routes, {}
    dequantized = dict(zip(("read", "write"), routes.dequantized(), strict=True))
    for side in ("read", "write"):
        for level in range(routes.topology.D):
            got, twin = routes.side(side)[level], again.routes.side(side)[level]
            out[f"{side}.{level}.scale"] = as_tokens(got.scale, batch, plane_major=True)
            out[f"{side}.{level}.digits"] = as_tokens(checked_digits(routes, side, level), batch)
            out[f"{side}.{level}.levels"] = as_tokens(dequantized[side][level], batch)
            assert got.data.shape == (got.batch, got.planes, 1, got.width), "decode stores one row per plane"
            assert torch.equal(got.data, twin.data) and torch.equal(got.scale, twin.scale), \
                "a second decode launch writes the same"
    out["values"] = as_tokens(made.values, batch)
    assert torch.equal(made.values, again.values), "a second decode launch writes the same"
    return out


def subject(call: Call) -> dict[str, torch.Tensor]:
    """Each token becomes a separate sequence, with a second call checking every stored byte."""
    tokens = call.x.reshape(-1, 1, call.x.shape[-1]).contiguous()
    with torch.no_grad():
        first = launch_decode(tokens, call.layer.routing, call.weights)
        again = launch_decode(tokens, call.layer.routing, call.weights)
    return decode_planes(first, again, call.x.shape[0])


def reference(call: Call) -> tuple[dict[str, torch.Tensor], dict[str, Cell]]:
    return want_planes(call.ref, call.v_ref, call.levels), {}


#: the most levels a routing declares: each level-side's slots are named whatever the cell's depth
MAX_LEVELS = 4
#: EACH SLOT'S RULE: a level-side's scale, digits and dequantized level, and the values
SLOTS = {
    **{f"{side}.{level}.{kind}": rule for side in ("read", "write") for level in range(MAX_LEVELS)
       for kind, rule in (("scale", PRODUCE_SCALE), ("digits", PRODUCE_DIGIT), ("levels", PRODUCE_LEVELS))},
    "values": PRODUCE_VALUES,
}

produce_decode = Pair(
    name="produce_decode",
    cells=layer_cells,
    prepare=prepare,
    subject=subject,
    reference=reference,
    slots=SLOTS,
)
