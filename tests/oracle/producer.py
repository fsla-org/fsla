# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Identical draws and floating reference levels for the two producer families."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from fsla_devtools.cells.layer import realize
from fsla_devtools.cells.streams import Stream

from fsla.routing.composition import compose
from measure.cells.layer import seeded_layer

#: the std the projection's biases are drawn at after construction
BIAS_STD = 0.5


@dataclass(frozen=True)
class Call:
    """A cell's call: the layer, its input, the weights the launch reads and the composition on them."""

    layer: Any
    x: torch.Tensor
    weights: Any
    ref: Any
    v_ref: torch.Tensor
    wide: Any
    levels: tuple


def build(cell, device: str = "cuda") -> Call:
    """The cell's layer on ``device``, seeded and biased, its prefill input, and the composition in fp64 on the launch's own
    bf16 inputs: the weights widened, the bundle, the values and the exact levels ``(read, write)`` with each gain
    folded into its own first level."""
    layer = seeded_layer(cell, device, bias=True)
    with torch.no_grad():
        layer.route_bias.normal_(std=BIAS_STD, generator=Stream.ROUTE_BIAS.generator(cell.seed, device))
        layer.gain_bias.normal_(std=BIAS_STD, generator=Stream.GAIN_BIAS.generator(cell.seed, device))
        x, _v = realize(cell, device=device).prefill
        weights = layer._weights(x)
        wide = type(weights)(route_W=weights.route_W.double(),
                             route_bias=None if weights.route_bias is None else weights.route_bias.double(),
                             gain_bias=weights.gain_bias.double(), v_W=weights.v_W.double())
        ref, v_ref, read, write = compose(x.double(), layer.routing, layer.routing.layout(), wide)
    return Call(layer=layer, x=x, weights=weights, ref=ref, v_ref=v_ref, wide=wide, levels=(read, write))


def prepare(cell, params) -> Call:
    """The cell's call on the card (`build`). The producer's arms take no parameters."""
    if params:
        raise ValueError(f"{cell.name}: the producer's arms take no parameters, got {sorted(params)}")
    return build(cell)


def checked_digits(routes, side, level):
    """A block's full rows include the aligned digit tail, where even one quantization step is an error."""
    digits = routes.side(side)[level].rows()
    logical = routes.topology.widths[level]
    assert not digits[..., logical:].any(), f"{side} level {level}: a padded digit is not zero"
    return digits


def want_planes(ref, v_ref, levels) -> dict:
    """The composition's planes as slots: each level-side's scale and digits, the exact levels ``(read, write)`` it
    quantizes, and the values."""
    want = {}
    for side, exacts in zip(("read", "write"), levels, strict=True):
        for level in range(ref.topology.D):
            block = ref.side(side)[level]
            want[f"{side}.{level}.scale"] = block.scale
            want[f"{side}.{level}.digits"] = block.rows()
            want[f"{side}.{level}.levels"] = exacts[level].double()
    want["values"] = v_ref
    return want


def layer_cells():
    from fsla_devtools.cells import build, central

    return tuple(c for c in map(build, central().cells.values()) if c.kind == "layer")
