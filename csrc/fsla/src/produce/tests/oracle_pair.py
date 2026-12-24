# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE FUSED PRODUCER'S PAIR (`fsla_devtools.compare.pair`; csrc/fsla/src/produce/produce.cu,
docs/specs/kernels/producer.md): the one launch's every plane against the composition in fp64 on the same bf16 inputs,
each slot under its rule (`tests/oracle/tolerances.py`) -- each scale within 1e-3 of the exact solve's row max (including
that term's gain on level zero, PRODUCE_SCALE), each digit within one of
``rint(255 level / max)`` (PRODUCE_DIGIT), each level as the rows dequantize it within its derived share of its row's max
of the exact level, an exact zero read as exactly zero (PRODUCE_LEVELS: the quantization itself), the values within a bf16
step (PRODUCE_VALUES), and with the lo plane each
rebuilt level within 1e-3 of the row's max (PRODUCE_LO_LEVELS), an exact zero rebuilt to exactly zero, the gain within
1e-3 (PRODUCE_GAIN). The launch's own identities hold its subject, which fails the arm where one does not (they compare
the launch with itself, so no reference slot holds them): a padded token or digit holds no nonzero byte, a mask bit is
set exactly where its stored digit is nonzero, the density is the masks' own, the lo plane's aligned pad rebuilds to
exactly zero, and a second launch writes the same bytes. THE DECODE CALL
(docs/specs/kernels/producer.md#decode-mode) is held on the same cell: its tokens as so many sequences of one token, each
plane a ``decode.`` slot under the same rules against the same composition, a token's planes being its own whatever call
makes them.

A cell is a central LAYER cell: the layer is built as its construction is seeded -- ``torch.manual_seed(seed)``
immediately before `fsla.FSLA` over the cell's routing with a projection bias, the biases then drawn ``N(0, 0.5)`` --
and its input ``x`` is the cell's draw (`fsla_devtools.cells.layer.realize`, the prefill tokens).

Symbols: ``B`` sequences, ``T`` tokens, ``H_w`` write heads, ``G`` read terms per write head, ``d_v`` value channels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from fsla_devtools.cells.layer import realize
from fsla_devtools.compare import Cell
from fsla_devtools.compare.pair import Pair

import fsla
from fsla.ops.produce import launch
from fsla.routing.composition import compose
from fsla.routing.masks import WORD_BITS, density_of_masks, mask_digits
from fsla.routing.side_gain import softplus_side_gain
from measure.cells.layer import routing
from tests.oracle.tolerances import (
    PRODUCE_DIGIT,
    PRODUCE_GAIN,
    PRODUCE_LEVELS,
    PRODUCE_LO_LEVELS,
    PRODUCE_SCALE,
    PRODUCE_VALUES,
)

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
    torch.manual_seed(cell.seed)
    layer = fsla.FSLA(routing(cell, bias=True), hidden_size=cell.hidden_size, num_heads=cell.H,
                      d_v=cell.dv).to(device).eval()
    with torch.no_grad():
        layer.route_bias.normal_(std=BIAS_STD)
        layer.gain_bias.normal_(std=BIAS_STD)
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


def _planes(made):
    return [*(b.data for b in made.routes.read + made.routes.write), *(b.scale for b in made.routes.read + made.routes.write),
            *made.masks.tensors(), made.values, made.density]


def _check_token_tail(data, tokens, name):
    """Only prefill defines the last tile's unused token lines."""
    used = tokens % data.shape[-2]
    if used:
        assert not data[:, :, -1, :, used:, :].any(), f"{name}: a padded token is not zero"


def _digits(routes, side, level):
    """A block's full rows include the aligned digit tail, where even one quantization step is an error."""
    digits = routes.side(side)[level].rows()
    logical = routes.topology.widths[level]
    assert not digits[..., logical:].any(), f"{side} level {level}: a padded digit is not zero"
    return digits


def _rebuilt(block, lo, logical):
    """``(hi + lo / 254) max / 255``: a level rebuilt from its stored digits and its lo plane."""
    hi = block.rows().double()
    bytes_ = type(block)(data=lo, scale=block.scale, form=block.form, width=block.width).rows().contiguous()
    assert not hi[..., logical:].any() and not bytes_[..., logical:].any(), "nonzero digit or residue in the aligned pad"
    _check_token_tail(block.data, block.tokens, "training digits")
    _check_token_tail(lo, block.tokens, "residues")
    residual = bytes_.view(torch.int8).double()
    return (hi + residual / 254) / 255 * block.scale.double().transpose(1, 2).unsqueeze(-1)


def planes(made, again) -> dict:
    """``made``'s planes as slots -- each level-side's scale, digits and levels as the rows dequantize them, the values --
    and its identities asserted (each fails the arm): no nonzero byte in a padded token or digit, a mask bit set exactly
    where its digit is nonzero, the density the masks' own, and ``again`` (a second launch) the same bytes."""
    routes, out = made.routes, {}
    dequantized = dict(zip(("read", "write"), routes.dequantized(), strict=True))
    for side in ("read", "write"):
        for level in range(routes.topology.D):
            got = routes.side(side)[level]
            out[f"{side}.{level}.scale"] = got.scale
            out[f"{side}.{level}.digits"] = _digits(routes, side, level)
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
            assert torch.equal(live, mask_digits(routes, row, level) != 0), f"mask mismatch at row {row}, level {level}"
    assert torch.equal(made.density, density_of_masks(routes, made.masks))
    out["values"] = made.values
    for first, second in zip(_planes(made), _planes(again), strict=True):
        assert torch.equal(first, second), "a second launch writes the same"
    return out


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


def as_tokens(plane: torch.Tensor, batch: int, *, plane_major: bool = False) -> torch.Tensor:
    """A decode call's plane of ``batch x T`` sequences of one token as the prefill call's of ``batch`` sequences: a
    token-major ``[B T, 1, ...]`` as ``[B, T, ...]``, a plane-major ``[B T, P, 1]`` as ``[B, P, T]``."""
    if plane_major:
        return plane.reshape(batch, -1, plane.shape[1]).transpose(1, 2).contiguous()
    return plane.reshape(batch, -1, *plane.shape[2:])


def decode_planes(made, again, batch: int) -> dict:
    """A decode call's planes as ``decode.`` slots in the prefill call's shapes, its identities asserted: it makes no
    mask and no density, a level's digits past its width are zero in its token's line (the tile's other lines are not
    written, docs/specs/interface/bundle.md#decode-tile), and a second launch writes the same bytes there."""
    assert made.masks is None and made.density is None, "a decode call makes no mask and no density"
    routes, out = made.routes, {}
    dequantized = dict(zip(("read", "write"), routes.dequantized(), strict=True))
    for side in ("read", "write"):
        for level in range(routes.topology.D):
            got, twin = routes.side(side)[level], again.routes.side(side)[level]
            out[f"decode.{side}.{level}.scale"] = as_tokens(got.scale, batch, plane_major=True)
            out[f"decode.{side}.{level}.digits"] = as_tokens(_digits(routes, side, level), batch)
            out[f"decode.{side}.{level}.levels"] = as_tokens(dequantized[side][level], batch)
            token = got.data[..., 0, :]
            assert torch.equal(token, twin.data[..., 0, :]) and torch.equal(got.scale, twin.scale), \
                "a second decode launch writes the same"
    out["decode.values"] = as_tokens(made.values, batch)
    assert torch.equal(made.values, again.values), "a second decode launch writes the same"
    return out


def subject(call: Call) -> dict[str, torch.Tensor]:
    """Five launches -- the forward, the forward again, the forward with the lo plane, and the decode call of the cell's
    tokens twice -- every plane a slot, and the launches' identities asserted (`planes`, `decode_planes`; each fails the
    arm)."""
    x, declared, weights = call.x, call.layer.routing, call.weights
    with torch.no_grad():
        made = launch(x, declared, weights)
        again = launch(x, declared, weights)
        lo_made = launch(x, declared, weights, lo=True)
        tokens = x.reshape(-1, 1, x.shape[-1]).contiguous()
        decoded = launch(tokens, declared, weights, decode=True)
        decoded_again = launch(tokens, declared, weights, decode=True)
    out = planes(made, again)
    out.update(decode_planes(decoded, decoded_again, x.shape[0]))
    for side, lo_planes in zip(("read", "write"), lo_made.lo, strict=True):
        for level, lo in enumerate(lo_planes):
            logical = call.levels[0 if side == "read" else 1][level].shape[-1]
            rebuilt = _rebuilt(lo_made.routes.side(side)[level], lo, logical)
            out[f"lo.{side}.{level}"] = rebuilt[..., :logical].contiguous()
    if declared.gain_columns:
        out["gain"] = lo_made.gain
    return out


def reference(call: Call) -> tuple[dict[str, torch.Tensor], dict[str, Cell]]:
    """The composition's planes (`want_planes`), the exact levels and the exact gain."""
    want = want_planes(call.ref, call.v_ref, call.levels)
    want.update({f"decode.{name}": plane for name, plane in want.items()})
    for side, exacts in zip(("read", "write"), call.levels, strict=True):
        for level, exact in enumerate(exacts):
            want[f"lo.{side}.{level}"] = exact.double()
    columns = call.layer.routing.gain_columns
    if columns:
        logits = torch.einsum("bth,wch->bwct", call.x.double(), call.wide.route_W[:, -columns:])
        want["gain"] = softplus_side_gain(logits, call.wide.gain_bias[..., None])
    return want, {}


#: the most levels a routing declares: each level-side's slots are named whatever the cell's depth
MAX_LEVELS = 4
#: EACH SLOT'S RULE: a level-side's scale, digits, dequantized level and rebuilt level, the values and the gain
SLOTS = {
    **{f"{side}.{level}.{kind}": rule for side in ("read", "write") for level in range(MAX_LEVELS)
       for kind, rule in (("scale", PRODUCE_SCALE), ("digits", PRODUCE_DIGIT), ("levels", PRODUCE_LEVELS))},
    "values": PRODUCE_VALUES,
    **{f"decode.{side}.{level}.{kind}": rule for side in ("read", "write") for level in range(MAX_LEVELS)
       for kind, rule in (("scale", PRODUCE_SCALE), ("digits", PRODUCE_DIGIT), ("levels", PRODUCE_LEVELS))},
    "decode.values": PRODUCE_VALUES,
    **{f"lo.{side}.{level}": PRODUCE_LO_LEVELS for side in ("read", "write") for level in range(MAX_LEVELS)},
    "gain": PRODUCE_GAIN,
}


def _layer_cells():
    from fsla_devtools.cells import build, central

    return tuple(c for c in map(build, central().cells.values()) if c.kind == "layer")


produce = Pair(
    name="produce",
    cells=_layer_cells,
    prepare=prepare,
    subject=subject,
    reference=reference,
    slots=SLOTS,
)
