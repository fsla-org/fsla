# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE FORWARD-ERROR PATHS (`fsla_devtools.compare.pair.run_paths`): one cell's input through matched computations, each run
once, whose relations the `forward` comparison (tests/oracle/BUILD.bazel) judges or measures.

    A         the fp64 producer's floating levels and values (`fsla.routing.composition.compose`, before the u8 rounding),
              then the fp64 recurrence in chunks (`tests/oracle/chunked.py`)
    Q         the same layer reference with just its factors encoded and reconstructed (fp32 scales, u8 digits and
              fp32 reconstruction), with A's fp64 values and recurrence
    B         the actual producer's bundle, dequantized and its bf16 values widened, then the same recurrence
    C         the same bundle through the op (`fsla.prefill`), one stateful call from the entry state the cell binds
    chained   the same bundle through the op as chained stateful calls of at most one window each (4,096 + 4,096 + 64
              tokens for 8,256), with a state of its own

A layer cell's input is the timing fixture's (`measure.cells.layer.build`): its hidden states and its layer, whose one
producer call makes the bundle B and C share and whose weights, widened to fp64, the reference producer reads.
A carry cell has no hidden state: A is the cell's floating levels and values (the write gain folded into level 0 as the
bundle is built), B and C the bundle `measure.subjects.bundle_of` makes of them, so A against B is the u8 rounding of the
factors alone. Every path has its own mutable state.

A path's fields: ``y`` the normalized readout ``[B, T, H_w, d_v]`` (before the output projection), ``state`` the final
state in canonical leaf order ``[B, H_w, N, d_v + 1]`` and its two parts ``state_values`` and ``state_mass``, and for A,
Q and B ``mass``, the readout's denominator before the epsilon. B's cells carry the prefill's tolerance cells
(`prefill_cells`), streamed in the same chunks.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
from fsla_devtools.compare import Cell, Layout

import fsla
from fsla.operands.masks import masks_and_density
from fsla.ops.constants import READOUT_EPS
from fsla.ops.produce import _admitted, produce_prefill
from fsla.ops.window import window_of
from fsla.routing.composition import compose
from fsla.routing.projection import ProducerWeights
from measure.cells import by_name, realize
from measure.cells.decode import seed
from measure.cells.layer import build as build_layer
from measure.subjects import bundle_of, dense_levels
from tests.oracle.cells import ReadoutCell, state_quantum, state_rounded
from tests.oracle.chunked import recurrence
from tests.oracle.tolerances import PREFILL_READOUT, PREFILL_STATE

#: the cells the comparison's arms name: the paper's centre, the small layer cell and the carry's validation cells
CELLS = (
    "layer-alt-entmax1.5-16x16x16x16-T65536-w2048-q4-h4-g4-s7401",
    "layer-alt-entmax1.5-16x16x16-T8256-w2048-q4-h4-g4-s7605",
    "carry-alt-k4-16x16x16-T8256-q4-h4-s7604",
    "carry-dense-64x64-T12288-carried-s7601",
    "carry-alt-k4-16x16x16-T12288-carried-s7602",
    "carry-alt-k2-16x16x16x16-T8256-carried-s7603",
)

#: the relation of B and C is the prefill's own check, under its rules
PREFILL_RULES = {"y": PREFILL_READOUT, "state": PREFILL_STATE}


def cells():
    """The cells of the forward comparison, by name."""
    return [by_name(name) for name in CELLS]


@dataclass
class Call:
    """A cell's call, drawn once: the actual bundle B and C share (``routes``, ``values``, ``masks``, ``density``), the state
    the cell binds as the actual state holds it (``entry``, canonical; None where it binds none), A's ``floating`` operands
    ``(v, read, write)`` and, for layers, Q's factors encoded by the same reference composition."""

    cell: Any
    routes: Any
    values: torch.Tensor
    masks: Any
    density: torch.Tensor
    entry: torch.Tensor | None
    entry_plane: torch.Tensor | None
    floating: tuple
    reference_routes: fsla.RouteFactors | None = None


def prepare(cell, params) -> Call:
    """The cell's input and the actual bundle, once. The comparison's arms take no parameters."""
    if cell.context or cell.decode_steps:
        raise ValueError("the forward comparison takes prefill cells without a prefix or decode steps")
    if params:
        raise ValueError(f"{cell.name}: the forward arms take no parameters, got {sorted(params)}")
    with torch.no_grad():
        if cell.kind == "layer":
            return _layer_call(cell)
        return _carry_call(cell)


def _bound_state(cell, routes, values, drawn_entry):
    """The state the cell binds, fresh or seeded with its drawn entry, as the actual state holds it; None where none."""
    if cell.state == "none":
        return None
    state = fsla.dense_state(routes.topology, batch=routes.batch, write_heads=routes.write_heads, d_v=values.shape[-1],
                             device=values.device)
    if drawn_entry is not None:
        seed(state, drawn_entry.to(values.device))
    return state


def _carry_call(cell) -> Call:
    drawn = realize(cell)
    routes, values, masks, density = bundle_of(cell, drawn)
    values = values.contiguous()
    write = [x.double() for x in drawn.write]
    write[0] = write[0] * drawn.gain[:, :, :, None].double()
    entry = _bound_state(cell, routes, values, drawn.entry)
    floating = (values.double(), tuple(x.double() for x in drawn.read), tuple(write))
    return Call(cell=cell, routes=routes, values=values, masks=masks, density=density,
                entry=None if entry is None else entry.materialize().double(),
                entry_plane=None if entry is None else entry._plane.clone(), floating=floating)


def _layer_call(cell) -> Call:
    fixture = build_layer(cell)
    layer, x = fixture["layer"], fixture["x"][:, :cell.tokens]
    weights = layer._weights(x)
    routes, values, masks, density = produce_prefill(x, layer.routing, weights)
    entry = _bound_state(cell, routes, values, None)
    bias = None if weights.route_bias is None else weights.route_bias.double()
    wide = ProducerWeights(route_W=weights.route_W.double(), route_bias=bias,
                           gain_bias=weights.gain_bias.double(), v_W=weights.v_W.double())
    x64 = x.double()
    reference_routes, v, read, write = compose(x64, layer.routing, _admitted(x64, layer.routing, wide), wide)
    return Call(cell=cell, routes=routes, values=values, masks=masks, density=density,
                entry=None if entry is None else entry.materialize().double(),
                entry_plane=None if entry is None else entry._plane.clone(), floating=(v, read, write),
                reference_routes=reference_routes)


def _layout(*, score: bool = False) -> Layout:
    return Layout(token_axis=1, head_axis=2, window=window_of(), score=score)


def _fields(rec, *, mass: bool) -> dict[str, torch.Tensor]:
    d_v = rec.num.shape[-1]
    out = {"y": rec.y(), "state": rec.state, "state_values": rec.state[..., :d_v], "state_mass": rec.state[..., d_v:]}
    return out | ({"mass": rec.mass} if mass else {})


def fp64_producer_fp64_recurrence(call: Call):
    """Path A: the floating operands through the fp64 recurrence, its layout cells."""
    with torch.no_grad():
        v, read, write = call.floating
        rec = recurrence(v, read, write, tuple(x.shape[-1] for x in write), entry=call.entry)
        return _fields(rec, mass=True), {"y": Cell(layout=_layout()), "mass": Cell(layout=_layout(score=True))}


def encoded_producer_fp64_recurrence(call: Call):
    """Path Q: the reference factors already include the gains. The recurrence widens each logical chunk to fp64."""
    with torch.no_grad():
        read, write = call.reference_routes.dequantized()
        rec = recurrence(call.floating[0], read, write, tuple(x.shape[-1] for x in write), entry=call.entry)
        return _fields(rec, mass=True), {}


def prefill_cells(read, write, v, y, state, entry, read_terms) -> dict[str, Cell]:
    """The prefill's rule cells (`prefill_readout_cell` and `prefill_state_cell` of tests/oracle/cells.py), their operand
    magnitudes streamed in the recurrence's chunks: the recurrence on ``|v|`` and ``|entry|`` is the readout's numerator and
    denominator and the state's magnitude, and the state's ``upstream_atol`` is the store's rounding, twice the oracle
    state's s24 quantum."""
    widths = tuple(x.shape[-1] for x in write)
    mags = recurrence(v.abs(), read, write, widths, entry=None if entry is None else entry.abs())
    over = mags.mass.unsqueeze(-1) + READOUT_EPS
    magnitudes = (mags.num + y.double().abs() * mags.mass.unsqueeze(-1)) / over
    readout = ReadoutCell(read_terms=read_terms, magnitudes=magnitudes, upstream_atol=0.0, layout=_layout())
    stored = 2.0 * state_quantum(state_rounded(state))
    return {"y": readout, "state": Cell(magnitudes=mags.state, upstream_atol=stored)}


def gpu_producer_fp64_recurrence(call: Call):
    """Path B: the actual bundle dequantized, its values widened, through the fp64 recurrence; its cells are the prefill's
    rule cells."""
    with torch.no_grad():
        read, write = call.routes.dequantized()
        read, write = tuple(x.double() for x in read), tuple(x.double() for x in write)
        v = call.values.double()
        widths = tuple(x.shape[-1] for x in write)
        rec = recurrence(v, read, write, widths, entry=call.entry)
        cells_ = prefill_cells(read, write, v, rec.y(), rec.state, call.entry, call.routes.read_terms)
        cells_["mass"] = Cell(layout=_layout(score=True))
        return _fields(rec, mass=True), cells_


def _op_state(call: Call):
    """The op's own state: the entry the cell binds, copied, or a zeroed one (a mutable state a path owns)."""
    routes = call.routes
    state = fsla.dense_state(routes.topology, batch=routes.batch, write_heads=routes.write_heads,
                             d_v=call.values.shape[-1], device=call.values.device)
    if call.entry_plane is not None:
        state._plane.copy_(call.entry_plane)
    return state


def _op_fields(y: torch.Tensor, state) -> dict[str, torch.Tensor]:
    mat = state.materialize().double()
    d_v = mat.shape[-1] - 1
    return {"y": y, "state": mat, "state_values": mat[..., :d_v], "state_mass": mat[..., d_v:]}


def gpu_op(call: Call):
    """Path C: the op on the actual bundle in one stateful call."""
    with torch.no_grad():
        state = _op_state(call)
        y, _ = fsla.prefill(call.routes, call.values, call.masks, call.density, state=state)
        return _op_fields(y, state), {"y": Cell(layout=_layout())}


def _segment(call: Call, part: slice):
    """Slice the original whole tiles. Only the per-range masks and density need rebuilding."""
    def blocks(side):
        return tuple(replace(b, data=b.data[:, :, part].contiguous(), scale=b.scale[:, :, part].contiguous())
                     for b in side)

    routes = replace(call.routes, read=blocks(call.routes.read), write=blocks(call.routes.write))
    dense = dense_levels(call.cell, routes.read_terms) if call.cell.kind == "carry" else None
    return routes, call.values[:, part].contiguous(), *masks_and_density(routes, dense=dense)


def gpu_op_chained(call: Call):
    """Path chained: the op on the actual bundle as chained stateful calls of at most a window each, one state between
    them, its y the calls' joined."""
    with torch.no_grad():
        state, window, ys = _op_state(call), window_of(), []
        for start in range(0, call.cell.tokens, window):
            routes, values, masks, density = _segment(call, slice(start, min(start + window, call.cell.tokens)))
            ys.append(fsla.prefill(routes, values, masks, density, state=state)[0])
        return _op_fields(torch.cat(ys, dim=1), state), {"y": Cell(layout=_layout())}
