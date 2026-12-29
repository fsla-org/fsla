# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PREFILL OP'S PAIR (`fsla_devtools.compare.pair`): `fsla.prefill` over a central carry cell against
`fsla.oracle.naive.naive_fsla` on the bundle's own dequantized levels and values -- the op gate compares on the same
quantized inputs the kernels read (ruling 2026-09-26). The planning launch, the carry dependent on it, the intra dependent
on the carry and the readout run as one call and the whole answer is compared against the recurrence itself, so a
window-grid disagreement, a double-counted diagonal, a dropped tile pair or an intra that raced the readout has nowhere to
hide.

Fresh calls compare both stateless and retaining readouts against the same reference. The retaining call
also returns the state leaf by leaf in canonical order (`FSLAState.materialize`). The composed prefill rules
(`tests/oracle/tolerances.py`:
PREFILL_READOUT, PREFILL_STATE) give each slot a share of its operand magnitude
(`tests.oracle.cells.prefill_readout_cell`, `prefill_state_cell`). An arm with ``{"chained": true}`` also makes
the call as two calls over the cell's halves, one state between them (THE STATE IS THE WHOLE CONTRACT of a chunked
prefill): ``chained_y`` and ``chained_state`` against the one long oracle run, the second half's readout also carrying
the store's rounding of the state it enters with (`tests.oracle.cells.entry_rounding`).

The op's cells are the oracle cells that enter fresh and those that enter carried: a carried cell's call is one
stateful call from its drawn entry state (`measure.cells.decode.seed`), its ``y`` the readout of that call and its
``state`` the state handed back, against the recurrence run from the entry's own planes, each slot's cell carrying the
entry's magnitudes. Symbols: ``y`` the op's output ``[B, T, H, d_v]``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from fsla_devtools.compare import Cell
from fsla_devtools.compare.pair import Pair

import fsla
from fsla.oracle.naive import naive_fsla
from measure.cells import carry_cells, realize
from measure.cells.decode import seed
from measure.subjects import bundle_of
from tests.oracle.cells import entry_rounding, prefill_readout_cell, prefill_state_cell
from tests.oracle.tolerances import PREFILL_READOUT, PREFILL_STATE


@dataclass(frozen=True)
class Call:
    """A cell's call: the cell, and whether the call is also made chained over its halves."""

    cell: Any
    chained: bool


def operands(cell, tokens: slice = slice(None)):
    """``(routes, values, masks, density)``: the cell's draw over ``tokens`` in the format the kernels read."""
    return bundle_of(cell, realize(cell), tokens)


def state_of(routes, values):
    """A zeroed state the bundle's shape: its sequences, write heads and value width, on its device."""
    return fsla.dense_state(routes.topology, batch=routes.batch, write_heads=routes.write_heads, d_v=values.shape[-1],
                            device=routes.device)


def entry_of(cell, routes, values):
    """A carried cell's entry state, its drawn entry seeded into a dense state the bundle's shape; None for a fresh cell."""
    drawn = realize(cell)
    if cell.state != "carried" or drawn.entry is None:
        return None
    state = state_of(routes, values)
    seed(state, drawn.entry.to(values.device))
    return state


def oracle(routes, values, entry=None):
    """`fsla.oracle.naive.naive_fsla` on the bundle's own operands, chained from ``entry``: ``(y, state)``."""
    read, write = routes.dequantized()
    return naive_fsla(values.double(), tuple(x.double() for x in read), tuple(x.double() for x in write), routes.topology,
                      None, initial_state=entry, output_final_state=True)


def prepare(cell, params) -> Call:
    """The cell and the arm's one parameter, ``chained`` (default false)."""
    unknown = sorted(set(params) - {"chained"})
    if unknown:
        raise ValueError(f"{cell.name}: the prefill's arms take `chained` alone, got {unknown}")
    if params.get("chained") and cell.state == "carried":
        raise ValueError(f"{cell.name}: a chained call starts from a fresh state, and the cell enters carried")
    return Call(cell=cell, chained=bool(params.get("chained", False)))


def subject(call: Call) -> dict[str, torch.Tensor]:
    """Both fresh readouts and the stateful call's handed-back state; chained, the two calls over the halves'
    ``y`` and the state they leave."""
    cell = call.cell
    routes, values, masks, density = operands(cell)
    entry = entry_of(cell, routes, values)
    if entry is not None:
        y, _ = fsla.prefill(routes, values, masks, density, state=entry)
        return {"y": y, "state": entry.materialize()}
    y, none = fsla.prefill(routes, values, masks, density, state=None)
    if none is not None:
        raise AssertionError(f"{cell.name}: a stateless call handed back a state")
    state = state_of(routes, values)
    retained, _ = fsla.prefill(routes, values, masks, density, state=state)
    out = {"y": y, "stateful_y": retained, "state": state.materialize()}
    if call.chained:
        half = cell.tokens // 2
        chained = state_of(routes, values)
        ys = [fsla.prefill(*operands(cell, part), state=chained)[0]
              for part in (slice(0, half), slice(half, cell.tokens))]
        out["chained_y"] = torch.cat(ys, dim=1)
        out["chained_state"] = chained.materialize()
    return out


def reference(call: Call) -> tuple[dict[str, torch.Tensor], dict[str, Cell]]:
    """The recurrence's one long run's readout and final state, each slot's cell its operand magnitude; chained, the
    second half's readout cell also carrying the entry state's store rounding."""
    cell = call.cell
    routes, values, _masks, _density = operands(cell)
    entry = entry_of(cell, routes, values)
    entry = None if entry is None else entry.materialize()
    want_y, want_state = oracle(routes, values, entry)
    readout_cell = prefill_readout_cell(routes, values, want_y, entry)
    state_cell = prefill_state_cell(routes, values, want_state, entry)
    want, cells = {"y": want_y, "state": want_state}, {"y": readout_cell, "state": state_cell}
    if entry is None:
        want["stateful_y"], cells["stateful_y"] = want_y, readout_cell
    if call.chained:
        half = cell.tokens // 2
        first, first_values, _m, _d = operands(cell, slice(0, half))
        second, _v, _m, _d = operands(cell, slice(half, cell.tokens))
        _, mid = oracle(first, first_values)
        upstream = torch.cat([torch.zeros_like(want_y[:, :half], dtype=torch.float64), entry_rounding(second, mid)], dim=1)
        want["chained_y"], cells["chained_y"] = want_y, prefill_readout_cell(routes, values, want_y, upstream=upstream)
        want["chained_state"], cells["chained_state"] = want_state, state_cell
    return want, cells


#: the op's row tile: a call of another length is refused by the carry's entry by this text; the layer pads
#: (docs/specs/interface/two-contracts.md)
ROW_TOKENS = 64
REFUSAL_ROW_TILES = "whole 64-token row tiles"


def serves(cell) -> str | None:
    """The op's contract: a call of whole 64-token row tiles; any other is refused by name."""
    return None if cell.tokens % ROW_TOKENS == 0 else REFUSAL_ROW_TILES


prefill = Pair(
    name="prefill",
    cells=lambda: tuple(c for c in carry_cells(tier="oracle") if c.state in ("fresh", "carried")),
    prepare=prepare,
    subject=subject,
    reference=reference,
    slots={"y": PREFILL_READOUT, "stateful_y": PREFILL_READOUT, "state": PREFILL_STATE,
           "chained_y": PREFILL_READOUT, "chained_state": PREFILL_STATE},
    serves=serves,
)
