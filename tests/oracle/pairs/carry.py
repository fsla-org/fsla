# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S PAIR (`fsla_devtools.compare.pair`): one carry launch over a central carry cell against the fp64 inter term
of the same call, slot by slot under the carry's rules -- the numerator and the denominator in the recurrence's units,
and the state at exit where the cell binds one.

A cell's call is its bundle (`measure.subjects.bundle_of`), and its state the bench's: a cell that binds a state
(``fresh``: a zeroed plane; ``carried``: its drawn entry, `measure.cells.decode.seed`) runs the stateful call, read at
entry and stored at exit, and a cell that binds none (``none``) the stateless call, which has no state slot. The kernel's
``num`` and ``den`` leave each token's reader factor ``r`` out (`fsla.ops.prefill`), so each is multiplied by it
(:func:`in_truth`) before it is compared. The reference starts from what the entry's planes hold (their
`materialize()`), and each slot's rule reads the cell `tests.oracle.fixtures.carry_rule_cells` derives: a share of the
slot's operand magnitude (docs/specs/kernels/carry.md#oracle-rule). A call that is not whole 64-token row tiles is
outside the kernel's contract, refused at its entry by name; the layer pads (docs/specs/interface/two-contracts.md).

Symbols: ``B`` batch, ``T`` tokens, ``H`` read heads, ``H_w`` write heads, ``C`` value channels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from fsla_devtools.compare import Cell
from fsla_devtools.compare.pair import Pair

import fsla
from fsla.ops import carry as carry_ops
from fsla.ops.prefill import reader_factor
from fsla.ops.window import window_of
from measure.cells import carry_cells, realize
from measure.cells.decode import seed
from measure.subjects import bundle_of
from tests.descriptors import call_descriptor
from tests.oracle import reference as oracle
from tests.oracle.fixtures import carry_rule_cells
from tests.oracle.tolerances import CARRY_DEN, CARRY_NUM, CARRY_STATE

#: the carry's row tile: a call of another length is refused at the kernel's entry by this text
ROW_TOKENS = 64
REFUSAL_ROW_TILES = "carry takes whole 64-token row tiles"


@dataclass(frozen=True)
class Call:
    """A cell's call, drawn once: the bundle, the masks and the density the library makes from its rows, and the state
    it enters with (``None`` where the cell binds none)."""

    routes: Any
    values: torch.Tensor
    masks: Any
    density: torch.Tensor
    entry: Any


def prepare(cell, params) -> Call:
    """The cell's bundle and its entry state: a zeroed dense state for a ``fresh`` cell, its drawn entry seeded into one
    for a ``carried`` cell, none for a cell whose state is ``none``. The carry's arms take no parameters."""
    if params:
        raise ValueError(f"{cell.name}: the carry's arms take no parameters, got {sorted(params)}")
    drawn = realize(cell)
    routes, values, masks, density = bundle_of(cell, drawn)
    values = values.contiguous()
    entry = None
    if cell.state != "none":
        entry = fsla.dense_state(routes.topology, batch=routes.batch, write_heads=routes.write_heads,
                                 d_v=values.shape[-1], device=values.device)
        if drawn.entry is not None:
            seed(entry, drawn.entry.to(values.device))
    return Call(routes=routes, values=values, masks=masks, density=density, entry=entry)


def in_truth(x: torch.Tensor, routes) -> torch.Tensor:
    """The carry's ``num`` ``[B, T, H, C]`` or ``den`` ``[B, T, H]`` in the recurrence's units, fp64: times each token's
    reader factor, which the kernels leave out of both sums."""
    B, T, H = routes.batch, routes.tokens, routes.heads
    r = reader_factor(routes).double().reshape(B, H, T).transpose(1, 2)
    return x.double() * (r if x.dim() == 3 else r.unsqueeze(-1))


def subject(call: Call) -> dict[str, torch.Tensor]:
    """One carry launch: ``num`` and ``den`` in the recurrence's units and, where the call enters with a state, the state
    the kernel stores at exit (into a copy of the entry's planes), as its planes hold it."""
    routes, values, entry = call.routes, call.values, call.entry
    exit_ = None if entry is None else entry.clone()
    num, den = carry_ops.carry(routes, values, call.masks, call.density,
                               call_descriptor(routes, values, entry, serving="carry"),
                               state_in=None if entry is None else entry._plane,
                               state_out=None if exit_ is None else exit_._plane)
    torch.cuda.synchronize()
    out = {"num": in_truth(num, routes), "den": in_truth(den, routes)}
    if exit_ is not None:
        out["state"] = exit_.materialize().double()
    return out


def reference(call: Call) -> tuple[dict[str, torch.Tensor], dict[str, Cell]]:
    """The inter term's ``num``, ``den`` and state at exit in fp64, from the bundle's own dequantized operands and the
    state the call enters with, and each slot's cell under the carry's rule."""
    routes, values, entry = call.routes, call.values, call.entry
    read, write = routes.dequantized()
    state = None if entry is None else entry.materialize().double()
    num, den, exit_ = oracle.inter_reference(tuple(x.double() for x in read), tuple(x.double() for x in write),
                                             values.double(), routes.topology.widths, window_of(), state_in=state)
    num_cell, den_cell, state_cell = carry_rule_cells(routes, values, exit_, state)
    want, cells = {"num": num, "den": den}, {"num": num_cell, "den": den_cell}
    if entry is not None:
        want["state"], cells["state"] = exit_, state_cell
    return want, cells


def serves(cell) -> str | None:
    """The carry's contract: a call of whole 64-token row tiles; any other is refused by name."""
    return None if cell.tokens % ROW_TOKENS == 0 else REFUSAL_ROW_TILES


carry = Pair(
    name="carry",
    cells=lambda: carry_cells(tier="oracle"),
    prepare=prepare,
    subject=subject,
    reference=reference,
    slots={"num": CARRY_NUM, "den": CARRY_DEN, "state": CARRY_STATE},
    serves=serves,
)
