# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S PAIR (`fsla_devtools.compare.pair`): one carry launch over a central carry cell against the fp64 inter term
of the same call, slot by slot under the carry's rules -- the numerator and the denominator in the recurrence's units,
and the state at exit where the cell binds one.

Fresh cells store state without loading it. Carried cells load and store the page format. Stateless
cells touch neither. View the head-major joint planes in the fp64 recurrence's token order.
The reference starts from what the entry's planes hold (their
`materialize()`), and each slot's rule reads the cell `tests.oracle.cells.carry_rule_cells` derives: a share of the
slot's operand magnitude (docs/specs/kernels/carry.md#oracle-rule). A call that is not whole 64-token row tiles is
outside the kernel's contract, refused at its entry by name; the layer pads (docs/specs/interface/two-contracts.md).

Symbols: ``B`` batch, ``T`` tokens, ``H`` read terms, ``H_w`` write heads, ``C`` value channels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from fsla_devtools.compare import Cell
from fsla_devtools.compare.pair import Pair

import fsla
from fsla.ops import carry as carry_ops
from fsla.ops.window import window_of
from measure.cells import carry_cells, realize
from measure.cells.decode import seed
from measure.subjects import bundle_of
from tests.descriptors import call_descriptor
from tests.oracle import reference as oracle
from tests.oracle.cells import carry_rule_cells, sum_terms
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
    carried: bool


def prepare(cell, params) -> Call:
    """The cell's bundle and its entry state: a zeroed dense state for a ``fresh`` cell, its drawn entry seeded into one
    for a ``carried`` cell, none for a cell whose state is ``none``. The carry's arms take no parameters."""
    return _call(cell, params, stateful=cell.state != "none")


def prepare_fold(cell, params) -> Call:
    """The cell's call as :func:`prepare` makes it, a zeroed dense state bound where the cell binds none: the fold's one
    output is the state it leaves, so every cell holds it to the oracle's."""
    return _call(cell, params, stateful=True)


def _call(cell, params, *, stateful: bool) -> Call:
    if params:
        raise ValueError(f"{cell.name}: the carry's arms take no parameters, got {sorted(params)}")
    drawn = realize(cell)
    routes, values, masks, density = bundle_of(cell, drawn)
    values = values.contiguous()
    entry = None
    if stateful:
        entry = fsla.dense_state(routes.topology, batch=routes.batch, write_heads=routes.write_heads,
                                 d_v=values.shape[-1], device=values.device)
        if drawn.entry is not None:
            seed(entry, drawn.entry.to(values.device))
    return Call(routes=routes, values=values, masks=masks, density=density, entry=entry,
                carried=drawn.entry is not None)


def subject(call: Call) -> dict[str, torch.Tensor]:
    """One carry launch: ``num`` and ``den`` in the recurrence's units and, where the call enters with a state, the state
    the kernel stores at exit (into a copy of the entry's planes), as its planes hold it."""
    routes, values, entry = call.routes, call.values, call.entry
    exit_ = None if entry is None else entry.clone()
    num, den = carry_ops.carry(routes, values, call.masks, call.density,
                               call_descriptor(routes, values, entry, serving="carry"),
                               state_in=entry._plane if call.carried else None,
                               state_out=None if exit_ is None else exit_._plane)
    torch.cuda.synchronize()
    out = {"num": num.transpose(1, 2).double(), "den": den.transpose(1, 2).double()}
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
    want, cells = {"num": sum_terms(routes, num), "den": sum_terms(routes, den)}, {"num": num_cell, "den": den_cell}
    if entry is not None:
        want["state"], cells["state"] = exit_, state_cell
    return want, cells


def subject_fold(call: Call) -> dict[str, torch.Tensor]:
    """The fold's launch from the call's entry: the state it stores at exit, as its planes hold it."""
    routes, values, entry = call.routes, call.values, call.entry
    exit_ = entry.clone()
    carry_ops.fold(routes, values, call.masks, call.density, call_descriptor(routes, values, entry, serving="carry"),
                   state_in=entry._plane if call.carried else None, state_out=exit_._plane)
    torch.cuda.synchronize()
    return {"state": exit_.materialize().double()}


def reference_fold(call: Call) -> tuple[dict[str, torch.Tensor], dict[str, Cell]]:
    """:func:`reference`'s state at exit and its cell."""
    want, cells = reference(call)
    return {"state": want["state"]}, {"state": cells["state"]}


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

#: the carry's fold against the same reference, on the state alone
fold = Pair(
    name="carry fold",
    cells=lambda: carry_cells(tier="oracle"),
    prepare=prepare_fold,
    subject=subject_fold,
    reference=reference_fold,
    slots={"state": CARRY_STATE},
    serves=serves,
)
