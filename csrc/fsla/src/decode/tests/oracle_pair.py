# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DECODE STEP'S PAIR (`fsla_devtools.compare.pair`): `fsla.decode_step` on a central decode cell -- its token, or each
token of a chain in turn -- from the cell's state, against `naive_fsla` from the same entry through the declared store,
slot by slot under decode's rules (`tests/oracle/tolerances.py`: DECODE_Y, DECODE_STATE).

A cell's call is `measure.cells.decode.steps`: each step's bundle and values over the cell's topology (its declared level
order where it states one) and the dense state it steps from, its carried entry seeded in. The reference starts from what
the state holds before the first step (`materialize()`), and each step's oracle state goes through the declared store
(`tests.oracle.cells.stored_step`), each leaf a step writes allowed the store's derived rounding and an unwritten one
the clauses alone, summed over the chain. Its slots: ``y``, every step's readout over the write heads, and ``state``, the
state after the last step, its cell's ``upstream_atol`` that derived allowance.

Symbols: ``B`` sequences, ``T`` steps, ``H_w`` write heads, ``d_v`` value channels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from fsla_devtools.compare import Cell
from fsla_devtools.compare.pair import Pair

import fsla
from fsla.oracle.naive import naive_fsla
from measure.cells.decode import steps, topology
from tests.oracle.cells import stored_step
from tests.oracle.tolerances import DECODE_STATE, DECODE_Y


@dataclass(frozen=True)
class Call:
    """A cell's call: its topology, each step's ``(routes, values)``, the state it steps, and that state's entry."""

    topology: Any
    steps: list
    state: Any
    entry: torch.Tensor


def prepare(cell, params) -> Call:
    """The cell's steps and state, and the state's entry as its planes hold it. Decode's arms take no parameters."""
    if params:
        raise ValueError(f"{cell.name}: decode's arms take no parameters, got {sorted(params)}")
    steps_, state = steps(cell)
    return Call(topology=topology(cell), steps=steps_, state=state, entry=state.materialize().double())


def subject(call: Call) -> dict[str, torch.Tensor]:
    """Each step in turn, advancing the state in place: ``y`` ``[B, T, H_w, d_v]`` (each step's), the state after the last."""
    ys = []
    for routes, values in call.steps:
        y, out = fsla.decode_step(routes, values, call.state)
        if out is not call.state:
            raise AssertionError("the decode step returned another state than the one it advances")
        ys.append(y.float())
    return {"y": torch.cat(ys, dim=1), "state": call.state.materialize()}


def reference(call: Call) -> tuple[dict[str, torch.Tensor], dict[str, Cell]]:
    """`naive_fsla` a step at a time from the entry, each step's state through the declared store, its readouts and the
    state after the last; the state's cell carries the store's derived allowance."""
    state, allowance, ys = call.entry, None, []
    for routes, values in call.steps:
        read, write = routes.dequantized()
        y, after = naive_fsla(values.double(), tuple(r.double() for r in read), tuple(w.double() for w in write),
                              call.topology, None, initial_state=state, output_final_state=True)
        state, allowance = stored_step(after, state, len(call.topology.widths), allowance)
        ys.append(y.float())
    return {"y": torch.cat(ys, dim=1), "state": state}, {"state": Cell(upstream_atol=allowance)}


def _decode_cells():
    from fsla_devtools.cells import build, central

    return tuple(c for c in map(build, central().cells.values()) if c.kind == "decode")


decode = Pair(
    name="decode",
    cells=_decode_cells,
    prepare=prepare,
    subject=subject,
    reference=reference,
    slots={"y": DECODE_Y, "state": DECODE_STATE},
)
