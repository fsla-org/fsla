# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE INTRA'S PAIR (`fsla_devtools.compare.pair`): one intra launch over a central carry cell, into zeroed planes,
against the fp64 within-window term of the same call (`tests/oracle/reference.py`'s `intra_reference`, on the bundle's
own dequantized operands), slot by slot under the intra's rules -- the numerator and the denominator in the recurrence's
units.

The intra reads no state, so a cell's entry state changes nothing it computes. The joint planes include all term weights.
The numerator's rule reads the same term on the values' magnitudes, the denominator's its own
(`tests/oracle/tolerances.py`: INTRA_NUM, INTRA_DEN). The intra's contract is depth 1 to 4, every level a power of two
from 16 to 256 digits and a value width of whole 8-channel pieces up to 128 (`fsla.ops.intra.reads`); a cell of another
form is refused by the op's entry by name.

Symbols: ``B`` batch, ``T`` tokens, ``H`` read terms, ``C`` value channels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from fsla_devtools.compare import Cell
from fsla_devtools.compare.pair import Pair

from fsla.ops import intra as intra_ops
from fsla.ops.window import window_of
from measure.cells import carry_cells, realize
from measure.subjects import bundle_of
from tests.descriptors import call_descriptor
from tests.oracle import reference as oracle
from tests.oracle.cells import sum_terms
from tests.oracle.tolerances import INTRA_DEN, INTRA_NUM

#: the text the op's entry refuses a form outside the intra's contract by
REFUSAL = "is not built|outside FSLA's prefill contract"
#: a routing tile's tokens, and the text the entry refuses a call of part of one by
ROW_TOKENS = 64
REFUSAL_ROW_TILES = "intra takes whole 64-token row tiles"


@dataclass(frozen=True)
class Call:
    """A cell's call, drawn once: its bundle and its values."""

    routes: Any
    values: torch.Tensor


def prepare(cell, params) -> Call:
    """The cell's bundle and its values. The intra's arms take no parameters."""
    if params:
        raise ValueError(f"{cell.name}: the intra's arms take no parameters, got {sorted(params)}")
    routes, values, _masks, _density = bundle_of(cell, realize(cell))
    return Call(routes=routes, values=values)


def subject(call: Call) -> dict[str, torch.Tensor]:
    """One intra launch into zeroed fp32 planes of the call's shape at the values' width: ``num`` and ``den`` in the
    recurrence's units."""
    routes, values = call.routes, call.values
    B, T, H = routes.batch, routes.tokens, routes.write_heads
    num = torch.zeros((B, H, T, values.shape[-1]), dtype=torch.float32, device=values.device)
    den = torch.zeros((B, H, T), dtype=torch.float32, device=values.device)
    intra_ops.intra(routes, values, num, den, call_descriptor(routes, values, serving="intra"))
    torch.cuda.synchronize()
    return {"num": num.transpose(1, 2).double(), "den": den.transpose(1, 2).double()}


def reference(call: Call) -> tuple[dict[str, torch.Tensor], dict[str, Cell]]:
    """The within-window term's ``num`` and ``den`` in fp64 from the bundle's own operands; the numerator's cell the same
    term on the values' magnitudes, the denominator's its own."""
    routes, values = call.routes, call.values
    read, write = routes.dequantized()
    read, write = tuple(x.double() for x in read), tuple(x.double() for x in write)
    widths = routes.topology.widths
    num, den = oracle.intra_reference(read, write, values.double(), widths, window_of())
    magnitude, _ = oracle.intra_reference(read, write, values.double().abs(), widths, window_of())
    mass = sum_terms(routes, den)
    return ({"num": sum_terms(routes, num), "den": mass},
            {"num": Cell(magnitudes=sum_terms(routes, magnitude)), "den": Cell(magnitudes=mass)})


def serves(cell) -> str | None:
    """The intra's contract: its form (`fsla.ops.intra.reads`) and a call of whole 64-token row tiles; any other is
    refused by name."""
    if not intra_ops.reads(cell.routing.topology, cell.dv):
        return REFUSAL
    return None if cell.tokens % ROW_TOKENS == 0 else REFUSAL_ROW_TILES


intra = Pair(
    name="intra",
    cells=lambda: carry_cells(tier="oracle"),
    prepare=prepare,
    subject=subject,
    reference=reference,
    slots={"num": INTRA_NUM, "den": INTRA_DEN},
    serves=serves,
)
