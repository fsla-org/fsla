# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE READOUT'S PAIR (`fsla_devtools.compare.pair`): the kernel (`fsla.ops.readout.readout`) on a central carry cell's
bundle, over planes of the call's shape, against `fsla.ops.readout.model` -- the kernel's arithmetic operation for
operation, each fp32 operation rounded once, ``y`` rounded once to bf16 -- so every slot is EQUAL (`READOUT_MODEL`, an
allowance of zero). The planes hold cold reads (a zero ``den``) and the call's last token reads nothing (one level's read
scale zero, a zero term factor): its ``y`` is the slot ``unread``, held to zero. The host model against the readout's
definition is `csrc/fsla/src/readout/tests/test_readout.py`; the composed prefill against the fp64 recurrence is the prefill's
pair.

Symbols: ``B`` batch, ``T`` tokens, ``H`` term planes, ``DV`` the stored value width.
"""
from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Any

import torch
from fsla_devtools.compare import Cell
from fsla_devtools.compare.pair import Pair

from fsla._state import stored_width
from fsla.ops import readout as readout_ops
from measure.cells import carry_cells, realize
from measure.subjects import bundle_of
from tests.descriptors import call_descriptor
from tests.oracle.tolerances import READOUT_MODEL


@dataclass(frozen=True)
class Call:
    """A cell's call, drawn once: its bundle (its last token's read scale zeroed), its values and the planes read."""

    routes: Any
    values: torch.Tensor
    num: torch.Tensor
    den: torch.Tensor


def planes(routes, DV: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """``(num, den)``: fp32 planes of the call's shape on its device, the den nonnegative, its first tokens cold (zero)."""
    generator = torch.Generator(device=routes.device).manual_seed(seed)
    B, T, H = routes.batch, routes.tokens, routes.term_planes
    num = torch.randn(B, T, H, DV, generator=generator, device=routes.device)
    den = torch.rand(B, T, H, generator=generator, device=routes.device) * 8.0
    den[:, : min(T, 3)] = 0.0
    return num, den


def prepare(cell, params) -> Call:
    """The cell's bundle, the planes at its stored width, and its last token made to read nothing (one level's read
    scale zero). The readout's arms take no parameters."""
    if params:
        raise ValueError(f"{cell.name}: the readout's arms take no parameters, got {sorted(params)}")
    routes, values, _masks, _density = bundle_of(cell, realize(cell))
    num, den = planes(routes, stored_width(int(values.shape[-1])))
    #: a token that reads nothing: one level's read scale zero
    routes.scales("read")[-1][:, :, -1] = 0.0
    return Call(routes=routes, values=values, num=num, den=den)


def subject(call: Call) -> dict[str, torch.Tensor]:
    """One readout launch into a ``y`` of NaNs: ``y`` and the last token's ``y`` (``unread``), on the host."""
    routes = call.routes
    y = torch.full((routes.batch, routes.tokens, routes.write_heads, call.num.shape[-1]), float("nan"), dtype=torch.bfloat16,
                   device=routes.device)
    readout_ops.readout(call.num, call.den, routes, y, call_descriptor(routes, call.values, serving="readout"))
    torch.cuda.synchronize()
    y = y.cpu()
    return {"y": y, "unread": y[:, -1]}


def _on_cpu(routes):
    """What the model reads of the bundle, on the host: its extents and its read scales."""
    scales = tuple(scale.cpu() for scale in routes.scales("read"))
    return types.SimpleNamespace(batch=routes.batch, term_planes=routes.term_planes, tokens=routes.tokens,
                                 write_heads=routes.write_heads, read_terms=routes.read_terms,
                                 scales=lambda side: scales)


def reference(call: Call) -> tuple[dict[str, torch.Tensor], dict[str, Cell]]:
    """The host model's ``y`` on the same planes and read scales, and the unread token's zero."""
    want = readout_ops.model(call.num.cpu(), call.den.cpu(), _on_cpu(call.routes))
    return {"y": want, "unread": torch.zeros_like(want[:, -1])}, {}


readout = Pair(
    name="readout",
    cells=lambda: carry_cells(tier="oracle"),
    prepare=prepare,
    subject=subject,
    reference=reference,
    slots={"y": READOUT_MODEL, "unread": READOUT_MODEL},
)
