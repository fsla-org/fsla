# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Read-factor derivatives at each window entry and the replay's updated state."""
from dataclasses import replace
from math import prod

import torch

from tests.oracle.backward_inputs import attention_inputs, destinations, pair
from tests.oracle.backward_reference import carry_backward_reference
from tests.oracle.reference import deposit_value, inter_reference, leaf_product
from tests.oracle.tolerances import CARRY_BACKWARD_READ, CARRY_REPLAY, ScanCell


def _magnitudes(operands, entry):
    """Accumulate absolute contributions before any signed cancellation."""
    read, write, value, widths, window, dn, dd = operands
    batch, tokens, heads, channels = value.shape
    terms = read[0].shape[2] // heads
    device = value.device
    state = (torch.zeros((batch, heads, prod(widths), channels + 1), dtype=torch.float64, device=device)
             if entry is None else entry.double().abs())
    result = tuple(torch.zeros_like(x) for x in read)
    seeds = torch.cat((dn.double().abs(), dd.double().abs().unsqueeze(-1)), dim=-1)
    values = deposit_value(value).abs()
    for t in range(0, tokens, window):
        rows = slice(t, min(t + window, tokens))
        joint = torch.einsum("bthc,bhnc->bthn", seeds[:, rows], state).unflatten(-1, widths)
        for g in range(terms):
            for target, dest in enumerate(result):
                subtotal = joint
                for level in reversed(range(len(widths))):
                    if level == target:
                        continue
                    weights = read[level][:, rows, g::terms].abs()
                    axis = 3 + level
                    shape = (*weights.shape[:3], *((1,) * level), widths[level],
                             *((1,) * (subtotal.ndim - axis - 1)))
                    subtotal = (subtotal * weights.reshape(shape)).sum(axis)
                dest[:, rows, g::terms] = subtotal
        writer = leaf_product(write, widths, rows).abs()
        state = state + torch.einsum("bthn,bthc->bhnc", writer, values[:, rows])
    return result, state


def reference(call) -> tuple:
    operands = attention_inputs(call)
    entry = call.inputs.get("state_in")
    read, _, _, _ = carry_backward_reference(*operands, state_in=entry)
    outputs = destinations(call, read=read)
    if entry is not None:
        _, _, outputs["state_out"] = inter_reference(*operands[:5], state_in=entry)

    routes = call.made.routes
    widths = routes.topology.padded_widths
    channels = call.made.values.shape[-1]
    share = 32 if channels < 64 else 64
    slices = -(-channels // share)
    magnitude, state = _magnitudes(operands, entry)
    cells = {}
    for key, plane in destinations(call, read=magnitude).items():
        axis = int(key.rsplit(".", 1)[1])
        pushes = slices * (prod(widths) // widths[axis])
        cells[key] = ScanCell(magnitudes=plane, depth=len(widths), tokens=routes.tokens, share=share, pushes=pushes)
    if entry is not None:
        cells["state_out"] = ScanCell(magnitudes=state, depth=len(widths), tokens=routes.tokens, share=share, pushes=0)
    return outputs, cells


def _pair(boundary):
    entry = pair("carry_backward_read", reference, ("read", "state_out") if boundary else ("read",), boundary=boundary)
    rules = {key: CARRY_REPLAY if key == "state_out" else CARRY_BACKWARD_READ for key in entry.slots}
    return replace(entry, slots=rules)


carry_backward_read = _pair(False)
carry_backward_read_boundary = _pair(True)
