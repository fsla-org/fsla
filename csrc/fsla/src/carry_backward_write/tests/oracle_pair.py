# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Write and value derivatives and the signed adjoint at segment entry."""

from dataclasses import replace
from math import prod

import torch

from tests.oracle.backward_inputs import attention_inputs, destinations, pair
from tests.oracle.backward_reference import carry_backward_reference
from tests.oracle.reference import deposit_value, leaf_product
from tests.oracle.tolerances import CARRY_ADJOINT, CARRY_BACKWARD_VALUES, CARRY_BACKWARD_WRITE, ReverseCell


def _ordered(call, entry):
    topology = call.made.routes.topology
    b, h, _, cols = entry.shape
    padded = entry.new_zeros((b, h, *topology.padded_widths, cols))
    digits = tuple(slice(width) for width in topology.widths)
    padded[(slice(None), slice(None), *digits)] = entry.reshape(b, h, *topology.widths, cols)
    ordered = padded.permute(0, 1, *(2 + i for i in call.inputs["order"]), padded.ndim - 1)
    return ordered.reshape(b, h, -1, cols)


def _magnitudes(operands, terminal):
    """Accumulate positive operand magnitudes before signed cancellation."""
    read, write, value, widths, window, dn, dd = operands
    batch, tokens, heads, channels = value.shape
    terms = read[0].shape[2] // heads
    state = (value.new_zeros((batch, heads, prod(widths), channels + 1), dtype=torch.float64)
             if terminal is None else terminal.double().abs())
    dw = tuple(torch.zeros_like(x) for x in write)
    dv = torch.zeros_like(value, dtype=torch.float64)
    seeds = torch.cat((dn.double().abs(), dd.double().abs().unsqueeze(-1)), dim=-1)
    values = deposit_value(value).abs()
    for end in reversed(range(0, tokens, window)):
        rows = slice(end, min(end + window, tokens))
        joint = torch.einsum("bthc,bhnc->bthn", values[:, rows], state).unflatten(-1, widths)
        for target, dest in enumerate(dw):
            subtotal = joint
            for level in reversed(range(len(widths))):
                if level == target:
                    continue
                weights = write[level][:, rows].abs()
                axis = 3 + level
                shape = (*weights.shape[:3], *((1,) * level), widths[level],
                         *((1,) * (subtotal.ndim - axis - 1)))
                subtotal = (subtotal * weights.reshape(shape)).sum(axis)
            dest[:, rows] = subtotal
        writer = leaf_product(write, widths, rows).abs()
        dv[:, rows] = torch.einsum("bthn,bhnc->bthc", writer, state[..., :-1])
        for g in range(terms):
            term = tuple(plane[:, rows, g::terms] for plane in read)
            state = state + torch.einsum("bthn,bthc->bhnc", leaf_product(term, widths).abs(), seeds[:, rows])
    return dw, dv, state


def reference(call) -> tuple:
    terminal = call.inputs.get("d_state_out")
    operands = attention_inputs(call)
    _, write, values, entry = carry_backward_reference(*operands, d_state_out=terminal)
    outputs = destinations(call, write=write, values=values)
    dw, dv, state = _magnitudes(operands, terminal)
    magnitude = destinations(call, write=dw, values=dv)
    if terminal is not None:
        outputs["d_state_in"] = _ordered(call, entry)
        magnitude["d_state_in"] = _ordered(call, state)

    routes = call.made.routes
    widths = routes.topology.padded_widths
    channels = call.made.values.shape[-1]
    share = 32 if channels < 64 else 64
    leaves = prod(widths)
    cells = {}
    for slot, plane in magnitude.items():
        pushes = leaves // 16 if slot == "values" else 0
        if slot.startswith("write."):
            pushes = -(-channels // share) * (leaves // widths[int(slot.rsplit(".", 1)[1])])
        cells[slot] = ReverseCell(magnitudes=plane, depth=len(widths), tokens=routes.tokens, share=share,
                                  pushes=pushes, terms=routes.read_terms, leaves=leaves)
    return outputs, cells


def _pair(boundary):
    slots = ("write", "values", "d_state_in") if boundary else ("write", "values")
    entry = pair("carry_backward_write", reference, slots, boundary=boundary)
    rules = {"values": CARRY_BACKWARD_VALUES, "d_state_in": CARRY_ADJOINT}
    return replace(entry, slots={key: rules.get(key, CARRY_BACKWARD_WRITE) for key in entry.slots})


carry_backward_write = _pair(False)
carry_backward_write_boundary = _pair(True)
