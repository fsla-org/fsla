# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Compare one training entry on its own inputs. The only numerical prerequisite is the forward producer."""
from __future__ import annotations

from functools import partial

import torch
from fsla_devtools.compare.pair import Pair

from fsla.ops.window import window_of
from fsla.topology import MAX_ROUTING_DEPTH
from measure.backward import Call, prepare
from measure.cells.layer import build
from tests.oracle.producer import layer_cells
from tests.oracle.tolerances import BACKWARD_DIAGNOSTIC


def saved_fixture(cell) -> dict:
    """Let the measured entry prepare the same layer, biases and upstream draws for both callers."""
    return build(cell)


def _prepare(kernel, boundary, cell, params):
    if params:
        raise ValueError(f"{kernel} takes no extra parameters, got {sorted(params)}")
    return prepare(kernel, saved_fixture(cell), boundary=boundary)


@torch.no_grad()
def _subject(call):
    call.launch().call()
    return call.results()


def pair(kernel: str, reference, slots: tuple[str, ...], *, boundary: bool = False, rules=None) -> Pair:
    """Expand each per-level output into the slots exposed by the native binding."""
    keys = []
    for slot in slots:
        if slot in ("read", "write"):
            keys.extend(f"{slot}.{i}" for i in range(MAX_ROUTING_DEPTH))
        else:
            keys.append(slot)
    return Pair(name=kernel, cells=layer_cells, prepare=partial(_prepare, kernel, boundary), subject=_subject,
                reference=reference, slots=rules if rules is not None else dict.fromkeys(keys, BACKWARD_DIAGNOSTIC))


def high_levels(made, tokens: int) -> tuple:
    """Decode stored digits and scales directly in FP64, excluding digit and token padding."""
    routes = made.routes

    def level(block, width):
        digits = block.data[:, :, :tokens, :width].double()
        scale = block.scale[:, :, :tokens].double().unsqueeze(-1)
        return (digits / block.form.top * scale).transpose(1, 2)

    return tuple(tuple(level(block, width) for block, width in zip(side, routes.topology.widths, strict=True))
                 for side in (routes.read, routes.write))


def attention_inputs(call: Call) -> tuple:
    """Exclude tail tokens, use exactly the dequantized high planes seen by attention."""
    t = call.tokens
    levels = high_levels(call.made, t)
    dd = call.inputs["d_den"].transpose(1, 2)[:, :t]
    if "r" in call.inputs:
        r = call.inputs["r"].transpose(1, 2)[:, :t].double()
        dn = call.inputs["dy"][:, :t].double() * r.unsqueeze(-1)
    else:
        dn = call.inputs["d_num"].transpose(1, 2)[:, :t]
    return (*levels, call.made.values[:, :t], call.made.routes.topology.widths, window_of(), dn, dd)


def destinations(call: Call, *, read=None, write=None, values=None) -> dict:
    """Only active destinations contribute to the fused solve. Compare all padding against zero."""
    routes, masks = call.made.routes, call.made.masks
    g = routes.read_terms
    out = {}
    for side, grads in (("read", read), ("write", write)):
        if grads is None:
            continue
        for level, grad in enumerate(grads):
            if side == "read":
                terms = [masks.live(routes, row, level) for row in range(g)]
                mask = torch.stack(terms, dim=3).flatten(2, 3)
            else:
                mask = masks.live(routes, g, level)
            masked = torch.where(mask[:, :call.tokens], grad, 0.0)
            key = f"{side}.{level}"
            plane = out[key] = torch.zeros_like(routes.side(side)[level].data, dtype=torch.float64)
            plane[:, :, :call.tokens, :grad.shape[-1]] = masked.transpose(1, 2)
    if values is not None:
        out["values"] = torch.zeros_like(call.made.values, dtype=torch.float64)
        out["values"][:, :call.tokens] = values
    return out
