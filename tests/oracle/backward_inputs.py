# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Compare one training entry on its own inputs. The only numerical prerequisite is the forward producer."""
from __future__ import annotations

from functools import partial

import torch
from fsla_devtools.cells.streams import Stream
from fsla_devtools.compare.pair import Pair

from fsla.ops.window import window_of
from fsla.topology import MAX_ROUTING_DEPTH
from measure.backward import Call, prepare
from measure.cells.layer import build, seeded_layer
from tests.oracle.producer import BIAS_STD, layer_cells
from tests.oracle.tolerances import BACKWARD_DIAGNOSTIC


@torch.no_grad()
def saved_fixture(cell) -> dict:
    """One independently seeded layer, including biases, shared by the training comparisons."""
    fx = build(cell)
    layer = fx["layer"] = seeded_layer(cell, "cuda", bias=True)
    layer.route_bias.normal_(std=BIAS_STD, generator=Stream.ROUTE_BIAS.generator(cell.seed, "cuda"))
    layer.gain_bias.normal_(std=BIAS_STD, generator=Stream.GAIN_BIAS.generator(cell.seed, "cuda"))
    return fx


def _prepare(kernel, cell, params):
    if params:
        raise ValueError(f"{kernel} takes no extra parameters, got {sorted(params)}")
    return prepare(kernel, saved_fixture(cell))


@torch.no_grad()
def _subject(call):
    call.launch().call()
    return call.outputs


def pair(kernel: str, reference, slots: tuple[str, ...]) -> Pair:
    """Expand each per-level output into the slots exposed by the native binding."""
    keys = []
    for slot in slots:
        if slot in ("read", "write"):
            keys.extend(f"{slot}.{i}" for i in range(MAX_ROUTING_DEPTH))
        else:
            keys.append(slot)
    return Pair(name=kernel, cells=layer_cells, prepare=partial(_prepare, kernel), subject=_subject,
                reference=reference, slots=dict.fromkeys(keys, BACKWARD_DIAGNOSTIC))


def attention_inputs(call: Call) -> tuple:
    """Exclude tail tokens, use exactly the dequantized high planes seen by attention."""
    read, write = call.made.routes.dequantized()
    t = call.tokens
    levels = (tuple(x[:, :t] for x in side) for side in (read, write))
    dn, dd = (call.inputs[key].transpose(1, 2)[:, :t] for key in ("d_num", "d_den"))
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
