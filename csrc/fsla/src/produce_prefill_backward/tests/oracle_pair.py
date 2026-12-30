# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Derivatives of the packed projections at the saved solves and their pre-gain support."""

import torch

from tests.oracle.backward_inputs import pair
from tests.oracle.stored_vjp import saved_vjp


def reference(call) -> tuple:
    args = call.inputs
    x, weights, routing = args["x"].double(), args["weights"], args["routing"]
    read, write = (tuple(g.transpose(1, 2) for g in args[s]) for s in ("read", "write"))
    dz = saved_vjp(call.made, routing, read, write)[:, :call.tokens]
    dv = args["values"][:, :call.tokens].flatten(2).double()
    dx = torch.einsum("bthc,hck->btk", dz, weights.route_W.double()) + dv @ weights.v_W.double()
    bias = dz.sum(dim=(0, 1))
    columns = routing.layout().packed_router_width
    out = {
        "x": dx,
        "route_W": torch.einsum("bthc,btk->hck", dz, x),
        "v_W": torch.einsum("btv,btk->vk", dv, x),
        "gain_bias": bias[:, columns:],
    }
    if weights.route_bias is not None:
        out["route_bias"] = bias[:, :columns]
    return out, {}


produce_prefill_backward = pair("produce_prefill_backward", reference,
                                ("x", "route_W", "route_bias", "gain_bias", "v_W"))
