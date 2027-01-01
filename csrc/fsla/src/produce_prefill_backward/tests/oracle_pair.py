# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Projection gradients at the actual saved producer operands, in FP64."""
import torch
from fsla_devtools.compare import Cell, Clause, Rule

from tests.oracle.backward_inputs import pair
from tests.oracle.stored_vjp import fp32_gamma, saved_vjp
from tests.oracle.tolerances import bf16_rounding


def reference(call) -> tuple:
    args = call.inputs
    x, weights, routing = args["x"].double(), args["weights"], args["routing"]
    read, write = (tuple(g.transpose(1, 2) for g in args[s]) for s in ("read", "write"))
    dz, activation_error = (item[:, :call.tokens] for item in
                            saved_vjp(call.made, routing, read, write, with_error=True))
    dv = args["values"][:, :call.tokens].flatten(2).double()
    wr, wv = weights.route_W.double(), weights.v_W.double()
    dx = torch.einsum("bthc,hck->btk", dz, wr) + dv @ wv
    bias = dz.sum(dim=(0, 1))
    columns = routing.layout().packed_router_width

    # dZ is published once as BF16; dV is converted once from its specified
    # FP32 operand inside either projection path. Bias uses FP32 dZ.
    delta_z = activation_error + bf16_rounding(dz.abs() + activation_error)
    delta_v = bf16_rounding(dv.abs())
    route_x = torch.einsum("bthc,hck->btk", delta_z, wr.abs())
    value_x = delta_v @ wv.abs()
    route_w = torch.einsum("bthc,btk->hck", delta_z, x.abs())
    value_w = torch.einsum("btv,btk->vk", delta_v, x.abs())
    x_mag = torch.einsum("bthc,hck->btk", dz.abs() + delta_z, wr.abs()) + (dv.abs() + delta_v) @ wv.abs()
    route_mag = torch.einsum("bthc,btk->hck", dz.abs() + delta_z, x.abs())
    value_mag = torch.einsum("btv,btk->vk", dv.abs() + delta_v, x.abs())
    # Charge each product slot a full FP32 ulp for the tensor accumulation.
    # Add a destination addition and bound every possible split or panel
    # finish by one per tile. The bias has only FP32 lane and tile sums.
    tile_count = call.made.routes.batch * (call.made.routes.tokens // 64)
    tokens = tile_count * 64
    tensor_unit = 2.0 ** -23
    x_tree = fp32_gamma(dz.shape[2] * dz.shape[3] + dv.shape[-1] + 1, tensor_unit)
    w_tree = fp32_gamma(tokens + tile_count + 8, tensor_unit)
    bias_error = activation_error.sum(dim=(0, 1)) + fp32_gamma(64 + tile_count + 4) * (
        dz.abs() + activation_error).sum(dim=(0, 1))
    out = {
        "x": dx,
        "route_W": torch.einsum("bthc,btk->hck", dz, x),
        "v_W": torch.einsum("btv,btk->vk", dv, x),
        "gain_bias": bias[:, columns:],
    }
    cells = {
        "x": Cell(magnitudes=route_x + value_x + x_tree * x_mag),
        "route_W": Cell(magnitudes=route_w + w_tree * route_mag),
        "v_W": Cell(magnitudes=value_w + w_tree * value_mag),
        "gain_bias": Cell(magnitudes=bias_error[:, columns:]),
    }
    if weights.route_bias is not None:
        out["route_bias"] = bias[:, :columns]
        cells["route_bias"] = Cell(magnitudes=bias_error[:, :columns])
    return out, cells


def _allowance(reference, cell):
    assert cell.magnitudes is not None and cell.magnitudes.shape == reference.shape
    return (Clause(atol=cell.magnitudes),)


_ROUNDING = Rule("stored producer backward rounding", clauses=(), derive=_allowance)
_RULES = dict.fromkeys(("x", "route_W", "route_bias", "gain_bias", "v_W"), _ROUNDING)
produce_prefill_backward = pair("produce_prefill_backward", reference, tuple(_RULES), rules=_RULES)
