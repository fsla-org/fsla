# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Layer gradients at the producer's actual saved solves and the forward's segment snapshots."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from fsla_devtools.cells.streams import Stream
from fsla_devtools.compare.pair import Pair

import fsla
from fsla.ops.constants import READOUT_EPS
from fsla.ops.prefill import training_forward
from fsla.ops.produce import launch_prefill
from fsla.ops.window import window_of
from tests.oracle.backward_inputs import saved_fixture
from tests.oracle.backward_reference import carry_backward_reference, intra_backward_reference, readout_seeds
from tests.oracle.producer import layer_cells
from tests.oracle.stored_vjp import saved_vjp
from tests.oracle.tolerances import BACKWARD_DIAGNOSTIC


@dataclass(frozen=True)
class Call:
    layer: fsla.FSLA
    x: torch.Tensor
    dy: torch.Tensor
    window: int


def _prepare(cell, params):
    if params:
        raise ValueError("training takes no extra parameters")
    fx = saved_fixture(cell)
    x = fx["x"][:, :cell.tokens].contiguous()
    window = window_of()
    dy = torch.zeros_like(x)
    # A loss on the last range exercises the reverse state across every segment boundary.
    start = ((cell.tokens - 1) // window) * window
    dy[:, start:].normal_(generator=Stream.QUERY.generator(cell.seed, x.device))
    return Call(fx["layer"].train(), x, dy, window)


def _inputs(layer, x):
    inputs = {"x": x, "route_W": layer.route_W, "v_W": layer.v_proj.weight, "o_W": layer.o_proj.weight}
    if layer.route_bias is not None:
        inputs["route_bias"] = layer.route_bias
    if layer.gain_bias.numel():
        inputs["gain_bias"] = layer.gain_bias
    return inputs


_ORDERS = {
    "heads.read": (fsla.HeadFirst, fsla.ReadFirst),
    "heads.write": (fsla.HeadFirst, fsla.WriteFirst),
    "tokens.read": (fsla.TokenFirst, fsla.ReadFirst),
    "tokens.write": (fsla.TokenFirst, fsla.WriteFirst),
}


@torch.enable_grad()
def _subject(call):
    x = call.x.detach().requires_grad_()
    layer = call.layer
    inputs = _inputs(layer, x)
    result = {}
    for order, (forward, backward) in _ORDERS.items():
        strategy = fsla.TrainingStrategy(forward(max_tokens=call.window), backward())
        layer.execution = lambda _, choice=strategy: choice
        y, continuation = layer(x)
        assert continuation.state is None
        # An unconnected edge must fail even if the reference derivative happens to be zero.
        gradients = torch.autograd.grad(y, tuple(inputs.values()), call.dy)
        result[f"{order}.output"] = y.detach()
        for name, gradient in zip(inputs, gradients, strict=True):
            result[f"{order}.{name}"] = gradient
    return result


def _attention(made, layer, num, den, dy, entry, adjoint, window):
    """One range. Differentiate the normalized recurrence on the high planes, without support skips."""
    length = dy.shape[1]
    read, write = made.routes.dequantized()
    dn, dd = readout_seeds(num[:, :, :length].transpose(1, 2), den[:, :, :length].transpose(1, 2), dy, READOUT_EPS)
    operands = (tuple(r[:, :length] for r in read), tuple(w[:, :length] for w in write),
                made.values[:, :length], layer.routing.widths, window, dn, dd)
    cr, cw, cv, previous = carry_backward_reference(*operands, state_in=entry, d_state_out=adjoint)
    ir, iw, iv = intra_backward_reference(*operands)

    def factors(carry, intra):
        tail = made.routes.tokens - length
        return tuple(torch.nn.functional.pad(c + i, (0, 0, 0, 0, 0, tail)) for c, i in zip(carry, intra, strict=True))

    dz = saved_vjp(made, layer.routing, factors(cr, ir), factors(cw, iw))[:, :length]
    dv = cv + iv
    dv[..., layer.d_v:] = 0
    return dz, dv.flatten(2), previous


@torch.no_grad()
def _reference(call):
    """Replay the actual forward, then chain the signed FP64 adjoint through the stored state boundaries."""
    layer, x, window = call.layer, call.x, call.window
    b, t, _ = x.shape
    weights = layer._weights(x)
    state = layer.new_state(b, x.device) if t > window else None
    vectors = x.new_empty((b, t, layer.num_heads, layer.op_d_v))
    saved = []
    for start in range(0, t, window):
        sl = slice(start, min(start + window, t))
        entry = state.materialize().double() if state is not None else None
        made = launch_prefill(x[:, sl], layer.routing, weights, whole_tiles=True, lo=True)
        num, den = training_forward(made, state, layer.routing.layout().preferred_order, vectors[:, sl])
        saved.append((sl, made, num, den, entry))

    vectors[..., layer.d_v:] = 0
    flat = vectors.flatten(2)
    out = {name: torch.zeros_like(tensor, dtype=torch.float64) for name, tensor in _inputs(layer, x).items()}
    out["output"] = flat @ layer.o_proj.weight.T
    out["o_W"] = call.dy.double().flatten(0, 1).T @ flat.double().flatten(0, 1)
    # The external linear sends a BF16 vector cotangent into the attention node.
    dvec = (call.dy @ layer.o_proj.weight).view_as(vectors)
    dvec[..., layer.d_v:] = 0
    adjoint = None
    for sl, made, num, den, entry in reversed(saved):
        dz, dv, adjoint = _attention(made, layer, num, den, dvec[:, sl], entry, adjoint, window)
        local = x[:, sl].double()
        out["x"][:, sl] = torch.einsum("bthc,hck->btk", dz, weights.route_W.double()) + dv @ weights.v_W.double()
        out["route_W"] += torch.einsum("bthc,btk->hck", dz, local)
        out["v_W"] += torch.einsum("btv,btk->vk", dv, local)
        bias = dz.sum(dim=(0, 1))
        columns = layer.routing.layout().packed_router_width
        if "route_bias" in out:
            out["route_bias"] += bias[:, :columns]
        if "gain_bias" in out:
            out["gain_bias"] += bias[:, columns:]
    return {f"{order}.{slot}": value for order in _ORDERS for slot, value in out.items()}, {}


_SLOTS = ("output", "x", "route_W", "v_W", "o_W", "route_bias", "gain_bias")
training = Pair(name="training", cells=layer_cells, prepare=_prepare, subject=_subject, reference=_reference,
                slots={f"{order}.{slot}": BACKWARD_DIAGNOSTIC for order in _ORDERS for slot in _SLOTS})
