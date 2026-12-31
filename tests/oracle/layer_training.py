# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""One public training call and its FP64 derivative at the selected forward's stored operands."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from fsla_devtools.compare.pair import Pair

from fsla._state import dense_state
from fsla.execution.prefill import _observe_execution, block_weights
from fsla.execution.strategies import TokenFirst
from fsla.ops.constants import READOUT_EPS
from fsla.ops.prefill import training_forward
from fsla.ops.produce import launch_prefill
from measure.training import TrainingCall, fixture
from tests.oracle.backward_inputs import high_levels, saved_fixture
from tests.oracle.backward_reference import carry_backward_reference, intra_backward_reference, readout_seeds
from tests.oracle.producer import layer_cells
from tests.oracle.stored_vjp import saved_vjp
from tests.oracle.tolerances import BACKWARD_DIAGNOSTIC


@dataclass
class Call:
    data: TrainingCall
    selection: tuple | None = None


def _prepare(cell, params):
    if params:
        raise ValueError("training takes no extra parameters")
    return Call(fixture(saved_fixture(cell)))


@torch.enable_grad()
def _subject(call):
    inputs = call.data.targets()
    call.selection = None
    with _observe_execution() as choices:
        y = call.data.forward()
    if len(choices) != 1:
        raise RuntimeError("a training call must select exactly one whole-call strategy")
    call.selection = choices[0]
    # Do not allow unused edges. A missing gradient differs from a connected zero.
    gradients = torch.autograd.grad(y, tuple(inputs.values()), call.data.dy)
    return {"output": y.detach(), **dict(zip(inputs, gradients, strict=True))}


def _attention(made, layer, num, den, dy, entry, adjoint, window):
    """Differentiate the joint normalization and both contributions to each logical level."""
    length = dy.shape[1]
    dn, dd = readout_seeds(num[:, :, :length].transpose(1, 2), den[:, :, :length].transpose(1, 2), dy, READOUT_EPS)
    operands = (*high_levels(made, length), made.values[:, :length], layer.routing.widths, window, dn, dd)
    cr, cw, cv, previous = carry_backward_reference(*operands, state_in=entry, d_state_out=adjoint)
    ir, iw, iv = intra_backward_reference(*operands)

    def factors(carry, intra):
        tail = made.routes.tokens - length
        return tuple(torch.nn.functional.pad(c + i, (0, 0, 0, 0, 0, tail)) for c, i in zip(carry, intra, strict=True))

    dz = saved_vjp(made, layer.routing, factors(cr, ir), factors(cw, iw))[:, :length]
    dv = cv + iv
    dv[..., layer.d_v:] = 0
    return dz, dv.flatten(2), previous


def _replay(layer, x, strategy, shape):
    """Produce the same block-local saves and s24 transitions, retaining each entry before mutation."""
    batch, length, _ = x.shape
    blocks = shape.blocks(batch, layer.num_heads)
    ranges = shape.bounds(length)
    vectors = x.new_empty((batch, length, layer.num_heads, layer.op_d_v))
    weights = layer._weights(x)
    order = layer.routing.layout().preferred_order
    saved = {block: [] for block in blocks}
    states = {}

    def segment(block, bounds):
        b, h, t = slice(*block.batch), slice(*block.heads), slice(*bounds)
        part = block_weights(weights, block, layer.op_d_v)
        if shape.steps > 1 and bounds[0] == 0:
            states[block] = dense_state(layer.routing.topology, batch=b.stop - b.start, write_heads=h.stop - h.start,
                                        d_v=layer.op_d_v, device=x.device, order=order)
        state = states.get(block)
        entry = state.materialize().double() if state is not None else None
        made = launch_prefill(x[b, t], layer.routing, part, whole_tiles=True, lo=True)
        num, den = training_forward(made, state, order, vectors[b, t, h])
        saved[block].append((t, made, num, den, entry))
        if bounds[1] == length:
            states.pop(block, None)

    if isinstance(strategy.forward, TokenFirst):
        for bounds in ranges:
            for block in blocks:
                segment(block, bounds)
    else:
        for block in blocks:
            for bounds in ranges:
                segment(block, bounds)
    vectors[..., layer.d_v:] = 0
    return vectors, saved


@torch.no_grad()
def _reference(call):
    """Use actual forward saves. Independent forward comparisons check how those operands were computed."""
    if call.selection is None:
        raise RuntimeError("the training reference requires an observed execution plan")
    context, strategy, shape = call.selection
    layer, x, dy = call.data.layer, call.data.x, call.data.dy.double()
    vectors, saved = _replay(layer, x, strategy, shape)
    flat = vectors.flatten(2).double()
    projection = layer.o_proj.weight.double()
    out = {name: torch.zeros_like(tensor, dtype=torch.float64) for name, tensor in call.data.targets().items()}
    out["output"] = flat @ projection.T
    if "o_proj.weight" in out:
        out["o_proj.weight"] = dy.flatten(0, 1).T @ flat.flatten(0, 1)
    dvec = (dy @ projection).view_as(vectors)
    dvec[..., layer.d_v:] = 0

    columns = layer.routing.layout().packed_router_width
    for block, ranges in saved.items():
        b, h = slice(*block.batch), slice(*block.heads)
        channels = slice(h.start * layer.op_d_v, h.stop * layer.op_d_v)
        adjoint = None
        for t, made, num, den, entry in reversed(ranges):
            dz, dv, adjoint = _attention(made, layer, num, den, dvec[b, t, h], entry, adjoint, context.window)
            local = x[b, t].double()
            dx = torch.einsum("bthc,hck->btk", dz, layer.route_W[h].double())
            out["hidden_states"][b, t] += dx + dv @ layer.v_proj.weight[channels].double()
            if "route_W" in out:
                out["route_W"][h] += torch.einsum("bthc,btk->hck", dz, local)
            if "v_proj.weight" in out:
                out["v_proj.weight"][channels] += torch.einsum("btv,btk->vk", dv, local)
            bias = dz.sum(dim=(0, 1))
            if "route_bias" in out:
                out["route_bias"][h] += bias[:, :columns]
            if "gain_bias" in out:
                out["gain_bias"][h] += bias[:, columns:]
    return out, {}


_SLOTS = ("output", "hidden_states", "route_W", "v_proj.weight", "o_proj.weight", "route_bias", "gain_bias")
training = Pair(name="training", cells=layer_cells, prepare=_prepare, subject=_subject, reference=_reference,
                slots=dict.fromkeys(_SLOTS, BACKWARD_DIAGNOSTIC))
