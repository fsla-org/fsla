# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""One public training call and its FP64 derivative at the selected forward's stored operands."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from fsla_devtools.compare.pair import Pair

from fsla._state import dense_state
from fsla.execution.prefill import _observe_execution, block_weights
from fsla.execution.strategies import TokenFirst
from fsla.ops.constants import READOUT_EPS
from fsla.ops.prefill import training_forward
from fsla.ops.produce import launch_prefill
from hardware.kernels.prefill_backward.tests.oracle_pair import gradient_cells
from measure.training import TrainingCall, fixture
from tests.oracle.backward_inputs import high_levels, saved_fixture
from tests.oracle.backward_reference import carry_backward_reference, intra_backward_reference, readout_seeds
from tests.oracle.producer import layer_cells
from tests.oracle.stored_vjp import fp32_gamma, saved_vjp
from tests.oracle.tolerances import TRAINING_GRADIENT, U_BF16, TrainingCell, attention_error, bf16_rounding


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


def _attention(made, layer, num, den, dy, entry, adjoint, window, absolute, terminal, total):
    """Differentiate the joint normalization and propagate projection error before cancellation."""
    length = dy.shape[1]
    num = num[:, :, :length].transpose(1, 2)
    den = den[:, :, :length].transpose(1, 2)
    dn, dd = readout_seeds(num, den, dy, READOUT_EPS)
    operands = (*high_levels(made, length), made.values[:, :length], layer.routing.widths, window, dn, dd)
    cr, cw, cv, previous = carry_backward_reference(*operands, state_in=entry, d_state_out=adjoint)
    denominator = den.double() + READOUT_EPS
    numerator = absolute / denominator.unsqueeze(-1)
    mass = (num.double().abs() * absolute).sum(-1) / denominator.square()
    (ir, iw, iv), local, dots = intra_backward_reference(
        *operands, with_magnitudes=True, mass_magnitude=mass, numerator_magnitude=numerator)
    call = SimpleNamespace(made=made, tokens=length)
    cells, previous_size = gradient_cells(call, (*operands[:-2], numerator, dd), local, dots, mass, layer.d_v,
                                          entry=entry, terminal=terminal, total=total, projection=layer.o_proj.weight.size(0))

    def factors(carry, intra):
        tail = made.routes.tokens - length
        return tuple(torch.nn.functional.pad(c + i, (0, 0, 0, 0, 0, tail)) for c, i in zip(carry, intra, strict=True))

    read, write = factors(cr, ir), factors(cw, iw)

    def errors(side, planes):
        result = []
        for i, plane in enumerate(planes):
            cell = cells[f"{side}.{i}"]
            pad = cell.scan.magnitudes.size(-1) - plane.size(-1)
            padded = torch.nn.functional.pad(plane.transpose(1, 2), (0, pad))
            result.append(attention_error(padded, cell).transpose(1, 2)[..., :plane.size(-1)])
        return tuple(result)

    dz, ez = saved_vjp(made, layer.routing, read, write, with_error=True,
                       input_error=(errors("read", read), errors("write", write)))
    dv = cv + iv
    dv[..., layer.d_v:] = 0
    padded = torch.nn.functional.pad(dv, (0, 0, 0, 0, 0, made.routes.tokens - length))
    ev = attention_error(padded, cells["values"])[:, :length]
    return dz[:, :length], dv.flatten(2), previous, ez[:, :length], ev.flatten(2), previous_size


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
        made = launch_prefill(x[b, t], layer.routing, part, whole_tiles=True, save_for_backward=True)
        num, den = training_forward(made, state, order, vectors[b, t, h])
        saved[block].append((t, made, num, den, entry))
        if bounds[1] == length:
            states.pop(block, None)

    if strategy.forward is TokenFirst:
        for bounds in ranges:
            for block in blocks:
                segment(block, bounds)
    else:
        for block in blocks:
            for bounds in ranges:
                segment(block, bounds)
    vectors[..., layer.d_v:] = 0
    return vectors, saved


def _projection_error(errors, columns, slices, operands, gradients, error, additions):
    """Propagate attention and solve errors through each FP32 projection accumulator."""
    b, t, h, channels = slices
    x, wr, wv = (v.abs() for v in operands)
    dz, dv = (v.abs() for v in gradients)
    ez, ev = error
    rows = x.size(0) * x.size(1)
    tiles = x.size(0) * ((x.size(1) + 63) // 64)
    # Include the tree of tiles and the additions across segments and head blocks.
    bias = (ez + fp32_gamma(64 + tiles + 4 + additions) * (dz + ez)).sum(dim=(0, 1))
    if "route_bias" in errors:
        errors["route_bias"][h] += bias[:, :columns]
    if "gain_bias" in errors:
        errors["gain_bias"][h] += bias[:, columns:]
    ez = ez + bf16_rounding(dz + ez)
    ev = ev + bf16_rounding(dv + ev)
    gx = fp32_gamma(dz.size(2) * dz.size(3) + dv.size(-1) + 1 + additions, 2**-23)
    gw = fp32_gamma(rows + tiles + 8 + additions, 2**-23)
    errors["hidden_states"][b, t] += (torch.einsum("bthc,hck->btk", ez + gx * (dz + ez), wr)
                                       + (ev + gx * (dv + ev)) @ wv)
    if "route_W" in errors:
        errors["route_W"][h] += torch.einsum("bthc,btk->hck", ez + gw * (dz + ez), x)
    if "v_proj.weight" in errors:
        errors["v_proj.weight"][channels] += torch.einsum("btv,btk->vk", ev + gw * (dv + ev), x)


@torch.no_grad()
def _reference(call, *, forward_only=False):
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

    # The independent replay and the original readout each round their
    # attention vectors to BF16 before the projection. Bound both conversions
    # on absolute products, before cancellation in either projection direction.
    def projection_error(terms, magnitude):
        gamma = fp32_gamma(terms, 2**-23)
        return ((1 + U_BF16) * (1 + gamma) / (1 - U_BF16) - 1) * magnitude

    output_error = projection_error(flat.size(-1), flat.abs() @ projection.abs().T)
    if forward_only:
        return {"output": out["output"]}, {"output": TrainingCell(magnitudes=output_error, narrow=True)}
    if "o_proj.weight" in out:
        out["o_proj.weight"] = dy.flatten(0, 1).T @ flat.flatten(0, 1)
    dvec = (dy @ projection).view_as(vectors)
    dvec[..., layer.d_v:] = 0

    # Sum absolute products before the output projection can cancel.
    sizes = (dy.abs() @ projection.abs()).view_as(vectors)
    sizes[..., layer.d_v:] = 0
    errors = {name: torch.zeros_like(value) for name, value in out.items()}
    errors["output"] = output_error
    if "o_proj.weight" in out:
        terms = dy.flatten(0, 1).abs().T @ flat.flatten(0, 1).abs()
        errors["o_proj.weight"] = projection_error(flat.size(0) * flat.size(1), terms)

    columns = layer.routing.layout().packed_router_width
    for block, ranges in saved.items():
        b, h = slice(*block.batch), slice(*block.heads)
        channels = slice(h.start * layer.op_d_v, h.stop * layer.op_d_v)
        adjoint = terminal = None
        total = sum(made.routes.tokens for _, made, *_ in ranges)
        for t, made, num, den, entry in reversed(ranges):
            dz, dv, adjoint, ez, ev, terminal = _attention(
                made, layer, num, den, dvec[b, t, h], entry, adjoint, context.window, sizes[b, t, h], terminal, total)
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
            operands = local, layer.route_W[h].double(), layer.v_proj.weight[channels].double()
            _projection_error(errors, columns, (b, t, h, channels), operands, (dz, dv), (ez, ev),
                              max(len(saved), len(ranges)))
    targets = {"output": x, **call.data.targets()}
    return out, {name: TrainingCell(magnitudes=value, narrow=targets[name].dtype == torch.bfloat16)
                 for name, value in errors.items()}


_SLOTS = ("output", "hidden_states", "route_W", "v_proj.weight", "o_proj.weight", "route_bias", "gain_bias")
training = Pair(name="training", cells=layer_cells, prepare=_prepare, subject=_subject, reference=_reference,
                slots=dict.fromkeys(_SLOTS, TRAINING_GRADIENT))
