# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""One prepared backward entry on a layer cell. Forward production, synthetic cotangent
draws, descriptor resolution, output allocation and resets are outside the timed call.
No backward entry is used to prepare another. A missing arm fails at its own binder.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
from fsla_devtools.cells.streams import Stream

from fsla.ops import backward
from fsla.ops.constants import READOUT_EPS
from fsla.ops.produce import Produced, launch_prefill
from fsla.routing.projection import ProducerWeights
from fsla.state_format import MMA_K_QUANTUM, encode_pages
from measure.cells.layer import seeded_layer
from measure.subjects import Launch


@dataclass(frozen=True)
class Call:
    """The comparison and timing paths bind exactly the same numerical entry."""

    made: Produced
    tokens: int
    bind: Callable[[], Callable]
    inputs: dict
    outputs: dict[str, torch.Tensor]

    def results(self) -> dict[str, torch.Tensor]:
        """Inspect updated boundaries only after the launch, outside measurement."""
        if "replay" in self.inputs:
            return {**self.outputs, "state_out": self.inputs["replay"].materialize()}
        if "adjoint" in self.inputs:
            return {**self.outputs, "d_state_in": self.inputs["adjoint"]}
        return self.outputs

    def launch(self) -> Launch:
        run = self.bind()
        outputs = tuple(self.outputs.values())
        replay = self.inputs.get("replay")
        plane = replay._plane if replay is not None else self.inputs.get("adjoint")
        snapshot = None if plane is None else plane.clone()

        def reset():
            for tensor in outputs:
                tensor.zero_()
            if snapshot is not None:
                plane.copy_(snapshot)

        return Launch(call=run, reset=reset, inputs=(self.made, self.inputs), outputs=outputs,
                      plane=plane, snapshot=snapshot, state_bytes=None if plane is None else plane.nbytes,
                      density=self.made.density)


def _zeros(tensor):
    return torch.zeros_like(tensor, dtype=torch.float32, memory_format=torch.contiguous_format)


def _factor_planes(made, side, tokens, generator=None):
    """Additive destinations start at zero. Synthetic upstream gradients respect activation support."""
    routes = made.routes
    planes = tuple(_zeros(block.data) for block in routes.side(side))
    if generator is not None:
        terms = routes.read_terms
        for level, plane in enumerate(planes):
            width = routes.topology.widths[level]
            live = plane[:, :, :tokens, :width]
            live.normal_(generator=generator)
            for row in range(terms) if side == "read" else [terms]:
                part = live[:, row::terms] if side == "read" else live
                mask = made.masks.live(routes, row, level)[:, :tokens].transpose(1, 2)
                part.masked_fill_(~mask, 0.0)
    return planes


def _projection(made, layer, x, weights, generator):
    tokens = x.shape[1]
    read, write = (_factor_planes(made, side, tokens, generator) for side in ("read", "write"))
    values = _zeros(made.values)
    values[:, :tokens, :, :layer.d_v].normal_(generator=generator)
    dx = _zeros(x)
    dw = ProducerWeights(_zeros(weights.route_W), None if weights.route_bias is None else _zeros(weights.route_bias),
                         _zeros(weights.gain_bias), _zeros(weights.v_W))
    outputs = {"x": dx, "route_W": dw.route_W, "v_W": dw.v_W, "gain_bias": dw.gain_bias}
    if dw.route_bias is not None:
        outputs["route_bias"] = dw.route_bias
    inputs = dict(x=x, routing=layer.routing, weights=weights, read=read, write=write, values=values)
    bind = partial(backward.bind_produce_prefill_backward, x, layer.routing, weights, made,
                   read, write, values, dx, dw)
    return Call(made, tokens, bind, inputs, outputs)


def _boundary(layer, made, order, generator, *, replay):
    """Seed reachable leaves in storage order. Keep an independent canonical input for the oracle."""
    routes = made.routes
    b, h, c = routes.batch, routes.write_heads, made.values.shape[-1]
    widths = routes.topology.widths
    stored = tuple(routes.topology.padded_widths[level] for level in order)
    state = layer.new_state(b, made.values.device) if replay else None
    cols = state.format.cols if replay else c + 1
    data = torch.zeros((b, h, *stored, cols), device=made.values.device, dtype=torch.float32)
    live = data.permute(0, 1, *(2 + order.index(i) for i in range(len(order))), data.ndim - 1)
    for i, width in enumerate(widths):
        live = live.narrow(2 + i, 0, width)
    live[..., :layer.d_v].normal_(generator=generator)
    mass = live[..., -1]
    if replay:
        mass.uniform_(1, 8, generator=generator)
        pages = encode_pages(data.reshape(b * h, -1, MMA_K_QUANTUM, cols))
        state._plane.copy_(pages.view_as(state._plane))
        return dict(replay=state, state_in=state.materialize())
    mass.normal_(generator=generator)
    return dict(adjoint=data.view(b, h, -1, cols), d_state_out=live.reshape(b, h, -1, cols).clone(), order=order)


@torch.no_grad()
def prepare(kernel: str, fx: dict, *, boundary: bool = False) -> Call:  #: reserved: carry boundary oracle pairs
    """Only the target binder performs backward selection. A scan can start inside a sequence."""
    if boundary and kernel not in ("carry_backward_read", "carry_backward_write"):
        raise ValueError(f"{kernel} has no scan boundary")
    cell = fx["cell"]
    tokens = cell.tokens
    x = fx["x"][:, :tokens].contiguous()
    if "layer" not in fx:
        fx["layer"] = seeded_layer(cell, x.device, bias=True)
    layer = fx["layer"]
    weights = layer._weights(x)
    made = launch_prefill(x, layer.routing, weights, whole_tiles=True, save_for_backward=True)
    # Independent of the cell's hidden, projection, bias and synthetic value streams.
    generator = Stream.QUERY.generator(cell.seed, x.device)
    if kernel == "produce_prefill_backward":
        return _projection(made, layer, x, weights, generator)

    geometry = dict(order=layer.routing.layout().preferred_order, logical_tokens=tokens)
    if kernel in ("carry_backward_plan", "carry_backward_plan_write"):
        consumer = "write" if kernel.endswith("_write") else "read"
        workspace = backward.plan_workspace(made, consumer=consumer, **geometry)
        bind = partial(backward.bind_carry_backward_plan, made, workspace, consumer=consumer, **geometry)
        return Call(made, tokens, bind, dict(consumer=consumer), dict(workspace=workspace))
    dd = _zeros(made.values[..., 0].transpose(1, 2))
    if kernel == "intra_backward":
        dy = torch.zeros_like(made.values)
        dy[:, :tokens, :, :layer.d_v].normal_(generator=generator)
        r = _zeros(dd)
        r[:, :, :tokens].uniform_(1, 8, generator=generator).add_(READOUT_EPS).reciprocal_()
        inputs = dict(dy=dy, r=r, d_den=dd)
    else:
        dn = _zeros(made.values.transpose(1, 2))
        if kernel == "readout_backward":
            num, den, r = _zeros(dn), _zeros(dd), _zeros(dd)
            # A cold first token and strictly positive mass on the other logical rows.
            den[:, :, 1:tokens].uniform_(1, 8, generator=generator)
            num[:, :, 1:tokens, :layer.d_v].normal_(generator=generator)
            dy = torch.zeros_like(made.values)
            dy[:, :tokens, :, :layer.d_v].normal_(generator=generator)
            bind = partial(backward.bind_readout_backward, num, den, dy, dn, dd, r, made=made, **geometry)
            return Call(made, tokens, bind, dict(num=num, den=den, dy=dy), dict(d_num=dn, d_den=dd, r=r))
        dn[:, :, :tokens, :layer.d_v].normal_(generator=generator)
        inputs = dict(d_num=dn, d_den=dd)
    dd[:, :, :tokens].normal_(generator=generator)
    if boundary:
        inputs.update(_boundary(layer, made, geometry["order"], generator, replay=kernel == "carry_backward_read"))
    outputs = {}

    def destination(side):
        planes = _factor_planes(made, side, tokens)
        outputs.update({f"{side}.{level}": plane for level, plane in enumerate(planes)})
        return planes

    if kernel == "carry_backward_read":
        bind = partial(backward.bind_carry_backward_read, made, dn, dd, destination("read"),
                       inputs.get("replay"), **geometry)
    elif kernel in ("carry_backward_write", "intra_backward"):
        values = outputs["values"] = _zeros(made.values)
        write = destination("write")
        if kernel == "carry_backward_write":
            bind = partial(backward.bind_carry_backward_write, made, dn, dd, write, values,
                           inputs.get("adjoint"), **geometry)
        else:
            bind = partial(backward.bind_intra_backward, made, dy, r, dd, destination("read"), write, values,
                           **geometry)
    else:
        raise ValueError(f"unknown backward kernel {kernel!r}")
    return Call(made, tokens, bind, inputs, outputs)
