# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Compare the complete private producer schedule under a shared byte cap."""

import torch

from csrc.fsla.src.produce_prefill_backward.tests.activation_subject import bind, image_launch
from csrc.fsla.src.produce_prefill_backward.tests.hidden_subject import projection as hidden_projection
from csrc.fsla.src.produce_prefill_backward.tests.weight_subject import projection as weight_projection


def timed_budget(cell, params):
    from fsla_devtools.timing import Timed

    from measure.backward import prepare
    from measure.cells.layer import build

    with torch.no_grad():
        entry = prepare("produce_prefill_backward", build(cell))
    inputs = entry.inputs
    dv = inputs["values"]
    x = inputs["x"]
    b, tokens = dv.shape[:2]
    values = dv.flatten(2).shape[-1]
    tiles = b * tokens // 64
    weights = inputs["weights"]
    dr, dw, dx = (entry.outputs[k] for k in ("route_W", "v_W", "x"))
    routed = dr.numel() // x.shape[-1]
    z_pitch, value_pitch = ((n + 15) // 16 * 16 for n in (routed, values))
    layout = inputs["routing"].layout()
    bias_columns = weights.route_W.shape[0] * (layout.packed_router_width + layout.gain_columns)
    packed_mode = params["packed"]
    slices, route_slices = params["slices"], params["route_slices"]
    partials = (slices - 1) * dw.numel() + (route_slices - 1) * dr.numel()
    activation_tile = 128 * z_pitch + 4 * bias_columns
    value_tile = 128 * value_pitch
    budget = tiles * activation_tile + 4 * partials
    per_tile = activation_tile + (value_tile if packed_mode else 0)
    limit = (budget - 4 * partials) // per_tile
    if limit < 1:
        raise ValueError("workspace cannot hold one producer tile")
    panels = (tiles + limit - 1) // limit
    base, extra = divmod(tiles, panels)
    capacity = base + bool(extra)
    gradients = [v for pair in zip(inputs["write"], inputs["read"], strict=True) for v in pair]
    activate, scratch, _, db, dg, _ = bind(
        image_launch(), inputs["routing"], entry.made, gradients, entry.tokens, 15, capacity, verify=False,
    )
    assert scratch.numel() == capacity * activation_tile
    z = scratch[:128 * capacity * z_pitch].view(torch.bfloat16).view(capacity * 64, z_pitch)
    pv = (torch.zeros((capacity * 64, value_pitch), dtype=torch.bfloat16, device=x.device)
          if packed_mode else None)
    work = torch.empty(partials, dtype=torch.float32, device=x.device)
    allocated = scratch.numel() + work.numel() * 4 + (0 if pv is None else pv.numel() * 2)
    assert allocated <= budget
    flat = dv.flatten(0, 1).flatten(1)
    calls = []
    for index in range(panels):
        first = index * base + min(index, extra)
        count = base + (index < extra)
        panel = (first, count)
        source = flat[first * 64:(first + count) * 64]
        hidden = hidden_projection(z, dv, weights.route_W, weights.v_W, dx, capacity,
                                   packed=pv, panel=panel)
        weight = weight_projection(x, z, dv, dr, dw, 128, capacity, routed, packed=pv,
                                   slices=slices, route_slices=route_slices, allowance=partials * 4,
                                   panel=panel, workspace=work)
        calls.append((index, source, hidden, weight))

    def call():
        for index, source, hidden, weight in calls:
            activate(index)
            if pv is not None:
                pv[:source.shape[0], :values].copy_(source)
            hidden()
            weight()

    def reset():
        for output in (dx, dr, dw, db, dg):
            if output is not None:
                output.zero_()

    reset()
    return Timed(launch=call, reset=reset, built=dict(
        cell=cell.name, packed=bool(packed_mode), panels=panels, capacity=capacity,
        route_slices=route_slices, slices=slices, workspace_cap=budget, workspace_bytes=allocated,
    ))
