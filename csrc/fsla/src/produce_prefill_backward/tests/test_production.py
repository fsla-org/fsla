# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Exercise the production workspace, requested edges, and stream-ordered replay."""
import pytest
import torch
from fsla_devtools.compare import assert_slots_close

import fsla
from csrc.fsla.src.produce_prefill_backward.tests.oracle_pair import produce_prefill_backward
from fsla.ops import backward
from fsla.ops.produce import _routing, launch_prefill
from fsla.routing.projection import ProducerWeights
from measure.backward import _projection

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("allowance", [None, 2**25])
@torch.no_grad()
def test_projection_graph(allowance):
    write = fsla.RoutingTerm((fsla.entmax(2), fsla.softmax()))
    tied = fsla.RoutingTerm((fsla.tied(), fsla.entmax(1.5)), gain=False)
    routing = fsla.Routing((17, 31), write, (tied, write), bias=True)
    layer = fsla.FSLA(routing, hidden_size=384, num_heads=2, d_v=17).cuda()
    # Preserve a real batch pitch across the input and destination slices.
    parent = torch.randn(2, 149, 384, device="cuda", dtype=torch.bfloat16)
    x = parent[:, 3:132]
    weights = layer._weights(x)
    made = launch_prefill(x, routing, weights, whole_tiles=True, lo=True)
    rng = torch.Generator(device=x.device).manual_seed(107)
    call = _projection(made, layer, x, weights, rng)
    expected, cells = produce_prefill_backward.reference(call)
    dx_parent = torch.zeros(parent.shape, device=x.device)
    call.outputs["x"] = dx_parent[:, 3:132]
    names = ("x", "route_W", "route_bias", "gain_bias", "v_W")
    gradients = tuple(call.outputs[name] for name in names)

    for edges in (31, 16, 8, 2, 1):
        dx, *parts = (t if edges & (1 << i) else None for i, t in enumerate(gradients))
        requested = ProducerWeights(*parts)
        desc = backward.projection_descriptor(x, routing, weights, edges)
        geometry = _routing(routing.layout())
        workspace = backward._workspace("produce_prefill_backward", desc, *geometry, allowance=allowance)
        if allowance is not None:
            assert workspace.reserved <= allowance
        run = backward.bind_produce_prefill_backward(
            x, routing, weights, made, call.inputs["read"], call.inputs["write"], call.inputs["values"],
            dx, requested, allocation=workspace)
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for tensor in call.outputs.values():
                tensor.zero_()
            run()
        for _ in range(2):
            graph.replay()
            for slot, actual in call.outputs.items():
                if edges & (1 << names.index(slot)):
                    assert_slots_close(actual, expected[slot], rule=produce_prefill_backward.slots[slot],
                                       cell=cells[slot], what=slot)
                else:
                    assert not actual.any()
        assert not dx_parent[:, :3].any() and not dx_parent[:, 132:].any()
