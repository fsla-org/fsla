# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Exercise the reference independently while the public training descriptors refuse incomplete calls."""
from __future__ import annotations

import torch

import fsla
from fsla.ops.constants import READOUT_EPS
from fsla.ops.window import window_of
from tests.oracle.layer_training import Call, training


def test_one_token_reference_projects_only_logical_channels():
    """Two uniform digits give mass 1/2. Both padded projections are the logical identity."""
    term = fsla.RoutingTerm((fsla.softmax(),), gain=False)
    routing = fsla.Routing((2,), term, (term,))
    layer = fsla.FSLA(routing, hidden_size=16, num_heads=1, d_v=5).cuda()
    with torch.no_grad():
        layer.route_W.zero_()
        layer.v_proj.weight.zero_()
        layer.o_proj.weight.zero_()
        for weight in (layer.v_proj.weight, layer.o_proj.weight):
            weight[:5, :5].copy_(torch.eye(5, device="cuda"))
    x = torch.ones(1, 1, 16, device="cuda", dtype=torch.bfloat16)
    result, _ = training.reference(Call(layer, x, x, window_of()))
    ratio = 0.5 / (0.5 + READOUT_EPS)
    output = torch.zeros_like(x)
    output[..., :5] = ratio
    value = torch.zeros_like(layer.v_proj.weight, dtype=torch.float64)
    value[:5] = ratio
    projection = torch.zeros_like(layer.o_proj.weight, dtype=torch.float64)
    projection[:, :5] = 1.
    expected = {"output": output, "x": output.double() * ratio, "v_W": value, "o_W": projection,
                "route_W": torch.zeros_like(layer.route_W, dtype=torch.float64)}
    assert len(result) == 4 * len(expected)
    for name, actual in result.items():
        torch.testing.assert_close(actual, expected[name.rsplit(".", 1)[1]], rtol=1e-12, atol=1e-14)


def test_grouped_reference_covers_every_edge_and_preserves_padding():
    write = fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax()))
    read = fsla.RoutingTerm((fsla.tied(), fsla.entmax(2)))
    routing = fsla.Routing((5, 7), write, (read, read), bias=True)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(277)
        layer = fsla.FSLA(routing, hidden_size=32, num_heads=2, d_v=5).cuda()
    generator = torch.Generator(device="cuda").manual_seed(311)
    x = torch.randn(2, 65, 32, device="cuda", dtype=torch.bfloat16, generator=generator)
    dy = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    result, _ = training.reference(Call(layer, x, dy, window_of()))
    assert result.keys() == training.slots.keys()
    for name, tensor in result.items():
        assert torch.isfinite(tensor).all() and tensor.any(), name
    assert not result["heads.read.v_W"].unflatten(0, (2, 8))[:, 5:].any()
    assert not result["heads.read.o_W"].unflatten(1, (2, 8))[:, :, 5:].any()
    assert result["heads.read.route_W"][:, -routing.gain_columns:].any()
