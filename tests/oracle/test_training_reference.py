# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Exercise the reference independently while the public training descriptors refuse incomplete calls."""
from __future__ import annotations

import pytest
import torch
from fsla_devtools.cells.streams import Stream

import fsla
from fsla.execution.context import context_of
from fsla.execution.geometry import _shape
from fsla.ops._ext import KernelNotBuilt
from fsla.ops.constants import READOUT_EPS
from fsla.ops.window import window_of
from measure.cells import by_name
from measure.training import TrainingCall
from tests.oracle.layer_training import Call, training
from tests.oracle.producer import BIAS_STD


def _fixed_reference(call, strategy=None):
    """Exercise reference arithmetic independently of the native selector's scratch requirements."""
    context = context_of(call.data.layer, call.data.x, stateful=False, output="full")
    if strategy is None:
        strategy = fsla.TrainingStrategy(fsla.HeadFirst(), fsla.ReadFirst())
    call.selection = (context, strategy, _shape(context, strategy.forward))
    result, _ = training.reference(call)
    return result


def test_owed_workspace_prevents_default_selection():
    cell = by_name("layer-dense-softmax-4-T40-w96-b3-dv32-h2-s7")
    call = training.prepare(cell, {})
    with pytest.raises(KernelNotBuilt, match="produce_prefill_backward"):
        training.subject(call)
    assert call.selection is None
    with pytest.raises(RuntimeError, match="observed execution plan"):
        training.reference(call)


def test_registered_fixture_reference_covers_all_targets():
    cell = by_name("layer-dense-softmax-4-T40-w96-b3-dv32-h2-s7")
    call = training.prepare(cell, {})
    result = _fixed_reference(call)
    assert result.keys() == training.slots.keys()
    for name, target in call.data.targets().items():
        assert result[name].shape == target.shape
        assert result[name].dtype == torch.float64
        assert torch.isfinite(result[name]).all()
    assert result["output"].shape == call.data.x.shape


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
    result = _fixed_reference(Call(TrainingCall(layer, x.requires_grad_(), x.detach())))
    ratio = 0.5 / (0.5 + READOUT_EPS)
    output = torch.zeros_like(x)
    output[..., :5] = ratio
    value = torch.zeros_like(layer.v_proj.weight, dtype=torch.float64)
    value[:5] = ratio
    projection = torch.zeros_like(layer.o_proj.weight, dtype=torch.float64)
    projection[:, :5] = 1.
    expected = {"output": output.double(), "hidden_states": output.double() * ratio,
                "v_proj.weight": value, "o_proj.weight": projection,
                "route_W": torch.zeros_like(layer.route_W, dtype=torch.float64)}
    assert result.keys() == expected.keys()
    for name, actual in result.items():
        torch.testing.assert_close(actual, expected[name], rtol=1e-12, atol=1e-14)


def test_tail_only_reference_accumulates_every_writer_across_the_selected_cut():
    """Each writer contributes one identical term to the first hidden channel."""
    window = window_of()
    strategy = fsla.TrainingStrategy(fsla.TokenFirst(max_tokens=window, max_heads=1), fsla.WriteFirst())
    term = fsla.RoutingTerm((fsla.softmax(),), gain=False)
    layer = fsla.FSLA(fsla.Routing((2,), term, (term,)), hidden_size=16, num_heads=2, d_v=5).cuda()
    with torch.no_grad():
        layer.route_W.zero_()
        layer.v_proj.weight.zero_()
        layer.o_proj.weight.zero_()
        layer.v_proj.weight[::layer.op_d_v, 0] = 1
        layer.o_proj.weight[0, ::layer.op_d_v] = 1
    x = torch.ones(1, window + 1, 16, device="cuda", dtype=torch.bfloat16)
    dy = torch.zeros_like(x)
    dy[:, -1, 0] = 1
    call = Call(TrainingCall(layer, x.requires_grad_(), dy))
    result = _fixed_reference(call, strategy)
    _, choice, shape = call.selection
    assert choice == strategy and shape.steps == 2 and shape.block_heads == 1
    dx = result["hidden_states"]
    assert not dx[..., 1:].any()
    # Each earlier value and the tail have score 1/2 and the same final normalization seed.
    share = 0.5 / (0.5 * (window + 1) + READOUT_EPS)
    torch.testing.assert_close(dx[..., 0], torch.full_like(dx[..., 0], 2 * share), rtol=1e-12, atol=1e-14)
    dw = result["v_proj.weight"][::layer.op_d_v]
    torch.testing.assert_close(dw, torch.full_like(dw, (window + 1) * share), rtol=1e-12, atol=1e-14)


def test_perturbed_bias_reference_covers_grouped_edges_and_preserves_padding():
    write = fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax()))
    read = fsla.RoutingTerm((fsla.tied(), fsla.entmax(2)))
    routing = fsla.Routing((5, 7), write, (read, read), bias=True)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(277)
        layer = fsla.FSLA(routing, hidden_size=32, num_heads=2, d_v=5).cuda()
    generator = torch.Generator(device="cuda").manual_seed(311)
    x = torch.randn(2, 65, 32, device="cuda", dtype=torch.bfloat16, generator=generator)
    dy = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    with torch.no_grad():
        layer.route_bias.normal_(std=BIAS_STD, generator=Stream.ROUTE_BIAS.generator(277, x.device))
        layer.gain_bias.normal_(std=BIAS_STD, generator=Stream.GAIN_BIAS.generator(277, x.device))
    result = _fixed_reference(Call(TrainingCall(layer, x.requires_grad_(), dy)))
    assert result.keys() == training.slots.keys()
    for name, tensor in result.items():
        assert torch.isfinite(tensor).all() and tensor.any(), name
    assert not result["v_proj.weight"].unflatten(0, (2, 8))[:, 5:].any()
    assert not result["o_proj.weight"].unflatten(1, (2, 8))[:, :, 5:].any()
    assert result["route_W"][:, -routing.gain_columns:].any()
