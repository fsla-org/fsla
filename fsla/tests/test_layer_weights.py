# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The native parameters and their logical checkpoint representation."""

import pytest
import torch
from torch import nn

from fsla.layer import FSLA
from fsla.routing.producer import Routing, RoutingTerm
from fsla.routing.types import softmax


def _layer(width=13, heads=2):
    term = RoutingTerm((softmax(), softmax()), gain=True)
    return FSLA(Routing(topology=(16, 16), write=term, read=(term,), bias=True),
                hidden_size=32, num_heads=heads, d_v=width).eval()


def _check(layer, logical):
    assert layer.route_bias.dtype == layer.gain_bias.dtype == torch.float32
    assert layer.route_W.dtype == layer.v_proj.weight.dtype == layer.o_proj.weight.dtype == torch.bfloat16
    assert all(p.is_contiguous() for p in layer.parameters())
    actual = layer.state_dict()
    assert actual.keys() == logical.keys()
    for name, value in logical.items():
        assert torch.equal(actual[name], value.to(actual[name].dtype))
        assert actual[name].untyped_storage().nbytes() == actual[name].nbytes
    h, w = layer.num_heads, layer.op_d_v
    assert not layer.v_proj.weight.view(h, w, 32)[:, layer.d_v:].count_nonzero()
    assert not layer.o_proj.weight.view(32, h, w)[:, :, layer.d_v:].count_nonzero()


@pytest.mark.parametrize("width", [1, 8, 13, 45, 65, 127, 128])
@pytest.mark.parametrize("assign", [False, True])
def test_logical_draw_and_checkpoint_round_trip(width, assign):
    torch.manual_seed(17)
    model = _layer(width)
    torch.manual_seed(17)
    route = torch.empty_like(model.route_W, dtype=torch.float32)
    nn.init.kaiming_uniform_(route.flatten(0, 1), a=5 ** 0.5)
    logical = {"route_W": route, "gain_bias": torch.zeros_like(model.gain_bias),
               "route_bias": torch.zeros_like(model.route_bias),
               "v_proj.weight": nn.Linear(32, 2 * width, bias=False).weight,
               "o_proj.weight": nn.Linear(2 * width, 32, bias=False).weight}
    _check(model, logical)
    checkpoint = {"0." + k: torch.randn_like(t) for k, t in logical.items()}
    wrapped = nn.Sequential(model)
    wrapped.load_state_dict(checkpoint, assign=assign)
    _check(model, {k[2:]: t for k, t in checkpoint.items()})
    assert all(t.requires_grad for t in wrapped.state_dict(keep_vars=True).values())
    target = _layer(width)
    target.load_state_dict(model.state_dict(), assign=assign)
    _check(target, model.state_dict())


def test_a_physical_weight_is_not_a_logical_checkpoint():
    layer = _layer()
    with pytest.raises(RuntimeError, match="size mismatch for v_proj.weight"):
        layer.load_state_dict({"v_proj.weight": layer.v_proj.weight}, strict=False, assign=True)


@torch.inference_mode()
def test_native_weights_follow_inference_mutation_and_shared_storage_replacement():
    layer = _layer(32, 1)
    x = torch.ones(1, 1, 32, dtype=torch.bfloat16)
    before = layer._weights(x)
    assert before.route_W is layer.route_W and before.v_W is layer.v_proj.weight
    assert before.route_bias is layer.route_bias and before.gain_bias is layer.gain_bias
    expected = before.v_W.T.clone()
    layer.load_state_dict({"v_proj.weight": before.v_W.T}, strict=False, assign=True)
    after = layer._weights(x)
    assert after.v_W is layer.v_proj.weight and torch.equal(after.v_W, expected)
    layer.v_proj.weight.zero_()
    assert not layer._weights(x).v_W.count_nonzero()
    for param in layer.parameters():
        param.add_(1)
    assert torch.equal(layer._weights(x).v_W, torch.ones_like(expected))


def test_native_casts_preserve_bias_values_and_double_preserves_the_reference():
    layer = _layer()
    with torch.no_grad():
        layer.route_bias.fill_(1.001)
        layer.gain_bias.fill_(2.003)
    logical = {k: t.clone() for k, t in layer.state_dict().items()}
    layer.to("cpu", torch.bfloat16)
    _check(layer, logical)
    layer.double()
    assert all(p.dtype == torch.float64 for p in layer.parameters())
    weights = layer._weights(torch.ones(1, 1, 32, dtype=torch.float64))
    assert weights.route_W is layer.route_W and weights.v_W is layer.v_proj.weight
    _check(layer.bfloat16(), logical)


@torch.no_grad()
def test_the_output_projection_keeps_bf16_range_inside_fp16_autocast():
    layer = _layer(32, 1)
    layer.o_proj.weight.fill_(1)
    x = torch.full((1, 1, 32), 4096.0, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.float16):
        y = layer.o_proj.project(x)
    assert y.dtype == torch.bfloat16 and torch.equal(y, torch.full_like(y, 131072.0))


@torch.no_grad()
def test_reset_parameters_draws_only_the_logical_width_and_restores_zero_padding():
    layer = _layer()
    for projection in (layer.v_proj, layer.o_proj):
        projection.weight.fill_(1)
        projection.reset_parameters()
    logical = layer.state_dict()
    width = layer.num_heads * layer.d_v
    assert logical["v_proj.weight"].shape == (width, layer.hidden_size)
    assert logical["o_proj.weight"].shape == (layer.hidden_size, width)
    _check(layer, logical)


@pytest.mark.parametrize("batch", [1, 3])
@torch.no_grad()
def test_projection_writes_only_the_requested_range(batch):
    layer = _layer(35, 2)
    vectors = torch.randn(batch, 64, 80, dtype=torch.bfloat16)[:, :63]
    result = torch.full((batch, 131, 32), -1, dtype=torch.bfloat16)
    target = result[:, 64:127]
    expected = nn.functional.linear(vectors.contiguous(), layer.o_proj.weight)
    assert layer.o_proj.project(vectors, target) is target
    torch.testing.assert_close(target, expected, rtol=0, atol=0)
    assert (result[:, :64] == -1).all() and (result[:, 127:] == -1).all()


@pytest.mark.parametrize("offset", [0, 1])
def test_assigned_producer_weights_have_a_native_base(offset):
    layer = _layer(32, 1)
    original = layer.state_dict()
    for name in ("route_W", "v_proj.weight"):
        weight = original[name]
        backing = torch.empty(weight.numel() + offset, dtype=weight.dtype)
        original[name] = backing[offset:].view_as(weight).copy_(weight)
    layer.load_state_dict(original, assign=True)
    for name in ("route_W", "v_proj.weight"):
        assigned = layer.get_parameter(name)
        assert torch.equal(assigned, original[name])
        assert assigned.data_ptr() % 16 == 0
        assert (assigned.data_ptr() == original[name].data_ptr()) == (offset == 0)


@torch.no_grad()
def test_misplaced_output_projection_fails_before_prefill_or_decode():
    from fsla.layer import LayerContinuation

    layer = _layer()
    layer.o_proj.to("meta")
    state = layer.new_state(1, "cpu")
    for tokens in (1, 65):
        with pytest.raises(ValueError, match="output projection is on"):
            layer(torch.zeros(1, tokens, 32, dtype=torch.bfloat16), LayerContinuation(state))
        assert not state._plane.any()
