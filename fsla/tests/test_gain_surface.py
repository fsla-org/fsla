# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Independent gain columns on write and read terms, including shared solves."""

from __future__ import annotations

import pytest
import torch

from fsla.layer import FSLA
from fsla.ops.produce import produce_prefill
from fsla.routing.producer import Routing, RoutingTerm
from fsla.routing.types import entmax, softmax, tied

_H, _DV = 2, 32
_HIDDEN = _H * _DV


def _layer(*, gain: bool, **kwargs) -> FSLA:
    #: the alternating scheme: every side has a dense level (docs/specs/interface/bundle.md)
    routing = Routing(widths=(4, 4), write=RoutingTerm((entmax(1.5), softmax()), gain=gain),
                      read=(RoutingTerm((softmax(), entmax(1.5)), gain=False),),
                      **kwargs)
    return FSLA(routing, hidden_size=_HIDDEN, num_heads=_H, d_v=_DV).double()


def _side(factors, name):
    """One of the bundle's per-level tensor tuples by name: the rows or the scales of a side."""
    kind, side = name.split("_")
    return tuple(block.data for block in factors.side(side)) if kind == "rows" else factors.scales(side)


def _factors(layer: FSLA, x: torch.Tensor):
    return produce_prefill(x, layer.routing, layer._weights(x))[0]


def _gain(layer: FSLA, x: torch.Tensor):
    """``(gain, with, without)``: the layer's bundle, its gain-free twin's (the same routing columns, the gain column
    removed) and the write gain between them -- write level 0's scale over the twin's, since the producer folds its
    gain into that scale and nowhere else (docs/specs/interface/operands.md)."""
    twin = _layer(gain=False)
    with torch.no_grad():
        twin.route_W.copy_(layer.route_W[:, :twin.route_W.shape[1]])
    with_gain, without = _factors(layer, x), _factors(twin, x)
    return with_gain.write[0].scale / without.write[0].scale, with_gain, without


def test_gain_is_declared_only_on_a_term():
    import inspect

    for cls in (Routing, FSLA):
        assert {"gain", "write_gain", "read_gain", "gain_config"}.isdisjoint(inspect.signature(cls).parameters)
    with pytest.raises(TypeError, match="gain must be a bool"):
        RoutingTerm((softmax(),), gain="auto")


def test_defaults_follow_the_registry_after_resolving_ties(monkeypatch):
    from dataclasses import replace

    from fsla.routing.activations import ACTIVATION_REGISTRY

    tag = entmax(1.5).tag
    monkeypatch.setitem(ACTIVATION_REGISTRY, tag, replace(ACTIVATION_REGISTRY[tag], simplex=False))
    levels = (entmax(1.5), softmax())
    read = (RoutingTerm((tied(), softmax())), RoutingTerm((softmax(), tied())),
            RoutingTerm(levels, gain=True), RoutingTerm((softmax(), softmax()), gain=False))
    routing = Routing(widths=(4, 4), write=RoutingTerm(levels), read=read)
    assert routing.write.gain is False
    assert tuple(t.gain for t in routing.read) == (False, True, True, False)
    assert routing.gain_columns == 2
    assert routing.layout().gain_offsets == (None, None, 0, 1, None)
    defaults = Routing(widths=(4, 4), write=RoutingTerm((softmax(), softmax())), read=(read[0],))
    assert defaults.write.gain and defaults.read[0].gain
    assert defaults.layout().gain_offsets == (0, 1)


@pytest.mark.parametrize("flags", [(True, True, True), (False, True, False), (True, False, True), (False, False, False)])
def test_gain_columns_scale_only_their_own_first_level(flags):
    def make(enabled):
        w, a, b = enabled
        r = Routing(widths=(4, 4), write=RoutingTerm((softmax(), softmax()), gain=w),
                    read=(RoutingTerm((tied(), softmax()), gain=a), RoutingTerm((softmax(), softmax()), gain=b)))
        return FSLA(r, hidden_size=_HIDDEN, num_heads=_H, d_v=_DV).double()

    torch.manual_seed(19)
    layer, twin = make(flags), make((False, False, False))
    cols = twin.route_W.shape[1]
    assert layer.route_W.shape[1] == cols + sum(flags)
    x = torch.randn(2, 6, _HIDDEN, dtype=torch.float64)
    with torch.no_grad():
        twin.route_W.copy_(layer.route_W[:, :cols])
        layer.gain_bias.normal_()
        before, after = _factors(twin, x), _factors(layer, x)
        logits = torch.einsum("btd,hcd->bhct", x, layer.route_W[:, cols:])
        gains = torch.nn.functional.softplus(logits + layer.gain_bias[..., None]).float()
    for side in ("write", "read"):
        for a, b in zip(before.side(side), after.side(side), strict=True):
            assert torch.equal(a.data, b.data)
        assert torch.equal(before.side(side)[1].scale, after.side(side)[1].scale)
    columns = iter(gains.unbind(2))
    for enabled, side, selection in zip(flags, ("write", "read", "read"),
                                       (slice(None), slice(0, None, 2), slice(1, None, 2)), strict=True):
        base = before.side(side)[0].scale[:, selection]
        expected = base * next(columns) if enabled else base
        torch.testing.assert_close(after.side(side)[0].scale[:, selection], expected)
    if any(flags):
        routes = _factors(layer, x)
        read, write = routes.dequantized()
        (read[0].sum() + write[0].sum()).backward()
        assert (layer.gain_bias.grad.abs() > 0).all()
        assert (layer.route_W.grad[:, cols:].abs().sum(-1) > 0).all()


def test_write_gain_only_changes_write_level_zero_scale():
    torch.manual_seed(5)
    x = torch.randn(2, 6, _HIDDEN, dtype=torch.float64)
    layer = _layer(gain=True)
    gain, with_gain, without = _gain(layer, x)
    assert gain.shape == (2, _H, 6) and bool((gain > 0).all()) and float((gain - 1).abs().max()) > 1e-2
    for name in ("rows_read", "rows_write", "scales_read"):
        for level, (a, b) in enumerate(zip(_side(with_gain, name), _side(without, name))):
            assert torch.equal(a, b), f"the gain reached {name}[{level}]"
    for level in range(1, len(with_gain.write)):
        assert torch.equal(with_gain.write[level].scale, without.write[level].scale), f"the gain reached level {level}"


def test_the_disabled_gain_removes_the_column_rather_than_pinning_it():
    """`gain=False` REMOVES the projection column: a parameter whose value is fixed is
    a parameter whose gradient is wasted, and a missing column is a constant."""
    routed = _layer(gain=False).routing.layout().packed_router_width
    assert _layer(gain=False).route_W.shape[1] == routed
    assert _layer(gain=True).route_W.shape[1] == routed + 1
    disabled = _layer(gain=False)
    assert disabled.gain_bias.shape == (_H, 0)
    assert "gain_bias" not in dict(disabled.named_parameters())
    assert dict(disabled.named_buffers())["gain_bias"] is disabled.gain_bias
    restored = _layer(gain=False)
    checkpoint = disabled.state_dict()
    checkpoint["gain_bias"].requires_grad_()
    restored.load_state_dict(checkpoint, strict=True, assign=True)
    assert restored.state_dict()["gain_bias"].shape == (_H, 0)
    assert not restored.gain_bias.requires_grad
    assert _layer(gain=True).gain_bias.shape[-1] == 1


def test_the_gain_rides_the_router_gemm_and_is_not_a_second_projection():
    """THE FUSION, stated where it can fail: the gain's weight is `route_W`'s trailing
    span and there is no second weight anywhere on the module. Perturbing exactly those
    columns must move the gain and nothing else."""
    layer = _layer(gain=True)
    names = {name for name, _ in layer.named_parameters()}
    assert names == {"route_W", "gain_bias", "v_proj.weight", "o_proj.weight"}, (
        f"the gain kept a projection of its own: {sorted(names)}")

    x = torch.randn(2, 6, _HIDDEN, dtype=torch.float64)
    before = _factors(layer, x)
    with torch.no_grad():
        layer.route_W[:, -1, :] += 1.0
    after = _factors(layer, x)
    assert not torch.allclose(before.write[0].scale, after.write[0].scale), (
        "the trailing column does not reach the gain")
    for name in ("rows_read", "rows_write", "scales_read", "scales_write"):
        for level, (b, a) in enumerate(zip(_side(before, name), _side(after, name))):
            if (name, level) != ("scales_write", 0):
                assert torch.equal(b, a), f"the gain column moved {name}[{level}]"


@pytest.mark.parametrize("target", [1e-8, 1.0, 1000.0])
def test_the_side_gain_bias_init_places_the_zero_logit_gain(target):
    """`gain_bias_init` is the flagged model-level init decision, inverted through
    `softplus` so an all-zero-logit gain starts where the caller asked."""
    layer = _layer(gain=True, gain_bias_init=target)
    assert layer.routing.write.gain and not layer.routing.read[0].gain and layer.gain_bias.shape == (_H, 1)
    with torch.no_grad():
        layer.route_W.zero_()
    gain, _, _ = _gain(layer, torch.randn(1, 3, _HIDDEN, dtype=torch.float64))
    torch.testing.assert_close(gain, torch.full_like(gain, target), rtol=1e-6, atol=0)


@pytest.mark.parametrize("target", [0.0, -1.0, float("nan"), float("inf"), -float("inf")])
def test_gain_initialization_requires_a_finite_positive_target(target):
    with pytest.raises(ValueError, match="finite and positive"):
        _layer(gain=True, gain_bias_init=target)


def test_one_bias_a_column_the_routing_bias_never_reaches_the_gain():
    """ONE BIAS A COLUMN (the owner, 2026-11-27): `route_bias` covers the routing columns alone and `gain_bias` is the
    gain column's only bias, so `gain_bias_init` sets the starting gain exactly whatever the routing bias holds."""
    layer = _layer(gain=True, gain_bias_init=1.0, bias=True)
    assert layer.route_bias.shape == (_H, layer.routing.layout().packed_router_width)
    with torch.no_grad():
        layer.route_W.zero_()
        layer.route_bias.fill_(3.0)
    gain, _, _ = _gain(layer, torch.randn(1, 3, _HIDDEN, dtype=torch.float64))
    torch.testing.assert_close(gain, torch.ones(1, _H, 3), rtol=1e-6, atol=1e-6)
