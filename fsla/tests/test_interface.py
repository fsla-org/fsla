# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Gradient reachability, device admission and public exports."""
from __future__ import annotations

import pytest
import torch

import fsla
from fsla.ops.produce import produce_prefill
from fsla.ops.validation import BackwardNotImplemented, requires_backward
from tests.conftest import build_layer

# --- the predicate -----------------------------------------------------------


def test_the_predicate_is_false_whenever_grad_is_globally_off():
    leaf = torch.zeros(2, requires_grad=True)
    assert requires_backward(leaf) is True
    with torch.no_grad():
        assert requires_backward(leaf) is False


def test_the_predicate_walks_into_the_per_level_tuples():
    """The routing allocations arrive as one tensor per level. A predicate that only
    looked at its top-level arguments would see a tuple, find no `requires_grad`, and
    send a grad-requiring call to a forward-only kernel."""
    leaf = torch.zeros(2, requires_grad=True)
    assert requires_backward((torch.zeros(2), leaf)) is True
    assert requires_backward([[torch.zeros(2), (leaf,)]]) is True
    assert requires_backward((torch.zeros(2), torch.zeros(2))) is False


def test_the_predicate_ignores_non_tensors_rather_than_guessing():
    assert requires_backward(None, "plan", 3, object()) is False


def _dense_routing():
    """One softmax solve serving both sides: a tied read over a softmax write."""
    return (fsla.softmax(), fsla.tied())


def _tiny_routing(requires_grad: bool, device: str = "cpu"):
    """Produce a small route bundle whose factors and gains inherit the input gradient setting."""
    torch.manual_seed(3)
    B, T, H, d_v, hidden, w = 1, 8, 1, 32, 8, 16
    layer = build_layer(hidden_size=hidden, num_heads=H, widths=(w,), d_v=d_v, routing=_dense_routing()).to(device)
    x = torch.randn(B, T, hidden, device=device, requires_grad=requires_grad)
    routes, _values, masks, density = produce_prefill(x, layer.routing, layer._weights(x))
    v = torch.randn(B, T, H, d_v, device=device, requires_grad=requires_grad)
    return v, routes, masks, density


def test_a_grad_bearing_prefill_is_refused_loudly():
    """The prefill has no reverse pass until the native backward is rebuilt, so a call that carries a gradient
    must RAISE, by name, before any launch -- never sever the graph silently (the layer-dispatch autograd gap).
    The same bundle without a gradient is refused by the envelope's device clause, the CPU operands' (the descriptor's device
    clause)."""
    v, routes, masks, density = _tiny_routing(requires_grad=True)
    values = v
    assert requires_backward(values, *routes.tensors()) is True
    with pytest.raises(BackwardNotImplemented, match="has no reverse pass"):
        fsla.prefill(routes, values, masks, density)
    with torch.no_grad(), pytest.raises(NotImplementedError, match="CUDA kernel"):
        fsla.prefill(routes, values, masks, density)


def test_cpu_operands_fail_before_plugin_loading(monkeypatch):
    from fsla.ops import _ext

    monkeypatch.setattr(_ext, "extension", lambda: pytest.fail("queried plugin before validating device"))
    with pytest.raises(NotImplementedError, match="CUDA kernel"):
        _ext.device_index(torch.device("cpu"))


def test_the_top_level_exports_are_exactly_the_declared_api():
    """`__all__` is the contract; a name that is exported but not declared is a name
    nobody promised and everybody will import anyway."""
    for name in fsla.__all__:
        assert hasattr(fsla, name), f"{name} is in __all__ but not importable"
    assert "prefill" in fsla.__all__
    assert not any(name.startswith("_") and name != "__version__" for name in fsla.__all__), (
        "a private name must not be re-exported: the op's public spelling is prefill")
