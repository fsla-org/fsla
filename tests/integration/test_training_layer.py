# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A loss on a short tail must reach writes before the cut through the public layer."""
from __future__ import annotations

import pytest
import torch
from fsla_devtools.compare import assert_slots_close

import fsla
from fsla.ops import backward
from fsla.ops.window import window_of
from tests.oracle.tolerances import BACKWARD_DIAGNOSTIC

pytestmark = pytest.mark.cuda
_OWED = pytest.mark.requires_kernel("carry_backward_read", "carry_backward_write", "carry_backward_plan",
                                    "intra_backward", "readout_backward", "produce_prefill_backward")


def _tail(layer, hidden, strategy):
    selected = []

    def choose(context):
        assert context.training is not None
        selected.append(strategy)
        return strategy

    layer.execution = choose
    x = hidden.detach().requires_grad_()
    layer.zero_grad(set_to_none=True)
    y, continuation = layer(x)
    assert continuation.state is None
    y[:, 4096:].float().sum().backward()
    assert selected == [strategy]
    assert x.grad[:, :4096].any(), "the tail loss must differentiate earlier writes"
    gradients = {"hidden": x.grad}
    for name, param in layer.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        gradients[name] = param.grad
    return gradients


@_OWED
@pytest.mark.parametrize("forward", [fsla.HeadFirst, fsla.TokenFirst])
@pytest.mark.parametrize("backward", [fsla.ReadFirst, fsla.WriteFirst])
def test_tail_reaches_earlier_writes_and_parameter_update(forward, backward):
    torch.manual_seed(4160)
    term = fsla.RoutingTerm((fsla.softmax(), fsla.softmax()), gain=True)
    routing = fsla.Routing((16, 16), term, (term, term), bias=True)
    layer = fsla.FSLA(routing, hidden_size=128, num_heads=2, d_v=64).cuda().train()
    hidden = torch.randn(1, 4160, 128, device="cuda", dtype=torch.bfloat16)
    split = fsla.TrainingStrategy(forward(max_heads=1, max_tokens=4096), backward())
    actual = _tail(layer, hidden, split)
    whole = _tail(layer, hidden, fsla.TrainingStrategy(fsla.HeadFirst(), fsla.ReadFirst()))
    assert actual.keys() == whole.keys()
    for key, grad in actual.items():
        assert_slots_close(grad, whole[key], rule=BACKWARD_DIAGNOSTIC, what=key)

    before = layer.v_proj.weight.detach().clone()
    torch.optim.SGD(layer.parameters(), lr=1.0).step()
    assert not torch.equal(layer.v_proj.weight, before)
    assert torch.isfinite(layer.v_proj.weight).all()


@_OWED
@pytest.mark.parametrize("phase", ["forward", "backward", "step"])
def test_replay_reinitializes_training_storage(phase):
    """Use one stream for setup, capture and eager checks, including the retained pullback."""
    torch.manual_seed(265)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        term = fsla.RoutingTerm((fsla.softmax(), fsla.softmax()), gain=True)
        routing = fsla.Routing((16, 16), term, (term, term), bias=True)
        choice = fsla.TrainingStrategy(fsla.TokenFirst(max_tokens=4096, max_heads=1), fsla.WriteFirst())
        layer = fsla.FSLA(routing, hidden_size=128, num_heads=2, d_v=64, execution=lambda _: choice).cuda().train()
        x = torch.randn(1, 4160, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)
        targets = x, *layer.parameters()
        initial = layer(x)[0] if phase == "backward" else None

        def run():
            y = initial if initial is not None else layer(x)[0]
            if phase == "forward":
                return (y,)
            gradients = torch.autograd.grad(y, targets, dy, retain_graph=initial is not None)
            return gradients if initial is not None else (y, *gradients)

        for _ in range(3):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run()
        for _ in range(2):
            with torch.no_grad():
                if initial is None:
                    x.neg_()
                dy.neg_()
            expected = run()
            graph.replay()
            for i, (got, want) in enumerate(zip(captured, expected, strict=True)):
                assert_slots_close(got.detach(), want.detach(), rule=BACKWARD_DIAGNOSTIC, what=f"{phase}.{i}")


def _observe_bindings(monkeypatch):
    """Record the real calls and shared normalization buffers without retaining tensors."""
    seen = []

    def observe(name):
        bind = getattr(backward, "bind_" + name)

        def record(*args, **kwargs):
            planes = args[3:5] if name == "readout_backward" else args[1:3]
            seeds = None if name == "produce_prefill_backward" else tuple(t.data_ptr() for t in planes)
            seen.append((name, seeds))
            return bind(*args, **kwargs)
        return record

    for name in ("readout_backward", "carry_backward_read", "carry_backward_write", "intra_backward",
                 "produce_prefill_backward"):
        monkeypatch.setattr(backward, "bind_" + name, observe(name))
    return seen


@_OWED
@pytest.mark.parametrize("segments", [1, 3])
@pytest.mark.parametrize("edges", ["all", "input", "output"])
@pytest.mark.parametrize("order", [fsla.ReadFirst, fsla.WriteFirst])
def test_retained_pullback_uses_only_requested_edges(monkeypatch, segments, edges, order):
    torch.manual_seed(73)
    write = fsla.RoutingTerm((fsla.entmax(2), fsla.softmax()))
    read = fsla.RoutingTerm((fsla.tied(), fsla.softmax()))
    routing = fsla.Routing((5, 7), write, (read, read), bias=True)
    window = window_of()
    choice = fsla.TrainingStrategy(fsla.HeadFirst(max_tokens=window), order())
    layer = fsla.FSLA(routing, hidden_size=16, num_heads=3, d_v=5, execution=lambda _: choice).cuda().train()
    layer.requires_grad_(edges == "all")
    layer.o_proj.weight.requires_grad_(edges != "input")
    x = torch.randn(1, (segments - 1) * window + 1, 16, device="cuda", dtype=torch.bfloat16, requires_grad=edges != "output")
    y, _ = layer(x)
    calls = _observe_bindings(monkeypatch)
    first, second = "carry_backward_read", "carry_backward_write"
    if order is fsla.WriteFirst:
        first, second = second, first
    finish = ["intra_backward", "produce_prefill_backward"]
    steps = (["readout_backward", first, second, *finish] if segments == 1 else
             ["readout_backward", first] * segments + ["readout_backward", second, *finish] * segments)

    for retain in (True, False):
        calls.clear()
        x.grad = None
        layer.zero_grad(set_to_none=True)
        y[:, -1].float().sum().backward(retain_graph=retain)
        assert [name for name, _ in calls] == ([] if edges == "output" else steps)
        assert (x.grad is not None) == x.requires_grad
        assert all((p.grad is not None) == p.requires_grad for p in layer.parameters())
        if segments == 1 and calls:
            assert len({seeds for _, seeds in calls[:-1]}) == 1
        if edges == "all":
            assert not layer.v_proj.weight.grad.view(3, 8, 16)[:, 5:].any()
        if edges != "input":
            assert not layer.o_proj.weight.grad.view(16, 3, 8)[:, :, 5:].any()
