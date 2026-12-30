# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Trainable CPU layer stand-in for admission, timing boundaries and retained graph checks."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from fsla.execution.prefill import select
from fsla.execution.strategies import HeadFirst, TrainingStrategy, WriteFirst
from fsla.ops._ext import KernelNotBuilt
from measure.cells import by_name
from measure.forward_facts import prepare
from measure.subjects import SUBJECTS

_CELL = "layer-dense-softmax-4-T40-w96-b3-dv32-h2-s7"


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0))
        self.routing = SimpleNamespace(bias=True)
        self.events = []

    def execution(self, context):
        return TrainingStrategy(HeadFirst(), WriteFirst())

    def forward(self, x):
        assert self.training and torch.is_grad_enabled() and x.requires_grad
        context = SimpleNamespace(training=SimpleNamespace(edges=3), device=x.device, length=x.shape[1],
                                  output="full", batch=x.shape[0], write_heads=2, window=64, widths=(16,), value_width=32)
        select(self, context, None)
        self.events.append("forward")
        y = x * self.scale
        y.register_hook(lambda grad: self.events.append("backward"))
        return y, SimpleNamespace(state=None)


@pytest.mark.parametrize("phase", ["forward", "backward", "step"])
@torch.no_grad()
def test_training_phase_stays_on_the_requested_graph(monkeypatch, phase):
    cell = by_name(_CELL)
    layer = Layer()
    monkeypatch.setattr("measure.training.seeded_layer", lambda *args, **kwargs: layer)
    monkeypatch.setattr("fsla.execution.memory.working_memory_bytes", lambda *_: 120)
    monkeypatch.setattr("fsla.execution.memory.training_bytes", lambda *_: (100, 150, 120))
    fx = dict(cell=cell, x=torch.ones(cell.B, cell.tokens, cell.hidden_size, dtype=torch.bfloat16))
    subject = SUBJECTS[f"layer_training_{phase}_stateless"]
    launch, info = prepare(subject, fx)
    assert layer.events == ["forward"]
    assert info["phase"] == phase and info["scan_order"] == "WriteFirst" and info["forward_order"] == "HeadFirst"
    assert info["working_memory_bytes"] == info["estimated_write_first_bytes"] == 120
    assert info["retained_graph"] == (phase == "backward")
    assert launch.inputs[0].requires_grad and not fx["x"].requires_grad
    for _ in range(2):
        layer.events.clear()
        result = launch.call()
        assert layer.events == (["forward", "backward"] if phase == "step" else [phase])
        if phase == "forward":
            assert result.grad_fn is not None
        else:
            dx, dw = result[-2:]
            assert torch.equal(dx, 2 * launch.inputs[1]) and dw.shape == layer.scale.shape
        assert layer.scale.grad is None and launch.inputs[0].grad is None


@pytest.mark.parametrize("phase", ["forward", "backward", "step"])
def test_unserved_training_fails_in_eager_setup(monkeypatch, phase):
    class Unserved(Layer):
        def forward(self, x):
            raise KernelNotBuilt("missing numerical backward")

    monkeypatch.setattr("measure.training.seeded_layer", lambda *args, **kwargs: Unserved())
    cell = by_name(_CELL)
    with pytest.raises(KernelNotBuilt, match="missing numerical backward"):
        prepare(SUBJECTS[f"layer_training_{phase}_stateless"],
                dict(cell=cell, x=torch.zeros(cell.B, cell.tokens, cell.hidden_size, dtype=torch.bfloat16)))
