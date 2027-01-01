# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Trainable CPU layer stand-in for admission, timing boundaries and retained graph checks."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from fsla_devtools.cells.streams import Stream

from fsla.execution.prefill import select
from fsla.execution.strategies import HeadFirst, TokenFirst, TrainingStrategy, WriteFirst
from fsla.ops._ext import KernelNotBuilt
from measure.cells import by_name
from measure.forward_facts import prepare
from measure.subjects import SUBJECTS
from measure.training import TrainingCall, fixture
from tests.oracle.layer_training import Call, training

_CELL = "layer-dense-softmax-4-T40-w96-b3-dv32-h2-s7"


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0))
        self.routing = SimpleNamespace(bias=True)
        self.events = []

    def execution(self, context):
        return TrainingStrategy(HeadFirst, TokenFirst, WriteFirst)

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
    # A routing with gains disabled owns an empty gain_bias, detached from the public computation.
    layer.gain_bias = torch.nn.Parameter(torch.empty(2, 0))
    layer.register_parameter("frozen", torch.nn.Parameter(torch.ones(1), requires_grad=False))
    monkeypatch.setattr("measure.training.seeded_layer", lambda *args, **kwargs: layer)
    monkeypatch.setattr("fsla.execution.memory.working_memory_bytes", lambda *_: 120)
    monkeypatch.setattr("fsla.execution.memory.training_bytes", lambda *_: (100, 150, 120))
    fx = dict(cell=cell, x=torch.ones(cell.B, cell.tokens, cell.hidden_size, dtype=torch.bfloat16))
    subject = SUBJECTS[f"layer_training_{phase}_stateless"]
    launch, info = prepare(subject, fx)
    assert layer.events == ["forward"]
    assert info["backward_order"] == "TokenFirst"
    assert info["phase"] == phase and info["scan_order"] == "WriteFirst" and info["forward_order"] == "HeadFirst"
    assert info["working_memory_bytes"] == info["estimated_write_first_bytes"] == info["workspace_budget_bytes"] == 120
    assert info["retained_graph"] == (phase == "backward")
    assert info["gradient_targets"] == ["hidden_states", "scale"]
    assert info["parameters"] == {"scale": dict(shape=[], elements=1, dtype="torch.float32")}
    assert ("QUERY" in info["streams"]) == (phase != "forward")
    assert len(set(info["streams"].values())) == len(info["streams"])
    assert info["dy_seed"] == (None if phase == "forward" else Stream.QUERY.seed(cell.seed))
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


def test_timing_and_oracle_share_the_same_ordinary_draw(monkeypatch):
    cell = by_name(_CELL)
    x = torch.ones(cell.B, cell.tokens + 2, cell.hidden_size, dtype=torch.bfloat16)
    x[:, cell.tokens:] = -1
    monkeypatch.setattr("tests.oracle.layer_training.saved_fixture", lambda c: dict(cell=c, x=x))
    timed = fixture(dict(cell=cell, x=x))
    compared = training.prepare(cell, {}).data
    assert timed.layer.training and compared.layer.training
    assert timed.targets().keys() == compared.targets().keys() == training.slots.keys() - {"output"}
    for name, tensor in timed.targets().items():
        assert tensor.requires_grad and torch.equal(tensor, compared.targets()[name]), name
    assert not timed.layer.route_bias.any() and not timed.layer.gain_bias.any()
    assert torch.equal(timed.x, x[:, :cell.tokens]) and timed.x.is_contiguous()
    assert timed.dy.dtype == torch.bfloat16 and timed.dy.shape == timed.x.shape
    assert torch.equal(timed.dy, compared.dy) and timed.dy.any(-1).all()


def test_ordinary_oracle_executes_once_and_records_the_public_choice():
    layer = Layer()
    layer.gain_bias = torch.nn.Parameter(torch.empty(2, 0))
    layer.register_parameter("frozen", torch.nn.Parameter(torch.ones(1), requires_grad=False))
    x = torch.ones(1, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    call = Call(TrainingCall(layer, x, torch.ones_like(x)))
    with pytest.raises(RuntimeError, match="observed execution plan"):
        training.reference(call)
    actual = training.subject(call)
    assert layer.events == ["forward", "backward"]
    assert call.selection[1] == TrainingStrategy(HeadFirst, TokenFirst, WriteFirst)
    assert actual.keys() == {"output", "hidden_states", "scale"}
    assert torch.equal(actual["hidden_states"], 2 * call.data.dy)


def test_ordinary_oracle_refuses_a_disconnected_parameter():
    layer = Layer()
    layer.unused = torch.nn.Parameter(torch.zeros(1))
    x = torch.ones(1, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError, match="not have been used|unused"):
        training.subject(Call(TrainingCall(layer, x, torch.ones_like(x))))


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


@pytest.mark.parametrize("phase", ["forward", "backward", "step"])
@pytest.mark.parametrize("stale", [False, True])
def test_replay_must_follow_changed_inputs_and_restore_them(monkeypatch, phase, stale):
    from measure.tests import training_checks as checks
    from measure.training import phase_launch

    data = TrainingCall(Layer(), torch.ones(1, 2, 8, requires_grad=True), torch.ones(1, 2, 8))
    launch = phase_launch(data, phase)
    original = launch.inputs[-1].detach().clone()

    def capture(entry):
        result = entry.call()

        def replay():
            if not stale:
                fresh = entry.call()
                with torch.no_grad():
                    for key, actual in checks._outputs(result, phase, data.targets()).items():
                        actual.copy_(checks._outputs(fresh, phase, data.targets())[key])
        return SimpleNamespace(replay=replay), result

    monkeypatch.setattr(checks, "_capture", capture)
    built = dict(phase=phase, gradient_targets=list(data.targets()))
    if stale:
        with pytest.raises(AssertionError, match="changed input|zero cotangent"):
            checks._replay(launch, built)
    else:
        assert set(checks._replay(launch, built)) == {"original", "zero", "restored"}
    assert torch.equal(launch.inputs[-1], original)


def test_both_executions_must_pass_the_oracle():
    from measure.tests.training_checks import _check, _difference
    from tests.oracle.tolerances import TrainingCell

    reference = torch.tensor([1.0], dtype=torch.float64)
    cell = TrainingCell(magnitudes=torch.tensor([0.125]), narrow=False)
    assert _check("output", reference + 0.125, reference - 0.125, reference, cell)["passed"]
    for a, b in [(0.0, 0.25), (0.25, 0.0), (0.25, 0.25)]:
        assert not _check("output", reference + a, reference + b, reference, cell)["passed"]
    with pytest.raises(AssertionError, match="nonfinite"):
        _difference(reference, reference * float("nan"))
