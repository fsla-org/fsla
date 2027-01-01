# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A loss on a short tail must reach writes before the cut through the public layer."""
from __future__ import annotations

import pytest
import torch
from fsla_devtools.compare import assert_slots_close

import fsla
from fsla.execution.prefill import _observe_execution
from fsla.ops import backward
from fsla.ops.window import window_of
from measure.cells import by_name
from measure.cells.layer import build
from measure.training import TrainingCall, fixture
from tests.oracle.layer_training import Call, training

pytestmark = pytest.mark.cuda


def _tail(layer, hidden, strategy):
    selected = []

    def choose(context):
        assert context.training is not None
        selected.append(strategy)
        return strategy

    layer.execution = choose
    x = hidden.detach().requires_grad_()
    layer.zero_grad(set_to_none=True)
    with _observe_execution() as executions:
        y, continuation = layer(x)
    assert continuation.state is None
    y[:, 4096:].float().sum().backward()
    assert selected == [strategy]
    assert x.grad[:, :4096].any(), "the tail loss must differentiate earlier writes"
    gradients = {"hidden_states": x.grad}
    for name, param in layer.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        gradients[name] = param.grad
    dy = torch.zeros_like(y)
    dy[:, 4096:] = 1
    return gradients, Call(TrainingCall(layer, x, dy), executions[0])


@pytest.mark.parametrize("forward", [fsla.HeadFirst, fsla.TokenFirst])
@pytest.mark.parametrize("backward", [fsla.HeadFirst, fsla.TokenFirst])
@pytest.mark.parametrize("scan", [fsla.ReadFirst, fsla.WriteFirst])
def test_tail_reaches_earlier_writes_and_parameter_update(forward, backward, scan):
    torch.manual_seed(4160)
    term = fsla.RoutingTerm((fsla.softmax(), fsla.softmax()), gain=True)
    routing = fsla.Routing((16, 16), term, (term, term), bias=True)
    layer = fsla.FSLA(routing, hidden_size=128, num_heads=2, d_v=64).cuda().train()
    hidden = torch.randn(1, 4160, 128, device="cuda", dtype=torch.bfloat16)
    split = fsla.TrainingStrategy(forward, backward, scan, max_heads=1, max_tokens=4096)
    actual, call = _tail(layer, hidden, split)
    whole, _ = _tail(layer, hidden, fsla.TrainingStrategy(fsla.HeadFirst, fsla.HeadFirst, fsla.ReadFirst))
    reference, cells = training.reference(call)
    del reference["output"]
    _compare(actual, reference, cells, "segmented")
    _compare(whole, reference, cells, "whole")

    before = layer.v_proj.weight.detach().clone()
    torch.optim.SGD(layer.parameters(), lr=1.0).step()
    assert not torch.equal(layer.v_proj.weight, before)
    assert torch.isfinite(layer.v_proj.weight).all()


def _replay_fixture(terms):
    if terms == 2:
        # Keep the short tail and both writer blocks in the forced traversal.
        term = fsla.RoutingTerm((fsla.softmax(), fsla.softmax()), gain=True)
        routing = fsla.Routing((16, 16), term, (term, term), bias=True)
        choice = fsla.TrainingStrategy(fsla.TokenFirst, fsla.TokenFirst, fsla.WriteFirst, max_tokens=4096, max_heads=1)
        layer = fsla.FSLA(routing, hidden_size=128, num_heads=2, d_v=64, execution=lambda _: choice).cuda().train()
        x = torch.randn(1, 4160, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        return TrainingCall(layer, x, torch.randn_like(x))
    group = "-q4" if terms == 4 else ""
    cell = by_name(f"layer-alt-entmax1.5-16x16x16x16-T8192-w2048{group}-h4-g4-s7401")
    return fixture(build(cell))


def _compare(actual, expected, cells, label):
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        assert_slots_close(value.detach(), expected[name], rule=training.slots[name], cell=cells[name],
                           what=f"{label}.{name}")


def _replay(call, phase, stream):
    targets = call.targets()
    saved = []

    def snapshot(tensor):
        # CUDA writes can change a saved plane without changing its PyTorch version.
        value = tensor.detach()
        saved.append((value, value.clone()))
        return value

    initial = None
    if phase == "backward":
        with torch.autograd.graph.saved_tensors_hooks(snapshot, lambda value: value):
            initial = call.forward()
        assert saved

    def run(retained=None):
        y = call.forward() if retained is None else retained
        results = {"output": y}
        if phase != "forward":
            gradients = torch.autograd.grad(y, tuple(targets.values()), call.dy, retain_graph=retained is not None)
            results.update(zip(targets, gradients, strict=True))
        return results

    for _ in range(3):
        run(initial)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run(initial)
    x, dy = call.x.detach().clone(), call.dy.clone()
    for shift in (1, 2, 0):
        with torch.no_grad():
            if initial is None:
                call.x.copy_(x.roll(shift, dims=1))
            if phase != "forward":
                call.dy.copy_(dy.roll(-shift, dims=1))
        # Always rebuild the eager forward. A corrupt retained graph cannot be its own reference.
        with _observe_execution() as executions:
            eager = run()
        # Independent reductions can reassociate. Anchoring every branch to the
        # same FP64 result also bounds their pairwise difference by twice its allowance.
        selection, = executions
        reference, cells = training.reference(Call(call, selection), forward_only=phase == "forward")
        _compare(eager, reference, cells, "eager")
        if initial is not None:
            _compare(run(initial), reference, cells, "retained")
        graph.replay()
        _compare(captured, reference, cells, phase)
        del eager, reference, cells
        assert all(value.grad is None for value in targets.values())
        for i, (value, original) in enumerate(saved):
            assert torch.equal(value, original), f"retained forward save {i} changed"


@pytest.mark.parametrize("terms,split", [(1, False), (4, False), (4, True), (2, True)],
                         ids=["default-one", "default-four", "segmented-four", "segmented-tail"])
@pytest.mark.parametrize("phase", ["forward", "backward", "step"])
def test_replay_reinitializes_training_storage(phase, terms, split):
    """Use one stream for setup, capture and eager checks, including the retained pullback."""
    torch.manual_seed(265)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        call = _replay_fixture(terms)
        if split and terms == 4:
            choice = fsla.TrainingStrategy(fsla.HeadFirst, fsla.TokenFirst, fsla.ReadFirst, max_tokens=window_of())
            call.layer.execution = lambda _: choice
        with _observe_execution() as executions:
            call.forward()
        (context, strategy, shape), = executions
        assert context.read_terms == terms and context.length > context.window
        assert isinstance(strategy, fsla.TrainingStrategy)
        if terms != 2:
            assert context.logical_widths == (16,) * 4
        if split:
            assert shape.steps > 1
        else:
            assert call.layer.execution is fsla.default_execution
        _replay(call, phase, stream)


def _observe_bindings(monkeypatch):
    """Record the real calls and shared normalization buffers without retaining tensors."""
    seen = []

    def observe(name):
        bind = getattr(backward, "bind_" + name)

        def record(*args, **kwargs):
            if name == "readout_backward":
                planes = args[2:6]
            elif name == "intra_backward":
                planes = args[1:4]
            elif name == "produce_prefill_backward":
                planes = ()
            else:
                planes = args[1:3]
            seen.append((name, tuple(None if t is None else t.data_ptr() for t in planes)))
            return bind(*args, **kwargs)
        return record

    for name in ("readout_backward", "carry_backward_read", "carry_backward_write", "intra_backward",
                 "produce_prefill_backward"):
        monkeypatch.setattr(backward, "bind_" + name, observe(name))
    return seen


@pytest.mark.parametrize("segments", [1, 3])
@pytest.mark.parametrize("edges", ["all", "input", "output"])
@pytest.mark.parametrize("order", [fsla.ReadFirst, fsla.WriteFirst])
def test_retained_pullback_uses_only_requested_edges(monkeypatch, segments, edges, order):
    torch.manual_seed(73)
    write = fsla.RoutingTerm((fsla.entmax(2), fsla.softmax()))
    read = fsla.RoutingTerm((fsla.tied(), fsla.softmax()))
    routing = fsla.Routing((5, 7), write, (read, read), bias=True)
    window = window_of()
    choice = fsla.TrainingStrategy(fsla.HeadFirst, fsla.TokenFirst, order, max_tokens=window)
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
        visits = 0
        for name, pointers in calls:
            if name == "readout_backward":
                dy, dn, dd, r = pointers
                assert (r is not None) == (segments == 1 or visits >= segments)
                visits += 1
            elif name == "intra_backward":
                assert pointers == (dy, r, dd)
            elif name in (first, second):
                assert pointers == (dn, dd)
        if edges == "all":
            assert not layer.v_proj.weight.grad.view(3, 8, 16)[:, 5:].any()
        if edges != "input":
            assert not layer.o_proj.weight.grad.view(16, 3, 8)[:, :, 5:].any()


@pytest.mark.parametrize("forward", [fsla.HeadFirst, fsla.TokenFirst])
@pytest.mark.parametrize("traversal", [fsla.HeadFirst, fsla.TokenFirst])
@pytest.mark.parametrize("scan", [fsla.ReadFirst, fsla.WriteFirst])
def test_training_peak_covers_requested_bytes_and_unique_workspace_storage(monkeypatch, forward, traversal, scan):
    """Warm first. Measure actual allocations for a partial last range and short writer block."""
    window = window_of()
    choice = fsla.TrainingStrategy(forward, traversal, scan, max_heads=2, max_tokens=window)
    term = fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax()))
    tied = fsla.RoutingTerm((fsla.tied(), fsla.softmax()))
    routing = fsla.Routing((16, 16), term, (tied, term), bias=True)
    layer = fsla.FSLA(routing, hidden_size=64, num_heads=3, d_v=29, execution=lambda _: choice).cuda().train()
    x = torch.randn(1, window + 17, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    inputs = (x, *layer.parameters())

    def run():
        y, _ = layer(x)
        return y, torch.autograd.grad(y, inputs, dy, retain_graph=True)

    with _observe_execution() as observed:
        run()
    (context, strategy, shape), = observed
    assert strategy == choice and shape.steps == 2 and shape.block_heads == 2
    budget = fsla.working_memory_bytes(context, choice)
    allocate = backward.Workspace.allocate
    samples = []

    def watch(spec, device):
        storage = allocate(spec, device)
        spec.check(storage, device)
        assert storage.untyped_storage().nbytes() == spec.reserved
        samples.append(torch.cuda.memory_stats(device)["requested_bytes.all.current"])
        return storage

    monkeypatch.setattr(backward.Workspace, "allocate", watch)
    torch.cuda.synchronize(x.device)
    baseline = torch.cuda.memory_stats(x.device)["requested_bytes.all.current"]
    torch.cuda.reset_peak_memory_stats(x.device)
    y, grads = run()
    peak = torch.cuda.memory_stats(x.device)["requested_bytes.all.peak"] - baseline
    unique = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in (y, *grads)}
    assert samples and max(samples) - baseline <= peak
    assert sum(unique.values()) <= peak <= budget, (peak, budget)


def test_gain_free_training_differentiates_every_trainable_parameter():
    term = fsla.RoutingTerm((fsla.softmax(), fsla.softmax()), gain=False)
    layer = fsla.FSLA(fsla.Routing((16, 16), term, (term,)), hidden_size=64, num_heads=2, d_v=32).cuda()
    x = torch.randn(2, 65, 64, device="cuda", dtype=torch.bfloat16)
    y, _ = layer(x)
    gradients = torch.autograd.grad(y, tuple(layer.parameters()), torch.randn_like(y))
    assert all(g.numel() and torch.isfinite(g).all() for g in gradients)


def test_output_weight_pullback_fits_budget_with_a_batch_pitched_cotangent():
    term = fsla.RoutingTerm((fsla.softmax(),))
    layer = fsla.FSLA(fsla.Routing((16,), term, (term,)), hidden_size=2048, num_heads=1, d_v=8).cuda()
    layer.requires_grad_(False)
    weight = layer.o_proj.weight.requires_grad_()
    x = torch.randn(2, 64, 2048, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(2, 65, 2048, device="cuda", dtype=torch.bfloat16)[:, :64]

    def run(gradient):
        y, _ = layer(x)
        return y, torch.autograd.grad(y, weight, gradient)[0]

    with _observe_execution() as observed:
        _, expected = run(dy.contiguous())
    (context, strategy, _), = observed
    budget = fsla.working_memory_bytes(context, strategy)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_stats()["requested_bytes.all.current"]
    torch.cuda.reset_peak_memory_stats()
    y, actual = run(dy)
    assert torch.cuda.memory_stats()["requested_bytes.all.peak"] - baseline <= budget
    assert y.shape == x.shape and torch.equal(actual, expected)


def test_long_segmented_input_gradient_peak():
    """Compare live tensor peaks for the selected traversal and its full FP32 input-gradient alternative."""
    from dataclasses import replace

    spec = by_name("layer-alt-entmax2-16x16x16x16-T1048576-w2048-h4-g2-s7401")
    call = fixture(build(spec))
    layer = call.layer
    targets = tuple(call.targets().values())

    def step():
        y = call.forward()
        return y, torch.autograd.grad(y, targets, call.dy, retain_graph=True)

    with _observe_execution() as observed:
        step()
    (context, strategy, shape), = observed
    assert strategy.backward is fsla.TokenFirst and shape.steps > 1

    def peak(choice):
        layer.execution = lambda _: choice
        budget = fsla.working_memory_bytes(context, choice)
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()["requested_bytes.all.current"]
        torch.cuda.reset_peak_memory_stats()
        y, gradients = step()
        torch.cuda.synchronize()
        measured = torch.cuda.memory_stats()["requested_bytes.all.peak"] - before
        assert measured <= budget, (choice, measured, budget)
        assert gradients[0].shape == y.shape and gradients[0].dtype == torch.bfloat16
        return measured

    segmented = peak(strategy)
    full = peak(replace(strategy, backward=fsla.HeadFirst, memory_budget_bytes=None))
    assert segmented < full, (segmented, full)
