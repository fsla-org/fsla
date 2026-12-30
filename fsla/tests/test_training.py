# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Autograd ownership, segmented replay and admission before any operation with side effects."""
from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import fsla
from fsla.execution import training
from fsla.execution.context import context_of
from fsla.ops import backward, produce
from fsla.ops._ext import KernelNotBuilt
from fsla.ops.validation import BackwardNotImplemented
from hardware import registry


def _layer():
    write = fsla.RoutingTerm((fsla.entmax(2), fsla.softmax()))
    read = fsla.RoutingTerm((fsla.tied(), fsla.softmax()))
    return fsla.FSLA(fsla.Routing((5, 7), write, (read, read), bias=True), hidden_size=16, num_heads=3, d_v=5)


@pytest.mark.parametrize("family", ["prefill_backward", "produce_prefill_backward"])
def test_native_backward_descriptors_withhold_every_unimplemented_entry(family):
    tool = Path(__file__).resolve().parents[2] / "csrc/fsla/plan_tool"
    device = ",".join(f"{k}={v}" for k, v in registry.device_point().items())
    assert not registry.contexts(family)
    owed = registry.owed(family)
    assert len(owed) == 4
    for ctx, kernels in owed:
        facts = {k: ctx.facts[k][0] for k in registry.kernel_schema(family)}
        call = ",".join(f"{k}={v}" for k, v in facts.items())
        for serving in ("", *kernels):
            run = subprocess.run([str(tool), "--kernel", family, "--device", device, "--call", call, "--serving", serving],
                                 text=True, capture_output=True, timeout=30)
            assert run.returncode and "OWED" in run.stderr and all(k in run.stderr for k in kernels), run.stderr


@pytest.mark.cuda
@pytest.mark.parametrize("length", [1, 65, 4160])
def test_training_rejects_owed_descriptors_before_forward(monkeypatch, length):
    layer = _layer().cuda()
    x = torch.randn(1, length, 16, device="cuda", dtype=torch.bfloat16)
    monkeypatch.setattr(training, "launch_prefill", lambda *a, **kw: pytest.fail("producer reached"))
    with pytest.raises(KernelNotBuilt, match="carry_backward_read"):
        layer(x)
    with pytest.raises(KernelNotBuilt, match="produce_prefill_backward"):
        backward.projection_descriptor(x, layer.routing, layer._weights(x), 1)
    with pytest.raises(BackwardNotImplemented, match="continuation"):
        layer(x, fsla.LayerContinuation(layer.new_state(1, x.device)))


def _host(monkeypatch, layer, x, strategy):
    """Only test kernels supply stand-ins. Exercise actual storage, scheduling and autograd."""
    context = replace(context_of(layer, x, stateful=False, output="full"), window=64)
    layer.execution = lambda _: strategy
    monkeypatch.setattr(training, "device_index", lambda _: 0)
    monkeypatch.setattr(backward, "device_index", lambda _: 0)
    for module, names in ((training, ("prefill_descriptor", "_prefill_descriptor")),
                          (backward, ("attention_descriptor", "projection_descriptor"))):
        for name in names:
            monkeypatch.setattr(module, name, lambda *args, **kwargs: SimpleNamespace(words=()))
    return context


def test_shape_admission_visits_tail_before_production(monkeypatch):
    layer = _layer()
    x = torch.ones(1, 65, 16, dtype=torch.bfloat16)
    choice = fsla.TrainingStrategy(fsla.HeadFirst(max_heads=2, max_tokens=64), fsla.ReadFirst())
    context = _host(monkeypatch, layer, x, choice)
    seen = set()

    def check(widths, batch, heads, terms, channels, logical, split, order, device):
        seen.add((heads, logical))
        if len(seen) == 4:
            raise KernelNotBuilt("last shape")

    monkeypatch.setattr(backward, "attention_descriptor", check)
    monkeypatch.setattr(training, "launch_prefill", lambda *a, **kw: pytest.fail("producer reached"))
    with pytest.raises(KernelNotBuilt, match="last shape"):
        training.train_prefill(layer, context, x)
    assert seen == {(1, 64), (2, 64), (1, 1), (2, 1)}


@pytest.mark.parametrize("order", [fsla.HeadFirst, fsla.TokenFirst])
@pytest.mark.parametrize("read_first", [True, False])
@pytest.mark.parametrize("edges", ["all", "input", "output"])
def test_segment_ownership_and_gradients(monkeypatch, order, edges, read_first):
    """Route a tail seed across two boundaries, twice on a retained graph, including a short writer block."""
    layer = _layer().requires_grad_(edges == "all")
    layer.o_proj.weight.requires_grad_(edges != "input")
    x = torch.randn(2, 129, 16, dtype=torch.bfloat16, requires_grad=edges != "output")
    choice = fsla.TrainingStrategy(order(max_heads=2, max_tokens=64), fsla.ReadFirst() if read_first else fsla.WriteFirst())
    context = _host(monkeypatch, layer, x, choice)
    scans = []
    seen = []

    def forward(hidden, routing, weights, *, lo, whole_tiles):
        assert lo == (edges != "output") and whole_tiles and not torch.is_grad_enabled()
        routes, values, masks, density = produce.produce_prefill(hidden, routing, weights, whole_tiles=True)
        residuals = tuple(tuple(torch.zeros_like(b.data) for b in row) for row in (routes.read, routes.write))
        gains = values.new_ones((routes.batch, routes.write_heads, routing.gain_columns, routes.tokens), dtype=torch.float32)
        return produce.Produced(routes, values, masks, density, residuals, gains, gains[:, :, :0])

    def joint(made, state, order, out):
        assert state is not None
        seen.append(out.shape[1:3])
        out.fill_(1)
        shape = made.routes.batch, made.routes.write_heads, made.routes.tokens
        return torch.ones(*shape, 8), torch.ones(shape)

    def seed(num, den, dy, dn, dd, **kwargs):
        assert not dy[:, kwargs["logical_tokens"]:].any() and not dy[..., 5:].any()
        dn.zero_()
        dd.fill_(int(dy.any()))

    def read(made, dn, dd, dr, state, **kwargs):
        scans.append("read")
        assert made.masks.read[0][0] is made.masks.write[0]
        for plane in dr:
            plane.add_(2)

    def write(made, dn, dd, dw, dv, adjoint, **kwargs):
        scans.append("write")
        assert adjoint.shape[2:] == (256, 9)
        dv.add_(adjoint[0, 0, 0, 0])
        adjoint.add_(dd.max())

    def intra(made, dn, dd, dr, dw, dv, **kwargs):
        for plane in dr:
            plane.add_(1)
        dv.add_(dd.max())

    def projection(hidden, routing, weights, made, dr, dw, dv, dh, grads):
        assert all((p == 3).all() for p in dr)
        assert (dv[..., :5] == 1).all() and not dv[..., 5:].any()
        dh.add_(made.routes.write_heads)
        if edges == "all":
            grads.route_W.add_(1)
            grads.route_bias.add_(1)
            grads.gain_bias.add_(1)
            grads.v_W.view(-1, 8, 16)[:, :5].add_(1)
        else:
            assert grads.route_W is grads.route_bias is grads.gain_bias is grads.v_W is None

    monkeypatch.setattr(training, "launch_prefill", forward)
    monkeypatch.setattr(training, "training_forward", joint)
    for name, run in (("readout_backward", seed), ("carry_backward_read", read), ("carry_backward_write", write),
                      ("intra_backward", intra), ("produce_prefill_backward", projection)):
        monkeypatch.setattr(backward, "bind_" + name, _bind(run))
    y = training.train_prefill(layer, context, x)
    assert len(seen) == 12
    assert seen[1][1] == (2 if order is fsla.HeadFirst else 1)
    for keep in (True, False):
        scans.clear()
        layer.zero_grad(set_to_none=True)
        x.grad = None
        y[:, -1].float().sum().backward(retain_graph=keep)
        first, second = ("read", "write") if read_first else ("write", "read")
        assert scans == (([first] * 3 + [second] * 3) * 4 if edges != "output" else [])
        if edges != "output":
            assert torch.equal(x.grad, torch.full_like(x, 3))
        if edges == "all":
            assert (layer.route_W.grad == 6).all() and (layer.gain_bias.grad == 6).all()
            assert not layer.v_proj.weight.grad.view(-1, 8, 16)[:, 5:].any()
        if edges != "input":
            assert not layer.o_proj.weight.grad.view(16, -1, 8)[:, :, 5:].any()


def _bind(run):
    return lambda *args, **kwargs: lambda: run(*args, **kwargs)


def test_scan_peak_prices_boundaries_and_releases_each_completed_range(monkeypatch):
    """The smaller retained plane can have the larger peak when it overlaps the FP32 boundary."""
    from fsla.execution import memory
    from fsla.execution.context import TrainingStorage
    from fsla.execution.geometry import _shape

    layer = _layer()
    x = torch.empty(1, 192, 16, dtype=torch.bfloat16)
    base = context_of(layer, x, stateful=False, output="projected")
    c = replace(base, window=64, write_heads=1, read_terms=1, value_width=64, widths=(256, 256),
                state_bytes_per_head=13107200, aliased_mask_digits=0, training=TrainingStorage(0, 2, 0, 0, 0))
    strategy = fsla.HeadFirst(max_tokens=64)
    shape = _shape(c, strategy)
    # Three equal ranges. During the second traversal both gradient families overlap once.
    read = 4 * 64 * 512
    write = 4 * 64 * (512 + 64)
    seeds = 4 * 64 * 65
    reverse = 4 * 65536 * 65
    assert read < write
    assert memory._scan_peak(c, shape, True) == reverse + 3 * read + write + seeds
    assert memory._scan_peak(c, shape, False) == reverse + 3 * write + seeds

    def single_window_only(context, tokens):
        if tokens > 64:
            raise memory._StepTooLarge("test one fixed segment size")
        return 256, 64 * (2 * (512 + 2 * 4) + 2 * 64 + 2 * 4)

    monkeypatch.setattr(memory, "step_bytes", single_window_only)
    forward, ascending, descending = memory.training_bytes(c, strategy, shape)
    assert forward < descending < ascending
    cheapest = fsla.TrainingStrategy(strategy, fsla.WriteFirst())
    assert memory.working_memory_bytes(c, cheapest) == descending
    assert memory.working_memory_bytes(c, fsla.TrainingStrategy(strategy, fsla.ReadFirst())) == ascending
    assert fsla.minimize_working_memory()(c) == cheapest
    assert fsla.maximize_tokens_within_budget(descending)(c) == cheapest
    with pytest.raises(TypeError, match="TrainingStrategy"):
        memory.working_memory_bytes(c, strategy)
    assert memory.largest_fitting_tokens(c, descending, order=fsla.HeadFirst) == 64
    assert memory.largest_fitting_tokens(c, descending - 1, order=fsla.HeadFirst) is None
    whole = _shape(c, fsla.HeadFirst())
    assert memory._scan_peak(c, whole, True) == memory._scan_peak(c, whole, False)


@pytest.mark.parametrize("read_first", [False, True])
def test_standalone_prefill_shares_seeds_and_invokes_each_scan_once(monkeypatch, read_first):
    from fsla.ops import prefill_backward as op

    layer = _layer()
    x = torch.ones(1, 5, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        routes, values, masks, density = produce.produce_prefill(x, layer.routing, layer._weights(x), whole_tiles=True)
    made = produce.Produced(routes, values, masks, density, None, None, None)
    saved = op.SavedAttention(made, torch.ones(1, 3, 64, 8), torch.ones(1, 3, 64), (0, 1), 5, 5)
    seen = []
    monkeypatch.setattr(op, "device_index", lambda _: 0)
    monkeypatch.setattr(backward, "attention_descriptor", lambda *args: SimpleNamespace(words=(), device=0))

    def issue(name):
        def run(*args, **kwargs):
            seen.append(name)
            if name == "seed":
                args[3].fill_(7)
                args[4].fill_(11)
            else:
                assert (args[1] == 7).all() and (args[2] == 11).all()
        return _bind(run)

    monkeypatch.setattr(backward, "bind_readout_backward", issue("seed"))
    monkeypatch.setattr(backward, "bind_carry_backward_read", issue("read"))
    monkeypatch.setattr(backward, "bind_carry_backward_write", issue("write"))
    monkeypatch.setattr(backward, "bind_intra_backward", issue("intra"))
    with pytest.raises(ValueError, match="logical"):
        op.prefill_backward(saved, values[:, :4], read_first=read_first)
    dr, dw, dv = op.prefill_backward(saved, values[:, :5], read_first=read_first)
    assert seen == ["seed", *(("read", "write") if read_first else ("write", "read")), "intra"]
    assert len(dr) == len(dw) == 2 and dv.shape == values.shape


@pytest.mark.parametrize("consumer", ["read", "write"])
def test_isolated_plan_binds_logical_widths_and_matching_consumer(monkeypatch, consumer):
    layer = _layer()
    x = torch.ones(1, 5, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        routes, values, masks, density = produce.produce_prefill(x, layer.routing, layer._weights(x), whole_tiles=True)
    made = produce.Produced(routes, values, masks, density, None, None, None)
    calls = []

    def describe(*args):
        assert args[5:] == (5, False, (0, 1), 0, "carry_backward_plan")
        return SimpleNamespace(device=0, words=(42,))

    def size(device, masked, widths, scan, words):
        assert device == 0 and masked and (widths, scan, words) == ([5, 7], consumer, [42])
        return 128

    native = SimpleNamespace(carry_backward_plan_bytes=size, carry_backward_plan=lambda *args: calls.append(args))
    monkeypatch.setattr(backward, "device_index", lambda _: 0)
    monkeypatch.setattr(backward, "attention_descriptor", describe)
    monkeypatch.setattr(backward, "extension", lambda: native)
    workspace = backward.plan_workspace(made, order=(0, 1), logical_tokens=5, consumer=consumer)
    launch = backward.bind_carry_backward_plan(made, workspace, order=(0, 1), logical_tokens=5,
                                               consumer=consumer)
    assert not calls and workspace.numel() == 128
    launch()
    (args,) = calls
    assert args[0] is workspace and args[1] is density and args[-3:] == ([5, 7], consumer, [42])
