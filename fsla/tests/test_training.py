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


def test_shape_admission_visits_tail_before_production(monkeypatch):
    layer = _layer()
    x = torch.ones(1, 65, 16, dtype=torch.bfloat16)
    context = replace(context_of(layer, x, stateful=False, output="full"), window=64)
    layer.execution = lambda _: fsla.TrainingStrategy(fsla.HeadFirst(max_heads=2, max_tokens=64), fsla.ReadFirst())
    monkeypatch.setattr(training, "device_index", lambda _: 0)
    monkeypatch.setattr(backward, "device_index", lambda _: 0)
    for module, names in ((training, ("prefill_descriptor", "_prefill_descriptor")),
                          (backward, ("attention_descriptor", "projection_descriptor"))):
        for name in names:
            monkeypatch.setattr(module, name, lambda *args, **kwargs: SimpleNamespace(words=()))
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
