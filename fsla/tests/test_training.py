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
from fsla.execution import memory, training
from fsla.execution.context import context_of
from fsla.ops import backward, produce
from fsla.ops._ext import KernelNotBuilt
from fsla.ops.prefill_backward import SavedAttention, _seeds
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


def test_readout_backward_is_served_independently_at_every_depth():
    tool = Path(__file__).resolve().parents[2] / "csrc/fsla/plan_tool"
    device = ",".join(f"{k}={v}" for k, v in registry.device_point().items())
    for ctx, kernels in registry.owed("prefill_backward"):
        assert "readout_backward" not in kernels
        facts = {k: ctx.facts[k][0] for k in registry.kernel_schema("prefill_backward")}
        for width in range(8, 129, 8):
            facts["d_v"] = width
            call = ",".join(f"{k}={v}" for k, v in facts.items())
            run = subprocess.run([str(tool), "--kernel", "prefill_backward", "--device", device,
                                  "--call", call, "--serving", "readout_backward"],
                                 text=True, capture_output=True, timeout=30)
            assert run.returncode == 0, run.stderr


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
    for name in ("prefill_descriptor", "_prefill_descriptor"):
        monkeypatch.setattr(training, name, lambda *args, **kwargs: SimpleNamespace(words=()))
    seen = set()

    def check(context, batch, heads, logical, split):
        assert split and context.training.edges
        seen.add((heads, logical))
        if len(seen) == 4:
            raise KernelNotBuilt("last shape")

    monkeypatch.setattr(training, "_workspace", check)
    monkeypatch.setattr(training, "launch_prefill", lambda *a, **kw: pytest.fail("producer reached"))
    with pytest.raises(KernelNotBuilt, match="last shape"):
        training.train_prefill(layer, context, x)
    assert seen == {(1, 64), (2, 64), (1, 1), (2, 1)}


def test_scan_peak_prices_boundaries_and_releases_each_completed_range(monkeypatch):
    """The smaller retained plane can have the larger peak when it overlaps the FP32 boundary."""
    from fsla.execution.context import TrainingStorage
    from fsla.execution.geometry import _shape

    layer = _layer()
    x = torch.empty(1, 192, 16, dtype=torch.bfloat16)
    base = context_of(layer, x, stateful=False, output="projected")
    c = replace(base, window=64, write_heads=1, read_terms=1, value_width=64, widths=(256, 256),
                state_bytes_per_head=13107200, aliased_mask_digits=0,
                training=TrainingStorage(layer.routing.layout(), 2, 0, 0, 0))
    monkeypatch.setattr(memory, "_workspace", lambda *_: backward.BackwardWorkspace(0, 0, 0, 0, 0))
    strategy = fsla.HeadFirst(max_tokens=64)
    shape = _shape(c, strategy)
    # Three equal ranges. During the second traversal both gradient families overlap once.
    read = 4 * 64 * 512
    write = 4 * 64 * (512 + 64)
    seeds = 4 * 64 * 65
    reverse = 4 * 65536 * 65
    assert read < write
    assert memory._scan_peak(c, shape, True) == reverse + 3 * read + write + seeds + 64 * (2 * 64 + 4)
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
        return [128, 64]

    native = SimpleNamespace(carry_backward_plan_bytes=size, carry_backward_plan=lambda *args: calls.append(args))
    monkeypatch.setattr(backward, "device_index", lambda _: 0)
    monkeypatch.setattr(backward, "attention_descriptor", describe)
    monkeypatch.setattr(backward, "extension", lambda: native)
    workspace = backward.plan_workspace(made, order=(0, 1), logical_tokens=5, consumer=consumer)
    launch = backward.bind_carry_backward_plan(made, workspace, order=(0, 1), logical_tokens=5,
                                               consumer=consumer)
    assert not calls and workspace.numel() == 128 and workspace.data_ptr() % 64 == 0
    launch()
    (args,) = calls
    assert args[0] is workspace and args[1] is density and args[-3:] == ([5, 7], consumer, [42])


def test_workspace_size_and_alignment_are_charged_at_allocation():
    for size, alignment in [(0, 256), (5, 1), (257, 512), (1024, 128)]:
        spec = backward.Workspace(size, alignment)
        tensor = spec.allocate("cpu")
        spec.check(tensor, torch.device("cpu"))
        assert tensor.untyped_storage().nbytes() == spec.reserved
        assert spec.reserved == (size + alignment - 1 if size else 0)
    with pytest.raises(ValueError, match="alignment"):
        backward.Workspace(4, 16).check(torch.empty(5, dtype=torch.uint8)[1:], torch.device("cpu"))
    for invalid in [(-1, 1), (1, 0), (8, 3), (2**63 - 1, 2)]:
        with pytest.raises(ValueError):
            backward.Workspace(*invalid)


def test_host_queries_need_only_descriptors_and_declarations(monkeypatch):
    layout = _layer().routing.layout()
    calls = []

    def describe(*args):
        assert args == ((16, 16), 2, 3, 2, 8, 65, True, layout.preferred_order, 0)
        return SimpleNamespace(words=(112,), device=0)

    def projection(device, facts):
        f = dict(facts)
        assert (device, f["logical_tokens"], f["tokens"], f["edges"], f["batch_terms"]) == (0, 65, 128, 17, 12)
        return SimpleNamespace(words=(113,), device=0)

    def query(name, size):
        def read(device, *args):
            assert device == 0
            calls.append((name, args))
            return size, 8
        return read

    native = SimpleNamespace(
        readout_backward_bytes=query("seed", 0), carry_backward_read_bytes=query("read", 97),
        carry_backward_write_bytes=query("write", 111), intra_backward_bytes=query("intra", 123),
        carry_backward_plan_bytes=query("plan", 19), produce_prefill_backward_bytes=query("projection", 1024))
    monkeypatch.setattr(backward, "extension", lambda: native)
    monkeypatch.setattr(backward, "attention_descriptor", describe)
    monkeypatch.setattr(backward, "_projection_descriptor", projection)
    args = layout, (1, 1), 2, 3, 16, 8, 65, True, 17, 0
    backward.workspace_for.cache_clear()
    try:
        sizes = backward.workspace_for(*args)
        assert sizes == backward.BackwardWorkspace(0, 26 + 104, 26 + 118, 130, 1031)
        assert backward.workspace_for(*args) == sizes
    finally:
        backward.workspace_for.cache_clear()
    assert len(calls) == 7
    assert [x for name, x in calls if name == "plan"] == [([1, 1], [5, 7], side, [112]) for side in ("read", "write")]
    assert dict(calls)["projection"] == (*produce._routing(layout), [113])


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("phase", ["readout", "read", "write", "intra", "producer"])
def test_scan_budget_includes_only_live_scratch_and_short_writer_and_token_tails(monkeypatch, phase, first):
    from fsla.execution.geometry import _shape

    layer = _layer()
    x = torch.empty(1, 129, 16, dtype=torch.bfloat16)
    c = replace(context_of(layer, x, stateful=False, output="full"), window=64)
    shape = _shape(c, fsla.HeadFirst(max_heads=2, max_tokens=64))
    visits = set()

    def size(context, batch, heads, length, segmented):
        assert context == c and batch == 1 and segmented
        visits.add((heads, length))
        hot = heads == length == 1
        return backward.BackwardWorkspace(*(2**24 if hot and name == phase else 0
                                            for name in ("readout", "read", "write", "intra", "producer")))

    monkeypatch.setattr(memory, "_workspace", size)
    actual = memory._scan_peak(c, shape, first)
    assert visits == {(2, 64), (2, 1), (1, 64), (1, 1)}
    read, write, seeds, packed = (64 * n for n in (4 * 64, 4 * 40, 4 * 9, 2 * 8))
    replay, adjoint = c.state_bytes_per_head, 4 * 256 * 9
    on_read = replay + (2 * read if first else write)
    on_write = adjoint + (3 * read if first else 0)
    completed = (on_write + write) if first else (on_read + read)
    row = 64 * 4
    local = packed + row
    expected = {"readout": max(on_read + (0 if first else row), on_write + (row if first else 0)) + seeds + packed,
                "read": on_read + seeds + read + (0 if first else local),
                "write": on_write + seeds + write + (local if first else 0),
                "intra": completed + local + row, "producer": completed}
    assert actual == 2**24 + expected[phase]


def test_hidden_gradient_allows_parent_pitch_and_refuses_overlapping_batches():
    x = torch.empty(2, 19, 16, dtype=torch.bfloat16)
    dx = torch.empty(2, 64, 16)
    backward._hidden_destination(x, dx[:, 1:20])
    for invalid in (dx[:1, :19].expand_as(x), dx[:, :38:2], x):
        with pytest.raises(ValueError, match="hidden gradient"):
            backward._hidden_destination(x, invalid)


@pytest.mark.parametrize("finish", [False, True])
@pytest.mark.parametrize("case", ["direct", "tokens", "channels", "strided", "unaligned"])
def test_readout_cotangent_storage(monkeypatch, case, finish):
    shape = (1, 64, 2, 8)
    values = torch.empty(shape, dtype=torch.bfloat16)
    channels = 5 if case == "channels" else 8
    length = 19 if case == "tokens" else 64
    dy = torch.ones_like(values)
    if case == "strided":
        dy = torch.ones((*shape[:-1], 16), dtype=values.dtype)[..., ::2]
    if case == "unaligned":
        dy = torch.ones(values.numel() + 1, dtype=values.dtype)[1:].view(shape)
    dy = dy[:, :length]
    saved = SavedAttention(SimpleNamespace(values=values), torch.empty(0), torch.empty(0),
                           (0,), channels, length)

    calls = []

    def inspect(num, den, packed, dn, dd, r, **kwargs):
        assert (r is not None) == finish
        if finish:
            assert r.shape == dd.shape and r.dtype == torch.float32 and r is not dd
        assert (packed.data_ptr() == dy.data_ptr()) == (case == "direct")
        assert packed.is_contiguous() and packed.data_ptr() % 16 == 0
        assert packed.shape == shape and packed[:, :length, :, :channels].eq(1).all()
        assert not packed[:, length:].any() and not packed[..., channels:].any()
        return lambda: calls.append((packed, dn, dd, r))

    monkeypatch.setattr(backward, "bind_readout_backward", inspect)
    seeds, local = _seeds(saved, dy, True, finish=finish)
    (packed, dn, dd, r), = calls
    assert seeds[0] is dn and seeds[1] is dd
    if finish:
        assert local[0] is packed and local[1] is r and local[2] is dd
    else:
        assert local is None
