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
from fsla.ops.workspace import Requirement, Workspace, together
from hardware import registry


def _requirements(readout=0, read=0, write=0, intra=0, producer=0):
    def fixed(n):
        return Requirement(Workspace(n, 1))

    return backward.BackwardWorkspace(fixed(readout), (fixed(0), fixed(read)), (fixed(0), fixed(write)),
                                      fixed(intra), fixed(producer))


def _layer():
    write = fsla.RoutingTerm((fsla.entmax(2), fsla.softmax()))
    read = fsla.RoutingTerm((fsla.tied(), fsla.softmax()))
    return fsla.FSLA(fsla.Routing((5, 7), write, (read, read), bias=True), hidden_size=16, num_heads=3, d_v=5)


def test_attention_backward_is_served_at_every_depth():
    tool = Path(__file__).resolve().parents[2] / "csrc/fsla/plan_tool"
    device = ",".join(f"{k}={v}" for k, v in registry.device_point().items())
    contexts = registry.contexts("prefill_backward")
    assert len(contexts) == 4 and not registry.owed("prefill_backward")
    for ctx in contexts:
        facts = {k: ctx.facts[k][0] for k in registry.kernel_schema("prefill_backward")}
        for width in range(8, 129, 8):
            facts["d_v"] = width
            call = ",".join(f"{k}={v}" for k, v in facts.items())
            run = subprocess.run([str(tool), "--kernel", "prefill_backward", "--device", device,
                                  "--call", call],
                                 text=True, capture_output=True, timeout=30)
            assert run.returncode == 0, run.stderr


@pytest.mark.cuda
@pytest.mark.parametrize("length", [1, 65, 4160])
def test_training_serves_both_backward_families(length):
    layer = _layer().cuda()
    x = torch.randn(1, length, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    assert backward.projection_descriptor(x, layer.routing, layer._weights(x), 1).words
    output, _ = layer(x)
    output.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    with pytest.raises(BackwardNotImplemented, match="continuation"):
        layer(x, fsla.LayerContinuation(layer.new_state(1, x.device)))


def test_shape_admission_visits_tail_before_production(monkeypatch):
    layer = _layer()
    x = torch.ones(1, 65, 16, dtype=torch.bfloat16)
    context = replace(context_of(layer, x, stateful=False, output="full"), window=64)
    layer.execution = lambda _: fsla.TrainingStrategy(fsla.HeadFirst, fsla.TokenFirst, fsla.ReadFirst,
                                                    max_heads=2, max_tokens=64)
    monkeypatch.setattr(training, "device_index", lambda _: 0)
    for name in ("prefill_descriptor", "_prefill_descriptor"):
        monkeypatch.setattr(training, name, lambda *args, **kwargs: SimpleNamespace(words=()))
    seen = set()

    def check(context, batch, heads, logical, split):
        assert split and context.training.edges
        seen.add((heads, logical))
        if len(seen) == 4:
            raise KernelNotBuilt("last shape")
        return _requirements()

    monkeypatch.setattr(memory, "step_bytes", lambda *_: (128, 65536))
    monkeypatch.setattr(memory, "_workspace", check)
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
    monkeypatch.setattr(memory, "_workspace", lambda *_: _requirements())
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
    cheapest = fsla.TrainingStrategy(fsla.HeadFirst, fsla.HeadFirst, fsla.WriteFirst, max_tokens=64)
    forward, ascending, descending = memory.training_bytes(c, cheapest, shape)
    assert forward < descending < ascending
    assert memory.working_memory_bytes(c, cheapest) == descending
    assert memory.working_memory_bytes(c, replace(cheapest, scan=fsla.ReadFirst)) == ascending
    assert fsla.minimize_working_memory()(c) == replace(cheapest, memory_budget_bytes=descending)
    assert fsla.maximize_tokens_within_budget(descending)(c) == replace(cheapest, memory_budget_bytes=descending)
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

    def size(device, masked, widths, scan, words, allowance):
        assert allowance is None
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
        parts = sizes.readout, *sizes.read, *sizes.write, sizes.intra, sizes.producer
        assert [p.minimum.reserved for p in parts] == [0, 26, 104, 26, 118, 130, 1031]
        assert backward.workspace_for(*args) == sizes
    finally:
        backward.workspace_for.cache_clear()
    assert len(calls) == 7
    assert [x for name, x in calls if name == "plan"] == [([1, 1], [5, 7], side, [112], None) for side in ("read", "write")]
    assert dict(calls)["projection"] == (*produce._routing(layout), [113], None)
    assert sizes.producer.within(8192).reserved == 1031
    assert calls[-1] == ("projection", (*produce._routing(layout), [113], 8192))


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
        return _requirements(*(2**24 if hot and name == phase else 0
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


def test_simultaneous_allocations_reserve_later_minima_and_reject_overcommit():
    calls = []

    def planner(limit):
        calls.append(limit)
        return Workspace(5, 8)

    def scan(limit):
        calls.append(limit)
        return Workspace(limit - 3, 4)

    requirements = (Requirement(Workspace(1, 8), planner), Requirement(Workspace(5, 4), scan))
    with pytest.raises(ValueError, match="simultaneous"):
        together(15, *requirements)
    assert together(16, *requirements) == (Workspace(1, 8), Workspace(5, 4))
    assert not calls
    assert together(40, *requirements) == (Workspace(5, 8), Workspace(25, 4))
    assert calls == [32, 28]
    assert Requirement(Workspace(17, 16)).within(1024).reserved == 32
    for invalid in (Workspace(8, 1), Workspace(12, 16)):
        with pytest.raises(ValueError, match="outside declared bounds"):
            Requirement(Workspace(9, 1), lambda _, spec=invalid: spec).within(20)


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("tokens", [1, 64, 65, 128, 193])
def test_selected_per_visit_allowances_include_live_planes_and_both_scan_buffers(monkeypatch, first, tokens):
    from fsla.execution.geometry import _shape

    x = torch.empty(1, tokens, 16, dtype=torch.bfloat16)
    c = replace(context_of(_layer(), x, stateful=False, output="full"), window=64)
    shape = _shape(c, fsla.HeadFirst(max_tokens=64, max_heads=2))
    phase = Requirement(Workspace(0, 1), lambda limit: Workspace(limit, 1))
    planner = Requirement(Workspace(9, 8))
    pair = planner, phase
    requests = backward.BackwardWorkspace(phase, pair, pair, phase, phase)
    monkeypatch.setattr(memory, "_workspace", lambda *_: requests)
    budget = 2**22
    visits = {}
    assert memory._scan_peak(c, shape, first, budget=budget, visits=visits) == budget
    assert len(visits) == 4 * shape.steps
    for heads in (1, 2):
        read = heads * 64 * 4 * 64
        write = heads * 64 * 4 * 40
        seed = heads * 64 * 4 * 9
        dy = heads * 64 * 2 * 8
        row = heads * 64 * 4
        kept = 0
        for opening, ascending in ((True, first), (False, not first)):
            state = heads * (c.state_bytes_per_head if ascending else 4 * 256 * 9) if shape.steps > 1 else 0
            starts = range(0, tokens, 64)
            for start in starts if ascending else reversed(starts):
                v = visits[1, heads, start, opening]
                finish = shape.steps == 1 or not opening
                if opening or shape.steps > 1:
                    assert v.readout.reserved == budget - state - kept - seed - dy - (row if finish else 0)
                else:
                    assert v.readout is None
                live = state + kept + (read if ascending else write)
                assert v.scan[0].reserved == 16
                assert sum(s.reserved for s in v.scan) == budget - live - seed - (dy + row if finish else 0)
                if opening:
                    assert v.intra is None and v.producer is None
                    kept += read if ascending else write
                else:
                    assert v.intra.reserved == budget - live - dy - 2 * row
                    assert v.producer.reserved == budget - live
                    kept -= write if ascending else read
        assert kept == 0


def test_selector_prices_minima_then_uses_only_selected_budget(monkeypatch):
    from fsla.execution.context import TrainingStorage
    from fsla.execution.geometry import _shape

    layer = _layer()
    x = torch.empty(1, 129, 16, dtype=torch.bfloat16)
    c = replace(context_of(layer, x, stateful=False, output="full"), window=64,
                training=TrainingStorage(layer.routing.layout(), 1, 0, 0, 0))
    calls = []

    def choose(limit):
        calls.append(limit)
        return Workspace(limit - 7, 8)

    adaptive = replace(_requirements(), producer=Requirement(Workspace(1, 8), choose))
    monkeypatch.setattr(memory, "_workspace", lambda *_: adaptive)
    monkeypatch.setattr(memory, "step_bytes", lambda context, length: (128, 1024 * context.write_heads * length))
    minimum = fsla.minimize_working_memory(min_tokens=64, min_heads=2)(c)
    shape = _shape(c, minimum)
    assert not calls
    f, r, w = memory.training_bytes(c, minimum, shape)
    floor = max(f, min(r, w))
    assert minimum.memory_budget_bytes == floor
    assert memory.working_memory_bytes(c, minimum) == floor
    assert calls and max(calls) < floor
    calls.clear()
    with pytest.raises(fsla.InfeasibleStrategy):
        memory.working_memory_bytes(c, replace(minimum, memory_budget_bytes=floor - 1))
    assert not calls
    budget = 2**25
    explicit = fsla.maximize_tokens_within_budget(budget)(c)
    assert explicit.memory_budget_bytes == budget and not calls
    peak, visits = memory.training_schedule(c, explicit, _shape(c, explicit))
    assert peak == budget and len(calls) == 1
    assert visits[1, 3, 0, False].producer.reserved == calls[0]
    monkeypatch.setattr(memory, "_workspace", lambda *_: _requirements(producer=8))
    assert memory.working_memory_bytes(c, explicit) < budget


def test_producer_can_use_released_seed_storage_without_increasing_the_peak(monkeypatch):
    """65,536 tokens, four writers, four terms and 64 channels. Use a synthetic workspace query only."""
    from fsla.execution.geometry import _shape

    x = torch.empty(1, 65536, 16, dtype=torch.bfloat16)
    c = replace(context_of(_layer(), x, stateful=False, output="full"), write_heads=4, read_terms=4,
                widths=(16, 16, 16, 16), value_width=64, window=4096)
    shape = _shape(c, fsla.HeadFirst())
    limits = []
    mib = 2**20

    def choose(limit):
        limits.append(limit)
        return Workspace(82 * mib, 128)

    request = Requirement(Workspace(64 * 1312 * 2, 128), choose)
    monkeypatch.setattr(memory, "_workspace", lambda *_: replace(_requirements(), producer=request))
    minimum = memory._scan_peak(c, shape, True)
    assert not limits
    visits = {}
    actual = memory._scan_peak(c, shape, True, budget=minimum, visits=visits)
    assert limits == [98 * mib]
    assert visits[1, 4, 0, False].producer.reserved == 82 * mib + 127
    assert actual == minimum


def test_selected_carry_buffers_are_fresh_and_not_repriced(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("replay must not replan the selected scratch")

    monkeypatch.setattr(backward, "_workspace", unexpected)
    made = SimpleNamespace(values=torch.empty(1))
    allocation = Workspace(27, 512), Workspace(129, 128)
    first, second = [backward._scan_buffers(made, None, "write", False, (), 64, allocation) for _ in range(2)]
    assert len({buf.untyped_storage().data_ptr() for buf in (*first, *second)}) == 4
    for buffers in (first, second):
        for spec, buf in zip(allocation, buffers, strict=True):
            spec.check(buf, made.values.device)
            assert buf.untyped_storage().nbytes() == spec.reserved


def test_output_weight_only_budget_reserves_strided_cotangent_pack(monkeypatch):
    from fsla.execution.context import TrainingStorage

    term = fsla.RoutingTerm((fsla.softmax(),))
    layer = fsla.FSLA(fsla.Routing((16,), term, (term,)), hidden_size=2048, num_heads=1, d_v=8)
    x = torch.empty(2, 64, 2048, dtype=torch.bfloat16)
    weight = layer.o_proj.weight
    c = replace(context_of(layer, x, stateful=False, output="full"), window=64,
                training=TrainingStorage(layer.routing.layout(), 0, 0, 0, weight.nbytes))
    monkeypatch.setattr(memory, "step_bytes", lambda *_: (256, 8192))
    choice = fsla.TrainingStrategy(fsla.HeadFirst, fsla.HeadFirst, fsla.ReadFirst)
    peak = 2 * 64 * 8 * 2 + 2 * x.nbytes + weight.nbytes
    assert fsla.working_memory_bytes(c, choice) == peak
    assert fsla.minimize_working_memory(min_tokens=64, min_heads=1)(c).memory_budget_bytes == peak
    with pytest.raises(fsla.InfeasibleStrategy):
        fsla.working_memory_bytes(c, replace(choice, memory_budget_bytes=peak - 1))


def test_training_search_reduces_the_block_only_for_native_geometry_refusals(monkeypatch):
    from fsla.execution.context import TrainingStorage

    layer = _layer()
    x = torch.empty(1, 64, 16, dtype=torch.bfloat16)
    c = replace(context_of(layer, x, stateful=False, output="full"), device=torch.device("cuda:0"), window=64,
                training=TrainingStorage(layer.routing.layout(), 1, 0, 0, 0))
    monkeypatch.setattr(memory, "step_bytes", lambda *_: (128, 65536))
    desc = SimpleNamespace(device=0, words=())
    native = SimpleNamespace(produce_prefill_backward_bytes=lambda *_: [])
    monkeypatch.setattr(backward, "extension", lambda: native)

    def query(layout, masked, batch, heads, *args):
        if heads == c.write_heads:
            backward._workspace("produce_prefill_backward", desc)
        return _requirements()

    monkeypatch.setattr(backward, "workspace_for", query)
    choose = fsla.maximize_tokens_within_budget(2**25)
    assert choose(c).max_heads == c.write_heads - 1
    with pytest.raises(fsla.InfeasibleStrategy):
        fsla.maximize_tokens_within_budget(2**25, min_heads=c.write_heads)(c)

    def unsupported(*args):
        raise KernelNotBuilt("missing implementation")

    native.produce_prefill_backward_bytes = unsupported
    with pytest.raises(KernelNotBuilt):
        choose(c)


@pytest.mark.parametrize("batch,heads,limit", [(2, 5, 2), (3, 2, 4)])
@pytest.mark.parametrize("scan", [fsla.ReadFirst, fsla.WriteFirst])
def test_token_first_accounts_for_all_pending_blocks_and_one_local_input_gradient(monkeypatch, batch, heads, limit, scan):
    from fsla.execution.context import TrainingStorage
    from fsla.execution.geometry import _shape

    layer = _layer()
    x = torch.empty(batch, 145, 16, dtype=torch.bfloat16)
    c = replace(context_of(layer, x, stateful=False, output="full"), window=64, write_heads=heads,
                training=TrainingStorage(layer.routing.layout(), 1, 0, 0, 0))
    choice = fsla.TrainingStrategy(fsla.HeadFirst, fsla.TokenFirst, scan, max_tokens=64, max_heads=limit)
    shape = _shape(c, choice)
    blocks = shape.blocks(batch, heads)
    monkeypatch.setattr(memory, "_workspace", lambda *_: _requirements(producer=2**22))
    retained = 0
    expected = 0
    dr, dw = 4 * sum(c.widths) * c.read_terms, 4 * (sum(c.widths) + c.value_width)
    for opening, ascending in ((True, scan is fsla.ReadFirst), (False, scan is fsla.WriteFirst)):
        boundary = batch * heads * (c.state_bytes_per_head if ascending else 4 * 256 * (c.value_width + 1))
        ranges = shape.bounds(c.length)
        for lo, hi in ranges if ascending else reversed(ranges):
            for block in blocks:
                rows = (block.batch[1] - block.batch[0]) * (block.heads[1] - block.heads[0]) * 64
                retained += rows * (dr if ascending else dw)
                if not opening:
                    dx = x.nbytes + 4 * batch * (hi - lo) * x.shape[2]
                    expected = max(expected, boundary + retained + dx + 2**22)
                    retained -= rows * (dr + dw)
    assert retained == 0
    read_first = scan is fsla.ReadFirst
    assert memory._scan_peak(c, shape, read_first, token_first=True) == expected
    assert memory._scan_peak(c, shape, read_first, token_first=True, visits={}, budget=expected) == expected


def test_training_selector_optimizes_all_three_axes_under_shared_bounds(monkeypatch):
    from fsla.execution.context import TrainingStorage

    layer = _layer()
    x = torch.empty(1, 257, 2048, dtype=torch.bfloat16)
    c = replace(context_of(layer, x, stateful=False, output="projected"), window=64, hidden_width=2048,
                training=TrainingStorage(layer.routing.layout(), 1, 0, 0, 0))
    monkeypatch.setattr(memory, "_workspace", lambda *_: _requirements())
    monkeypatch.setattr(memory, "step_bytes", lambda context, length: (128, 1024 * context.write_heads * length))
    candidates = []
    for span in (64, 128, 192, 256, 257):
        for heads in (2, 3):
            for forward in (fsla.HeadFirst, fsla.TokenFirst):
                for reverse in (fsla.HeadFirst, fsla.TokenFirst):
                    for scan in (fsla.ReadFirst, fsla.WriteFirst):
                        choice = fsla.TrainingStrategy(forward, reverse, scan, max_tokens=span, max_heads=heads)
                        candidates.append((fsla.working_memory_bytes(c, choice), span, heads))
    minimum = min(cost for cost, _, _ in candidates)
    selected = fsla.minimize_working_memory(min_heads=2, min_tokens=64)(c)
    assert selected.forward is fsla.HeadFirst and selected.backward is fsla.TokenFirst
    assert selected.memory_budget_bytes == fsla.working_memory_bytes(c, selected) == minimum
    for budget in {minimum, max(cost for cost, _, _ in candidates), minimum + 2**19}:
        fit = fsla.maximize_tokens_within_budget(budget, min_heads=2, min_tokens=64)(c)
        assert (fit.max_tokens or c.length, fit.max_heads or 3) == max(
            (span, n) for cost, span, n in candidates if cost <= budget)
        assert fsla.working_memory_bytes(c, fit) <= budget
    with pytest.raises(fsla.InfeasibleStrategy):
        fsla.maximize_tokens_within_budget(minimum - 1, min_heads=2, min_tokens=64)(c)
    with pytest.raises(fsla.InfeasibleStrategy):
        fsla.working_memory_bytes(c, replace(selected, memory_budget_bytes=minimum - 1))
