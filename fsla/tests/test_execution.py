# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Check execution strategies, block and token plans, working storage and layer traversal.

Host tests use synthetic windows and the native workspace probe. Device tests use the prefill matcher's window.
See docs/specs/interface/execution.md.
"""
from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import fsla  # noqa: E402
from fsla.execution.context import context_of  # noqa: E402
from fsla.execution.geometry import HeadBlock, _plan, _shape, _StepShape  # noqa: E402
from fsla.execution.prefill import block_weights  # noqa: E402
from fsla.ops.produce import produce_prefill  # noqa: E402

TOOL = ROOT / "csrc" / "fsla" / "plan_tool"
W = 1024
_ON_A_CARD = pytest.mark.skipif(not torch.cuda.is_available(), reason="the library's planner reads the card")


def _planned(calls: list[tuple], window: int = W) -> list[_StepShape]:
    return [_plan(length, fsla.HeadFirst(most, tokens), batch, heads, window)
            for length, tokens, most, batch, heads in calls]


# --- the token axis -------------------------------------------------------------

CASES = [
    (300, None, 1, 300, 300),          # no limit: one step, a partial window
    (300, 500, 1, 300, 300),           # under the maximum, below a window: one logical step below a window
    (10_000, 4_000, 4, 3_072, 784),    # three whole windows a step, the last shorter
    (4_096, 1_024, 4, 1_024, 1_024),   # a window a step
    (4_096, 4_096, 1, 4_096, 4_096),   # exactly the maximum: one step
    (2_049, 2_048, 2, 2_048, 1),       # one token past: a last step of one token
]
REFUSED = [(10_000, 500), (800, 500), (1_025, 1_023)]


@pytest.mark.parametrize("length,maximum,steps,tokens,last", CASES)
def test_the_plan_is_the_largest_whole_windows_under_the_token_maximum(length, maximum, steps, tokens, last):
    (plan,) = _planned([(length, maximum, None, 2, 4)])
    assert (plan.steps, plan.tokens) == (steps, tokens)
    assert plan.bounds(length)[-1] == (length - last, length)
    assert plan.blocks(2, 4) == [HeadBlock(batch=(0, 2), heads=(0, 4))], "no head maximum: one block of every head"
    bounds = plan.bounds(length)
    assert len(bounds) == steps and bounds[0][0] == 0 and bounds[-1][1] == length
    assert all(a_end == b_start for (_, a_end), (b_start, _) in zip(bounds, bounds[1:], strict=False))
    assert all(start % W == 0 for start, _ in bounds), "every step starts on a window boundary"
    assert all(end - start <= (maximum or length) for start, end in bounds)


def test_a_sequence_that_must_be_split_under_a_maximum_below_one_window_has_no_plan_whatever_the_heads():
    calls = [(length, maximum, most, 2, 4) for length, maximum in REFUSED for most in (None, 1, 3)]
    for call in calls:
        with pytest.raises(fsla.InfeasibleStrategy, match="window"):
            _planned([call])


# --- the head axis --------------------------------------------------------------

HEAD_CASES = [
    # batch, heads, max_heads: the blocks' sequences and write heads
    (2, 4, None, [((0, 2), (0, 4))]),                                  # no limit: one block
    (2, 4, 8, [((0, 2), (0, 4))]),                                     # every write head fits: one block
    (3, 4, 9, [((0, 2), (0, 4)), ((2, 3), (0, 4))]),                   # whole sequences: two a block, the last the rest
    (3, 4, 4, [((0, 1), (0, 4)), ((1, 2), (0, 4)), ((2, 3), (0, 4))]),  # a sequence a block
    (2, 4, 3, [((0, 1), (0, 3)), ((0, 1), (3, 4)), ((1, 2), (0, 3)), ((1, 2), (3, 4))]),  # a range of one sequence's heads
    (1, 4, 1, [((0, 1), (h, h + 1)) for h in range(4)]),               # a write head a block
]


@pytest.mark.parametrize("batch,heads,most,blocks", HEAD_CASES)
def test_a_head_block_is_whole_sequences_or_a_range_of_one_sequences_write_heads(batch, heads, most, blocks):
    (plan,) = _planned([(300, None, most, batch, heads)])
    assert plan.steps == 1 and [(b.batch, b.heads) for b in plan.blocks(batch, heads)] == blocks


def test_every_plan_of_a_sweep_covers_each_write_head_once_in_contiguous_blocks_under_both_maxima():
    calls = [(length, tokens, most, batch, heads) for length in (1, 1_025, 5_000) for tokens in (None, 1_024, 3_000)
             for most in (None, 1, 2, 3, 5, 8, 13, 64) for batch in (1, 3) for heads in (1, 4, 6)]
    for (length, tokens, most, batch, heads), plan in zip(calls, _planned(calls), strict=True):
        covered = []
        for block in plan.blocks(batch, heads):
            (b0, b1), (h0, h1) = block.batch, block.heads
            assert b1 - b0 == 1 or (h0, h1) == (0, heads), "a block of several sequences holds all their write heads"
            assert (b1 - b0) * (h1 - h0) <= (most or batch * heads), "no block passes the head maximum"
            covered += [(b, h) for b in range(b0, b1) for h in range(h0, h1)]
        assert covered == [(b, h) for b in range(batch) for h in range(heads)], "each write head once, batch-major"
        if most is not None and most < batch * heads:
            whole = most // heads if most >= heads else 0
            assert (plan.block_sequences, plan.block_heads) == ((whole, heads) if whole else (1, most)), "the most a block"
        start, end = plan.bounds(length)[-1]
        assert end == length and 0 < end - start <= plan.tokens <= (tokens or length)


def test_selector_sees_one_context_and_returns_an_immutable_choice():
    layer = _host_layer()
    assert fsla.ForwardStrategy == fsla.HeadFirst | fsla.TokenFirst
    assert fsla.ScanOrder == type[fsla.ReadFirst] | type[fsla.WriteFirst]
    assert fsla.TraversalOrder == type[fsla.HeadFirst] | type[fsla.TokenFirst]
    assert fsla.ExecutionStrategy == fsla.ForwardStrategy | fsla.TrainingStrategy
    assert layer.execution is fsla.default_execution
    context = context_of(layer, torch.empty(2, 300, 32, dtype=torch.bfloat16), stateful=False, output="full")
    strategy = layer.execution(context)
    assert isinstance(strategy, fsla.ExecutionStrategy)
    assert strategy == fsla.HeadFirst()
    assert _shape(context, strategy) == _StepShape(1, 300, 2, 4)
    layer.execution = lambda _: fsla.HeadFirst(max_tokens=300)
    choice = layer.execution(context)
    assert choice == fsla.HeadFirst(max_tokens=300)
    with pytest.raises(dataclasses.FrozenInstanceError):
        choice.max_tokens = 1


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
def test_execution_limits_are_positive_exact_ints(invalid):
    for make in (fsla.maximize_tokens_within_budget, lambda n: fsla.minimize_working_memory(min_tokens=n),
                 lambda n: fsla.minimize_working_memory(min_heads=n), fsla.TokenFirst, fsla.HeadFirst,
                 lambda n: fsla.TokenFirst(64, max_heads=n), lambda n: fsla.HeadFirst(max_tokens=n)):
        with pytest.raises(ValueError, match="positive exact int"):
            make(invalid)


def _routing(sparse: tuple[str | None, str | None] = ("write", "read"), widths: tuple[int, int] = (256, 256),
             **kwargs) -> fsla.Routing:
    """A level a width, entmax on its ``sparse`` side (``None``: softmax on both) and softmax on the other."""
    def side(duty, name):
        return fsla.entmax(1.5) if duty == name else fsla.softmax()

    return fsla.Routing(widths=tuple(widths), write=fsla.RoutingTerm(tuple(side(duty, "write") for duty in sparse)),
                        read=(fsla.RoutingTerm(tuple(side(duty, "read") for duty in sparse)),), **kwargs)


def _block_tensors(routes, values):
    """The rows, scales and values a step holds as stored: the rows plane-major ``[B, H, ...]``, the scales ``[B, H, T]``, the
    raw values ``[B, T, H_w, d_v]``."""
    return [*(b.data for b in routes.read), *(b.data for b in routes.write), *routes.scales("read"), *routes.scales("write"),
            values]


# --- the layer's loop, on the host with a stand-in for the op --------------------------

_HOST_WIDTHS = (16, 32)


def _host_layer(heads: int = 4, read_terms: int = 1) -> fsla.FSLA:
    torch.manual_seed(0)
    routing = _routing(widths=_HOST_WIDTHS)
    routing = fsla.Routing(widths=_HOST_WIDTHS, write=routing.write, read=routing.read * read_terms)
    return fsla.FSLA(routing, hidden_size=32, num_heads=heads, d_v=64).eval()


class _Weighted:
    """A layer as the reference producer reads it, with the weights of a head block."""

    def __init__(self, layer, weights):
        self.routing, self.read_terms, self._w = layer.routing, layer.read_terms, weights

    def _weights(self, x):
        return self._w


def test_a_blocks_weights_produce_exactly_the_whole_produces_rows_of_its_heads_in_fp64():
    """THE WEIGHTS' SLICING: a head block's producer call, on its sequences with its heads' rows of ``route_W``,
    ``route_bias``, ``gain_bias`` and ``v_W``, is the whole-heads produce's block, routes, values and masks alike (the
    reference producer, in fp64; the raw values to the GEMM's rounding)."""
    from tests.conftest import reference_produce

    for read_terms in (1, 2):
        routing = fsla.Routing(
            widths=(16, 32), write=fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax())),
            read=(fsla.RoutingTerm((fsla.softmax(), fsla.entmax(1.5))),
                  fsla.RoutingTerm((fsla.tied(), fsla.softmax())))[:read_terms], bias=True)
        layer = fsla.FSLA(routing, hidden_size=32, num_heads=4, d_v=64).double().eval()
        with torch.no_grad():
            layer.route_bias.normal_()
            layer.gain_bias.normal_()
        x = torch.randn(3, 70, 32, dtype=torch.float64)
        with torch.no_grad():
            weights = layer._weights(x)
            whole = reference_produce(layer, x)
            for block in (HeadBlock(batch=(1, 2), heads=(1, 3)), HeadBlock(batch=(0, 1), heads=(3, 4)),
                          HeadBlock(batch=(1, 3), heads=(0, 4))):
                b, h = slice(*block.batch), slice(*block.heads)
                part = reference_produce(_Weighted(layer, block_weights(weights, block, layer.op_d_v)), x[b])
                for (mine, axis, per), (theirs, _, _) in zip(
                    _leaves(part, read_terms), _leaves(whole, read_terms), strict=True
                ):
                    assert (mine is None) == (theirs is None)
                    if mine is not None:
                        #: the raw values are the block's own GEMM, fp64 to its rounding; every other leaf exactly
                        close = 2.0 ** -40 if mine.dtype is torch.float64 else 0.0
                        torch.testing.assert_close(
                            mine, theirs[b].narrow(axis, h.start * per, (h.stop - h.start) * per), rtol=close, atol=close)


def _leaves(bundle, read_terms: int) -> list[tuple[torch.Tensor | None, int, int]]:
    """Every tensor of a ``(routes, values, masks)`` bundle with its head axis and its heads a write head (``read_terms`` on
    the read side, the term planes'): the rows plane-major ``[B, H, ...]``, the scales ``[B, H, T]`` (plane-major), the values
    ``[B, T, H_w, d_v]`` and the masks ``[B, H_w, words, width]`` (one a (head, level))."""
    routes, values, masks = bundle
    D = routes.topology.D
    tokens = _block_tensors(routes, values)
    per = [read_terms] * D + [1] * D + [read_terms] * D + [1] * D + [1]
    axes = [1] * 2 * D + [1] * 2 * D + [2]
    return ([(t, a, p) for t, a, p in zip(tokens, axes, per, strict=True)]
            + [(m, 1, 1) for head in masks.read for m in head] + [(m, 1, 1) for m in masks.write])


def _stand_in(calls: list):
    """A stand-in for the op on the host: it records each call's sequences, heads and tokens, returns the values as the
    readout, and for a state checks it through the seam and adds one to every byte of the plane it runs on."""

    def prefill(routes, values, masks, density, *, state, out, order=None):
        calls.append((routes.batch, routes.write_heads, routes.tokens))
        if state is not None:
            plane = state._entry(routes, d_v=values.shape[-1])
            plane += 1
        return out.copy_(values[:, :out.shape[1]])

    return prefill


_HOST_PLANS = [
    # length, max_tokens, max_heads, batch, window: the plan the planner makes, at a window small enough for the host
    (200, 128, 3, 2, 64),     # four blocks of a range of one sequence's heads, two token steps each
    (200, None, 8, 3, 64),    # two blocks of whole sequences, one step each
    (200, 64, None, 2, 64),   # one block, four token steps
]


@pytest.mark.parametrize("length,tokens,most,batch,window", _HOST_PLANS)
@pytest.mark.parametrize("read_terms", [1, 3])
def test_the_layers_loop_runs_each_block_and_step_and_assembles_the_whole_calls_output(
    monkeypatch, length, tokens, most, batch, window, read_terms
):
    calls: list = []
    monkeypatch.setattr("fsla.execution.prefill._prefill_into", _stand_in(calls))
    layer = _host_layer(read_terms=read_terms)
    x = torch.randn(batch, length, 32, dtype=torch.bfloat16)
    with torch.no_grad():
        whole, _ = layer._prefill(x, None, output="projected")
        (plan,) = _planned([(length, tokens, most, batch, layer.num_heads)], window)
        monkeypatch.setattr("fsla.execution.geometry._plan", lambda *_: plan)
        calls.clear()
        cut, state = layer._prefill(x, None, output="projected")
    assert state is None, "a stateless call hands no state back, however it is cut"
    assert whole.shape == cut.shape == (batch, length, layer.num_heads, layer.op_d_v)
    assert calls == [
        (b1 - b0, h1 - h0, -(-(end - start) // 64) * 64)
        for block in plan.blocks(batch, layer.num_heads)
        for (b0, b1), (h0, h1) in [(block.batch, block.heads)]
        for start, end in plan.bounds(length)
    ], "each head block, then each token range in it"
    torch.testing.assert_close(cut, whole, rtol=2 ** -8, atol=0)


@pytest.mark.parametrize("length,tokens,most,batch,window", _HOST_PLANS)
@pytest.mark.parametrize("carrying", [False, True])
def test_a_stateful_loop_lands_every_blocks_steps_in_the_callers_plane_in_place(
    monkeypatch, length, tokens, most, batch, window, carrying
):
    """The caller's state is constructed for the whole call (a zeroed plane where it carries nothing) and each block runs on a
    view of its rows: every row of the caller's plane is advanced once a token step, and no row twice."""
    calls: list = []
    monkeypatch.setattr("fsla.execution.prefill._prefill_into", _stand_in(calls))
    layer = _host_layer()
    x = torch.randn(batch, length, 32, dtype=torch.bfloat16)
    state = layer.new_state(batch, x.device)
    if carrying:
        state._plane.fill_(5)
    plane = state._plane
    (plan,) = _planned([(length, tokens, most, batch, layer.num_heads)], window)
    monkeypatch.setattr("fsla.execution.geometry._plan", lambda *_: plan)
    with torch.no_grad():
        _, out_state = layer._prefill(x, state, output="projected")
    assert out_state is state and state.shape == (batch, layer.num_heads, _HOST_WIDTHS[0] * _HOST_WIDTHS[1], layer.d_v + 1)
    assert state._plane is plane, "a carried plane is advanced in place, never replaced"
    assert bool((state._plane == (5 if carrying else 0) + plan.steps).all())


def _step(tokens, sms, *, heads=6, read_terms=3, widths=(16, 128), masks=(1, 2), channels=40, hidden=32, gains=0):
    values = (tokens, sms, heads * read_terms, heads, channels, hidden, gains, *masks, *widths)
    run = subprocess.run([str(TOOL), "--step", ",".join(map(str, values))],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


@pytest.mark.parametrize("tokens", [1, 31, 32, 33, 63, 64, 65, W - 1, W, W + 1])
@pytest.mark.parametrize("read_terms", [1, 3, 16])
def test_step_bound_counts_the_physical_tokens_of_every_plane(tokens, read_terms):
    step = _step(tokens, 1, read_terms=read_terms)
    unmasked = _step(tokens, 1, read_terms=read_terms, masks=(0, 0))
    rows = (tokens + 63) // 64 * 64
    masks = 6 * (16 * read_terms + 128) * (rows // 32) * 4
    assert step["workspace"] == unmasked["workspace"] + masks
    assert unmasked["workspace"] == 6 * 128
    inputs = 6 * rows * ((read_terms + 1) * (144 + 3 * 4) + 40 * 2)
    assert unmasked["inputs"] == inputs and step["inputs"] == inputs + masks


@pytest.mark.parametrize("length", [1, 32, 40, 64, 65, 129])
def test_the_memory_planner_prices_the_very_operands_the_layer_hands_to_prefill(monkeypatch, length):
    """Include masked and dense levels, a padded value width and two sequences."""
    from fsla.ops.carry import scale_products

    layer = fsla.FSLA(_routing(widths=(13, 35), bias=True), hidden_size=32, num_heads=3, d_v=35).eval()
    x = torch.randn(2, length, 32, dtype=torch.bfloat16)

    def check(routes, values, masks, density, *, state, out, order=None):
        physical = (length + 63) // 64 * 64
        assert routes.tokens == physical and values.shape == (2, physical, 3, 40)
        masks.check(routes)
        planes = [*_block_tensors(routes, values), *masks.tensors(), *scale_products(routes)]
        context = context_of(layer, x, stateful=False, output="projected")
        step = _step(length, 1, widths=context.widths, masks=context.masked, read_terms=context.read_terms)
        assert sum(t.numel() * t.element_size() for t in planes) == step["inputs"]
        assert not values[:, length:].any()
        for block in (*routes.read, *routes.write):
            assert not block.rows()[:, length:].any() and not block.scale[..., length:].any()
        assert out.shape == (2, length, 3, 40) and out.is_contiguous()
        return out.copy_(values[:, :length])

    monkeypatch.setattr("fsla.execution.prefill._prefill_into", check)
    with torch.no_grad():
        out, _ = layer._prefill(x, None, output="projected")
    assert out.shape == (2, length, 3, 40)


def test_the_fill_bound_is_the_cards_sms_over_the_carrys_ctas_a_write_head():
    """The leaf box shrinks as the channel share widens. Partial slices occupy a CTA."""
    cases = [((16, 128), 40, 4), ((16, 128), 32, 2), ((256,), 128, 2), ((16, 16), 8, 1), ((32, 32), 72, 4)]
    for widths, channels, ctas in cases:
        for sms in (1, 40, 148, 1000):
            cut = _step(2048, sms, widths=widths, channels=channels, masks=(0, 0))
            assert cut["ctas"] == ctas and cut["fill"] == -(-sms // ctas)


@pytest.mark.parametrize("suffix", ["7,2,64,1,1,16", "2,2,64,2,0,16", "2,2,64,0,0,48",
                                    "34,2,64,1,1,16", "2,2,64,1,1,16,16,16,16,16"])
def test_step_refuses_invalid_groups_masks_and_aligned_widths(suffix):
    groups, writers, channels, rest = suffix.split(",", 3)
    run = subprocess.run([str(TOOL), "--step", f"1024,1,{groups},{writers},{channels},32,0,{rest}"],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 1 and "invalid carry shape" in run.stderr


def test_step_disqualifies_oversized_tiles_planes_rows_grids_and_hidden_strides():
    # These are native metadata probes. None allocates the tensors in the example.
    def fits(length, heads=1, terms=1, widths=(16,), channels=8, hidden=32):
        step = _step(length, 148, heads=heads, read_terms=terms, widths=widths, masks=(0, 0),
                     channels=channels, hidden=hidden)
        return bool(step["workspace"])

    assert not fits(2**31 - 1, 500_000_000, 8, (256,) * 4, 128)
    assert fits(2**20 - 64, 64, channels=128)
    assert not fits(2**20 - 63, 64, channels=128)
    assert not fits(2**20, 16, 16, (256,))
    assert not fits(2**20, 128, 16)
    assert fits(64, 511, widths=(256,) * 4)
    assert not fits(64, 512, widths=(256,) * 4)
    assert not fits(2**20, hidden=2**19)


def test_step_sizing_forwards_all_read_terms(monkeypatch):
    from fsla.execution.memory import step_bytes

    class Planner:
        @staticmethod
        def fsla_step_bytes(*args):
            assert args == (1, [16, 32], [2, 1], 18, 6, 64, 32, context.gain_columns, 33)
            return [111, 222, 1]

    layer = _host_layer(heads=3, read_terms=3)
    context = context_of(layer, torch.empty(2, 777, 32, dtype=torch.bfloat16), stateful=False, output="full")
    monkeypatch.setattr("fsla.ops._ext.extension", Planner)
    monkeypatch.setattr("fsla.ops._ext.device_index", lambda device: device.index)
    assert step_bytes(dataclasses.replace(context, device=torch.device("cuda:1")), 33) == (111, 222)


# --- on a card --------------------------------------------------------------------

@pytest.mark.cuda
@_ON_A_CARD
def test_the_librarys_plan_on_the_card_is_the_cases_at_the_cards_window_and_its_refusal_names_the_window():
    from fsla.ops.window import window_of

    window = window_of()

    def plan_for(length, strategy, batch, heads):
        layer = _host_layer(heads=heads).cuda()
        x = torch.empty(batch, length, 32, dtype=torch.bfloat16, device="cuda")
        return _shape(context_of(layer, x, stateful=False, output="full"), strategy)

    scale = lambda n: None if n is None else n * window // W  # noqa: E731
    for length, maximum, steps, tokens, _ in CASES:
        plan = plan_for(scale(length), fsla.HeadFirst(max_tokens=scale(maximum), max_heads=3), batch=2, heads=4)
        assert (plan.steps, plan.tokens, plan.block_sequences, plan.block_heads) == (steps, scale(tokens), 1, 3)
    for batch, heads, most, blocks in HEAD_CASES:
        plan = plan_for(300, fsla.HeadFirst(max_heads=most), batch=batch, heads=heads)
        assert [(b.batch, b.heads) for b in plan.blocks(batch, heads)] == blocks
    with pytest.raises(RuntimeError, match=rf"the window is {window} tokens") as refused:
        plan_for(3 * window, fsla.HeadFirst(max_tokens=window - 1), batch=1, heads=1)
    assert f"maximum of {window - 1}" in str(refused.value)


def _host_planner(monkeypatch, *, window=64):
    """Use the real Python range code and native byte calculation with a synthetic window."""
    from fsla.execution import geometry, memory

    def plan(length, strategy, batch, heads, _window):
        return _plan(length, strategy, batch, heads, _window or window)

    def size(context, length):
        step = _step(length, 1, heads=context.batch * context.write_heads, widths=context.widths,
                     read_terms=context.read_terms, masks=context.masked, channels=context.value_width)
        return step["workspace"], step["inputs"]

    monkeypatch.setattr(geometry, "_plan", plan)
    monkeypatch.setattr(memory, "step_bytes", size)


@pytest.mark.parametrize("order", [fsla.TokenFirst, fsla.HeadFirst])
@pytest.mark.parametrize("retained", [False, True])
@pytest.mark.parametrize("most", [1, 4, 6])
def test_binding_execution_traverses_in_order_and_selects_once(monkeypatch, order, retained, most):
    from fsla.execution.prefill import _observe_execution

    _host_planner(monkeypatch)
    layer = _host_layer(heads=2, read_terms=2)
    x = torch.randn(3, 129, 32, dtype=torch.bfloat16)
    expected = []
    monkeypatch.setattr("fsla.execution.prefill._prefill_into", _stand_in(expected))
    with torch.no_grad():
        reference = layer(x)[0]
    calls, contexts, projections = [], [], []
    choice = order(max_heads=most, max_tokens=65)
    layer.execution = lambda c: contexts.append(c) or choice
    state = layer.new_state(3, "cpu") if retained else None
    project = layer.o_proj.project

    def step(part, routing, weights, *, whole_tiles):
        calls.append((part.storage_offset(), weights.route_W.storage_offset()))
        return produce_prefill(part, routing, weights, whole_tiles=whole_tiles)

    def output(part, destination=None):
        assert part.is_contiguous()
        projections.append(tuple(part.shape))
        return project(part, destination)

    monkeypatch.setattr("fsla.execution.prefill.produce_prefill", step)
    monkeypatch.setattr(layer.o_proj, "project", output)
    with torch.no_grad(), _observe_execution() as records:
        result, after = layer(x, continuation=fsla.LayerContinuation(state))
    context, = contexts
    (observed, strategy, shape), = records
    assert observed is context and strategy is choice
    assert context.output == "full" and context.stateful == retained
    assert context.length == 129 and context.read_terms == 2
    assert context.capability == (0, 0) and context.multiprocessors == 0
    assert context.logical_widths == _HOST_WIDTHS and context.hidden_width == 32
    bounds = shape.bounds(context.length)
    blocks = shape.blocks(context.batch, context.write_heads)
    assert bounds == [(0, 64), (64, 128), (128, 129)]
    visits = ([(b, i) for b in blocks for i, _ in bounds] if order is fsla.HeadFirst else
              [(b, i) for i, _ in bounds for b in blocks])
    assert calls == [(x[b.batch[0], i].storage_offset(), layer.route_W[b.heads[0]].storage_offset()) for b, i in visits]
    assert projections == ([(3, 129, 128)] if order is fsla.HeadFirst else [(3, 64, 128)] * 2 + [(3, 1, 128)])
    torch.testing.assert_close(result, reference, rtol=2 ** -7, atol=2 ** -7)
    assert after.state is state
    if retained:
        assert (state._plane == 3).all()
    calls.clear()
    projections.clear()
    destinations = []
    record = _stand_in([])

    def capture(*args, state, out, order=None):
        destinations.append((out.data_ptr(), out.stride(), out.shape))
        return record(*args, state=state, out=out)

    monkeypatch.setattr("fsla.execution.prefill._prefill_into", capture)
    with torch.no_grad():
        y, _ = layer._prefill(x, None, output="projected")
    assert len(contexts) == 2 and contexts[-1].output == "projected" and not projections
    assert y.shape == (3, 129, 2, 64)
    assert y.is_contiguous() and y.untyped_storage().nbytes() == y.nbytes
    expected_views = [y[slice(*b.batch), start:min(start + shape.tokens, context.length), slice(*b.heads)]
                      for b, start in visits]
    assert destinations == [(v.data_ptr(), v.stride(), v.shape) for v in expected_views]


@pytest.mark.parametrize("heads", [None, 1])
def test_estimating_both_orders_records_only_the_selected_single_range(monkeypatch, heads):
    from fsla.execution.prefill import _observe_execution

    _host_planner(monkeypatch)
    layer = _host_layer(heads=2)
    calls = []
    monkeypatch.setattr("fsla.execution.prefill._prefill_into", _stand_in(calls))
    monkeypatch.setattr("fsla.execution.prefill.dense_state", lambda *a, **k: pytest.fail("private state allocated"))

    def choose(context):
        by_head = fsla.HeadFirst(max_heads=heads)
        by_token = fsla.TokenFirst(max_tokens=context.length, max_heads=heads)
        assert fsla.working_memory_bytes(context, by_head) == fsla.working_memory_bytes(context, by_token)
        return by_token

    layer.execution = choose
    with torch.no_grad(), _observe_execution() as records:
        result, after = layer(torch.randn(1, 17, 32, dtype=torch.bfloat16))
    (_, strategy, shape), = records
    assert strategy == fsla.TokenFirst(17, heads) and shape.steps == 1
    assert calls == ([(1, 2, 64)] if heads is None else [(1, 1, 64)] * 2)
    assert result.shape == (1, 17, 32) and after.state is None


@torch.no_grad()
def test_rejected_choices_precede_any_projection_or_mutation(monkeypatch):
    _host_planner(monkeypatch)
    with pytest.raises(TypeError, match="callable"):
        fsla.FSLA(_routing(), hidden_size=32, num_heads=2, execution=fsla.HeadFirst())
    layer = _host_layer()
    x = torch.randn(1, 65, 32, dtype=torch.bfloat16)
    state = layer.new_state(1, "cpu")
    state._plane.fill_(7)
    monkeypatch.setattr("fsla.execution.prefill.produce_prefill", lambda *args, **kwargs: pytest.fail("producer ran"))
    for choice, error in [(None, TypeError), (object(), TypeError),
                          (fsla.TokenFirst(63), fsla.InfeasibleStrategy)]:
        layer.execution = lambda context, choice=choice: choice
        with pytest.raises(error):
            layer(x, fsla.LayerContinuation(state))
        assert (state._plane == 7).all()
    layer.execution = fsla.default_execution
    with pytest.raises(ValueError, match="continuation state"):
        layer(x.expand(2, -1, -1), fsla.LayerContinuation(state))
    assert (state._plane == 7).all()
    layer.execution = lambda c: pytest.fail("invalid context reached selection")
    for empty in (x[:, :0], x[:0]):
        with pytest.raises(fsla.InfeasibleStrategy, match="positive length"):
            layer(empty, fsla.LayerContinuation(state))
    assert (state._plane == 7).all()
    with pytest.raises(dataclasses.FrozenInstanceError):
        context_of(layer, x, stateful=False, output="full").length = 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64, torch.int32])
@pytest.mark.parametrize("length,live", [(1, True), (1, False), (65, True)])
@torch.no_grad()
def test_hidden_dtype_refused_before_planning_or_production(monkeypatch, dtype, length, live):
    layer = _host_layer()
    layer.execution = lambda _: pytest.fail("selector reached")
    monkeypatch.setattr(layer, "_weights", lambda _: pytest.fail("producer reached"))
    state = layer.new_state(1, "cpu") if live else None
    x = torch.empty(1, length, 32, dtype=dtype)
    with torch.autocast("cpu"), pytest.raises(TypeError, match="torch.bfloat16 hidden states"):
        layer(x, fsla.LayerContinuation(state))
    if live:
        assert not state._plane.any()


@pytest.mark.parametrize("decode", [False, True])
def test_fused_producer_rejects_non_bf16_hidden_states(decode):
    from fsla.ops import produce

    layer = _host_layer()
    x = torch.empty(1, 1 if decode else 64, 32, dtype=torch.float32)
    launch = produce.launch_decode if decode else produce.launch_prefill
    with pytest.raises(TypeError, match="torch.bfloat16 hidden states"):
        launch(x, layer.routing, layer._weights(x))


def test_live_decode_never_calls_the_execution_selector(monkeypatch):
    layer = _host_layer()
    layer.execution = lambda _: pytest.fail("selected on decode")
    state = layer.new_state(1, "cpu")
    token = torch.randn(1, 1, 32, dtype=torch.bfloat16)

    def decode(x, carried, *, output):
        assert x is token and carried is state and output == "full"
        return x

    monkeypatch.setattr(layer, "_decode", decode)
    y, after = layer(token, fsla.LayerContinuation(state))
    assert y is token and after.state is state


def test_padded_peak_includes_the_op_planes_and_counts_shared_mask_storage_only_once(monkeypatch):
    _host_planner(monkeypatch)
    term = fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax()))
    read = fsla.RoutingTerm((fsla.tied(), fsla.softmax()))
    layer = fsla.FSLA(fsla.Routing(widths=(13, 35), write=term, read=(read,)), hidden_size=32, num_heads=2, d_v=35)
    x = torch.empty(2, 33, 32, dtype=torch.bfloat16)
    full = context_of(layer, x, stateful=False, output="full")
    assert (full.logical_value_width, full.value_width, full.stored_value_width) == (35, 40, 64)
    assert full.widths == (16, 64) and full.aliased_mask_digits == 16
    assert full.state_bytes_per_head == layer.new_state(2, "cpu")._plane.nbytes // 4
    base = _step(33, 1, heads=4, widths=full.widths, masks=full.masked, read_terms=1, channels=40)
    total = base["workspace"] + base["inputs"] - 4 * 64 * 16 // 8 + 4 * 4 + 4 * 64 * 41 * 4
    whole = fsla.HeadFirst()
    assert fsla.working_memory_bytes(full, whole) == total + 4 * 33 * 40 * 2
    assert fsla.working_memory_bytes(dataclasses.replace(full, output="projected"), whole) == total + 4 * 33 * 40 * 2
    assert fsla.working_memory_bytes(dataclasses.replace(full, stateful=True), whole) == fsla.working_memory_bytes(full, whole)


def test_budget_checks_whole_length_even_when_one_split_window_is_too_large(monkeypatch):
    _host_planner(monkeypatch)
    layer = fsla.FSLA(_routing(widths=(64, 64)), hidden_size=32, num_heads=4)
    x = torch.empty(1, 129, 32, dtype=torch.bfloat16)
    c = dataclasses.replace(context_of(layer, x, stateful=False, output="full"), window=64)
    limit = fsla.working_memory_bytes(c, fsla.HeadFirst(1))
    assert fsla.working_memory_bytes(c, fsla.HeadFirst(1, 64)) > limit
    assert fsla.working_memory_bytes(c, fsla.TokenFirst(64, 1)) > limit
    assert fsla.maximize_tokens_within_budget(limit)(c) == fsla.HeadFirst(1)
    assert fsla.minimize_working_memory()(c) == fsla.HeadFirst(1)
    with pytest.raises(fsla.InfeasibleStrategy, match=f"fits {limit - 1} working bytes"):
        fsla.maximize_tokens_within_budget(limit - 1)(c)
    whole = fsla.HeadFirst()
    assert fsla.maximize_tokens_within_budget(fsla.working_memory_bytes(c, whole))(c) == whole


def test_budget_maximizes_tokens_then_heads_then_prefers_head_first(monkeypatch):
    _host_planner(monkeypatch)
    layer = _host_layer()
    x = torch.empty(1, 256, 32, dtype=torch.bfloat16)
    c = dataclasses.replace(context_of(layer, x, stateful=True, output="projected"), window=64)
    for best in (fsla.HeadFirst(3), fsla.HeadFirst(2), fsla.HeadFirst(2, 192), fsla.HeadFirst(2, 128)):
        assert fsla.maximize_tokens_within_budget(fsla.working_memory_bytes(c, best), min_heads=2)(c) == best
    full = dataclasses.replace(c, output="full")
    token = fsla.TokenFirst(128, 2)
    limit = fsla.working_memory_bytes(full, token)
    assert fsla.working_memory_bytes(full, fsla.HeadFirst(2, 128)) > limit
    assert fsla.maximize_tokens_within_budget(limit, min_heads=2)(full) == token


def test_estimates_reject_unrepresentable_lengths_and_missing_device_support(monkeypatch):

    layer = _host_layer()
    context = context_of(layer, torch.empty(1, 8, 32, dtype=torch.bfloat16), stateful=False, output="projected")
    with pytest.raises(fsla.InfeasibleStrategy, match="signed int32"):
        fsla.working_memory_bytes(dataclasses.replace(context, length=2**31 - 1), fsla.HeadFirst())
    with pytest.raises(fsla.InfeasibleStrategy, match="prefill window"):
        fsla.minimize_working_memory()(context)

    def unsupported():
        raise RuntimeError("unsupported device")

    monkeypatch.setattr("fsla.ops._ext.extension", unsupported)
    sized = dataclasses.replace(context, window=64, multiprocessors=4)
    for choose in (fsla.heads_for_full_grid, fsla.minimize_working_memory(), fsla.maximize_tokens_within_budget(1)):
        with pytest.raises(RuntimeError, match="unsupported device") as error:
            choose(sized)
        assert type(error.value) is RuntimeError


def test_native_infeasibility_skips_only_the_candidate_and_never_runs_an_explicit_oversized_step(monkeypatch):
    from fsla.execution.prefill import execute

    class Native:
        @staticmethod
        def fsla_step_bytes(device, widths, masks, planes, writers, channels, hidden, gains, tokens):
            row = _step(tokens, 148, heads=writers, read_terms=planes // writers, widths=widths,
                        masks=masks, channels=channels, hidden=hidden, gains=gains)
            return row["workspace"], row["inputs"], row["fill"], row["intra_tokens"]

    monkeypatch.setattr("fsla.ops._ext.extension", Native)
    term = fsla.RoutingTerm((fsla.softmax(),))
    layer = fsla.FSLA(fsla.Routing((16,), term, (term,)), hidden_size=64, num_heads=64, d_v=128).eval()
    x = torch.empty(1, 2**20, 64, dtype=torch.bfloat16, device="meta")
    c = dataclasses.replace(context_of(layer, x, stateful=False, output="full"),
                            window=4096, multiprocessors=148, device=torch.device("cuda:0"))
    budget = 90_000_000_000
    assert fsla.maximize_tokens_within_budget(budget)(c) == fsla.HeadFirst(63)
    assert fsla.maximize_tokens_within_budget(budget, min_heads=64)(c) == fsla.HeadFirst(max_tokens=c.length - c.window)
    assert fsla.minimize_working_memory(min_heads=64)(c).max_tokens == c.window
    assert fsla.largest_fitting_tokens(c, budget, order=fsla.HeadFirst) == c.length - c.window
    limits = dict(min_tokens=c.length, min_heads=64)
    for choose in (fsla.minimize_working_memory(**limits), fsla.maximize_tokens_within_budget(budget, **limits)):
        with pytest.raises(fsla.InfeasibleStrategy):
            choose(c)
    layer.execution = lambda _: fsla.HeadFirst()
    monkeypatch.setattr(layer, "_weights", lambda x: pytest.fail("projection reached"))
    with pytest.raises(fsla.InfeasibleStrategy, match="native limits"):
        execute(layer, c, x, None)


@pytest.mark.parametrize("length", [1, 64])
def test_trainable_output_map_refuses_before_the_first_state_update(monkeypatch, length):
    from fsla.ops.validation import BackwardNotImplemented

    layer = _host_layer().requires_grad_(False)
    layer.o_proj.weight.requires_grad_(True)
    state = layer.new_state(1, "cpu")
    x = torch.randn(1, length, 32, dtype=torch.bfloat16)
    monkeypatch.setattr(layer, "_weights", lambda x: pytest.fail("producer reached"))
    with pytest.raises(BackwardNotImplemented, match="reverse pass"):
        layer(x, fsla.LayerContinuation(state))
    assert not state._plane.any()


def test_split_projection_budget_includes_public_output_and_hidden_packing(monkeypatch):
    _host_planner(monkeypatch)
    term = fsla.RoutingTerm((fsla.softmax(),))
    layer = fsla.FSLA(fsla.Routing((16,), term, (term,)), hidden_size=256, num_heads=1, d_v=8).eval()
    x = torch.empty(2, 49151, 512, dtype=torch.bfloat16)[..., ::2]
    c = dataclasses.replace(context_of(layer, x, stateful=True, output="full"), window=4096)
    choice = fsla.TokenFirst(4096)
    # The strided input needs packing. The projection writes the public output directly.
    size = fsla.working_memory_bytes(c, choice)
    assert size == x.nbytes + 2 * 4096 * (2 * 256 + 2 * (16 + 4) + 2 * 8) + 2 * (2 + 24)
    assert fsla.maximize_tokens_within_budget(size, min_heads=2, order=fsla.TokenFirst)(c) == choice
    with pytest.raises(fsla.InfeasibleStrategy):
        fsla.maximize_tokens_within_budget(size - 1, min_heads=2, order=fsla.TokenFirst)(c)


@torch.no_grad()
def test_selector_failure_preserves_state(monkeypatch):
    layer = _host_layer()
    state = layer.new_state(1, "cpu")
    state._plane.fill_(11)

    def reject(context):
        raise ValueError("request refused")

    layer.execution = reject
    monkeypatch.setattr("fsla.execution.prefill.produce_prefill", lambda *args, **kwargs: pytest.fail("producer ran"))
    with pytest.raises(ValueError, match="request refused"):
        layer(torch.randn(1, 5, 32, dtype=torch.bfloat16), continuation=fsla.LayerContinuation(state))
    assert (state._plane == 11).all()


@pytest.mark.parametrize("length,minimum,pitch", [(17, 65, None), (192, 64, None), (257, 65, None), (409, 1, None),
                                                   (257, 1, 128), (257, 65, 128)])
@pytest.mark.parametrize("stateful,output", [(False, "full"), (True, "full"), (False, "projected"), (True, "projected")])
def test_search_matches_every_legal_step_and_order(monkeypatch, length, minimum, pitch, stateful, output):
    """Exhaust all physical blocks and ranges on a small grid, including short final ranges."""
    from fsla.execution import memory

    layer = _host_layer(heads=3)
    x = torch.empty(2, length, 32, dtype=torch.bfloat16)
    c = dataclasses.replace(context_of(layer, x, stateful=stateful, output=output), window=64)
    if pitch is not None:
        # Wide hidden rows make the producer dominate when a slice crosses the batch pitch.
        c = dataclasses.replace(c, hidden_width=2048, input_strides=(pitch * 2048, 2048, 1))
    # Use a cheap monotone workspace so the search can be compared at every budget boundary.
    monkeypatch.setattr(memory, "step_bytes", lambda b, t: (384, b.batch * b.write_heads * (1024 + 32 * t)))
    table = []
    for order in (fsla.HeadFirst, fsla.TokenFirst):
        for heads in (1, 2, 3, 6):
            for tokens in [*range(64, length, 64), length]:
                strategy = order(max_heads=heads, max_tokens=tokens)
                table.append((fsla.working_memory_bytes(c, strategy), tokens, heads, order))
    for order, heads in [(k, n) for k in (fsla.HeadFirst, fsla.TokenFirst) for n in (1, 2, 3, 6)]:
        fixed = [(size, t) for size, t, n, k in table if n == heads and k is order]
        for size, _ in fixed:
            for budget in (size - 1, size):
                actual = fsla.largest_fitting_tokens(c, budget, order=order, max_heads=heads)
                assert actual == max((t for cost, t in fixed if cost <= budget), default=None)
    for min_heads, order in [(1, None), (2, fsla.HeadFirst), (4, fsla.TokenFirst), (8, None)]:
        allowed = [(size, t, n, k) for size, t, n, k in table if t >= min(minimum, length)
                   and n >= min(min_heads, 6) and order in (None, k)]
        choice = fsla.minimize_working_memory(min_tokens=minimum, min_heads=min_heads, order=order)(c)
        shape = _shape(c, choice)
        expected = min(allowed, key=lambda v: (v[0], -v[1], -v[2], v[3] is fsla.TokenFirst))
        assert (fsla.working_memory_bytes(c, choice), shape.tokens, shape.block_sequences * shape.block_heads,
                type(choice)) == expected
        for budget in sorted({n for row in allowed for n in (row[0] - 1, row[0])}):
            choose = fsla.maximize_tokens_within_budget(budget, min_tokens=minimum, min_heads=min_heads, order=order)
            if budget < expected[0]:
                with pytest.raises(fsla.InfeasibleStrategy):
                    choose(c)
                continue
            choice = choose(c)
            shape = _shape(c, choice)
            assert fsla.working_memory_bytes(c, choice) <= budget
            assert (shape.tokens, shape.block_sequences * shape.block_heads, type(choice) is fsla.HeadFirst) == max(
                (t, n, k is fsla.HeadFirst) for size, t, n, k in allowed if size <= budget)


@pytest.mark.parametrize("packed", [False, True])
@torch.no_grad()
def test_storage_at_both_fused_launch_boundaries(monkeypatch, packed):
    """Count actual CPU storage handed to each launch, including aliased and partially shared masks."""
    from types import SimpleNamespace

    from fsla.ops import produce
    from fsla.ops.carry import output_planes, scale_products

    sparse, dense = fsla.entmax(1.5), fsla.softmax()
    write = fsla.RoutingTerm((sparse, sparse))
    read = (fsla.RoutingTerm((fsla.tied(), fsla.tied())), fsla.RoutingTerm((dense, sparse)))
    routing = fsla.Routing(widths=(13, 29), write=write, read=read)
    layer = fsla.FSLA(routing, hidden_size=1024, num_heads=2, d_v=35).eval()
    x = torch.zeros(2, 65, 1024 * (2 if packed else 1), dtype=torch.bfloat16)
    if packed:
        x = x[..., ::2]
    context = context_of(layer, x, stateful=False, output="projected")
    peaks = {}

    def storage(tensors):
        return sum({s.data_ptr(): s.nbytes() for t in tensors if t.numel()
                    for s in (t.untyped_storage(),)}.values())

    def producer(hidden, route, bias, gains, v, digits, scales, masks, values, density, counts, *args):
        assert (hidden.data_ptr() != x.data_ptr()) == packed
        peaks["producer"] = storage([*digits, *scales, *masks, values, density, counts]) + (hidden.nbytes if packed else 0)
        for plane in scales:
            plane.zero_()

    def prefill(routes, values, masks, density, *, state, out, order=None):
        assert masks.read[0][0] is masks.write[0]
        operands = [*_block_tensors(routes, values), *masks.tensors(), density,
                    *scale_products(routes), *output_planes(routes, values)]
        # Each writer reserves a record and the full union of masked widths for every read and write.
        workspace = 4 * (128 + 3 * (16 + 32) * 128 // 8)
        peaks["prefill"] = storage([*operands, out]) + workspace
        return out.zero_()

    _host_planner(monkeypatch)
    monkeypatch.setattr(produce, "_fused", lambda *_: True)
    monkeypatch.setattr(produce, "prefill_descriptor", lambda *a, **k: SimpleNamespace(words=()))
    monkeypatch.setattr(produce, "extension", lambda: SimpleNamespace(produce_prefill=producer))
    monkeypatch.setattr("fsla.execution.prefill._prefill_into", prefill)
    layer._prefill(x, None, output="projected")
    assert (peaks["producer"] > peaks["prefill"]) == packed
    assert fsla.working_memory_bytes(context, fsla.HeadFirst()) == max(peaks.values())


def test_search_shares_native_probes_only_within_one_selection(monkeypatch):
    from fsla.execution import memory

    layer = _host_layer(heads=3)
    x = torch.empty(2, 193, 32, dtype=torch.bfloat16)
    c = dataclasses.replace(context_of(layer, x, stateful=True, output="full"), window=64)
    calls = []

    def probe(block, length):
        calls.append((block.batch, block.write_heads, length))
        return 128, 1024 * length

    monkeypatch.setattr(memory, "step_bytes", probe)
    budget = fsla.working_memory_bytes(c, fsla.TokenFirst(64, 1))
    for policy in (fsla.minimize_working_memory(), fsla.maximize_tokens_within_budget(budget)):
        for _ in range(2):
            calls.clear()
            policy(c)
            assert calls and len(calls) == len(set(calls))


def test_grid_minima_and_default_use_legal_writer_counts_and_windows(monkeypatch):
    from fsla.execution import memory

    layer = _host_layer(heads=3)
    x = torch.empty(3, 65536, 32, dtype=torch.bfloat16)
    c = dataclasses.replace(context_of(layer, x, stateful=True, output="full"), window=4096, multiprocessors=148)

    class Native:
        @staticmethod
        def fsla_step_bytes(*args):
            return [384, 1024, 4, 256]

    monkeypatch.setattr("fsla.ops._ext.extension", Native)
    monkeypatch.setattr("fsla.ops._ext.device_index", lambda _: 0)
    monkeypatch.setattr(memory, "step_bytes", lambda b, t: (384, b.batch * b.write_heads * 2048 * t))
    # Four writers round up to two complete sequences. 148 SMs then require 25 pairs, or two windows.
    assert fsla.heads_for_full_grid(c) == 6
    assert fsla.minimum_efficient_tokens(c) == 8192
    assert fsla.default_execution(c) == fsla.minimize_working_memory(min_tokens=8192, min_heads=6)(c)
    short = dataclasses.replace(c, batch=1, length=17)
    assert fsla.heads_for_full_grid(short) == 3 and fsla.minimum_efficient_tokens(short) == 17
    assert fsla.default_execution(short) == fsla.HeadFirst()


@pytest.mark.parametrize("policy", [fsla.minimize_working_memory, fsla.maximize_tokens_within_budget])
def test_policy_bounds_and_order_are_explicit(policy):
    import pickle

    args = () if policy is fsla.minimize_working_memory else (1024,)
    for invalid in (dict(order=object), dict(min_heads=0), dict(min_tokens=True)):
        with pytest.raises((TypeError, ValueError)):
            policy(*args, **invalid)
    selector = policy(*args, min_heads=2, min_tokens=64, order=fsla.TokenFirst)
    assert pickle.loads(pickle.dumps(selector)).keywords == selector.keywords


@pytest.mark.parametrize("order", [fsla.HeadFirst, fsla.TokenFirst])
@pytest.mark.parametrize("batch,heads,span", [(2, None, 4096), (4, 8, 4096), (2, 2, 4096), (2, 4, 4096), (2, None, 8192)])
def test_batched_token_views_reach_the_native_producer_without_packing(monkeypatch, order, batch, heads, span):
    """Exercise the real traversal and launch preparation with a host stand-in at the extension boundary."""
    from types import SimpleNamespace

    from fsla.ops import produce

    _host_planner(monkeypatch, window=4096)
    layer = fsla.FSLA(_routing(widths=(16, 16)), hidden_size=64, num_heads=4, d_v=8).eval()
    x = torch.empty(batch, 8192, 64, dtype=torch.bfloat16)
    choice = order(max_tokens=span, max_heads=heads)
    layer.execution = lambda _: choice
    plan = _plan(x.shape[1], choice, batch, 4, 4096)
    expected = [x[slice(*block.batch), start:end] for block in plan.blocks(batch, 4)
                for start, end in plan.bounds(8192)]
    seen = []

    def record(part, *args):
        seen.append((part.data_ptr(), part.shape, part.stride()))

    monkeypatch.setattr(produce, "_fused", lambda *_: True)
    monkeypatch.setattr(produce, "prefill_descriptor", lambda *a, **kw: SimpleNamespace(words=()))
    monkeypatch.setattr(produce, "extension", lambda: SimpleNamespace(produce_prefill=record))
    monkeypatch.setattr("fsla.execution.prefill._prefill_into", _stand_in([]))
    with torch.no_grad():
        layer._prefill(x, None, output="projected")
    assert sorted(seen) == sorted((v.data_ptr(), v.shape, v.stride()) for v in expected)


def test_hidden_preparation_and_pricing_agree_for_offsets_strides_and_tails():
    from fsla.execution.memory import _input_bytes
    from fsla.ops.produce import _inputs

    layer = _host_layer()
    backing = torch.randn(4 * 160 * 32, dtype=torch.bfloat16)
    for sb, st, sd, offset in [(129 * 32, 32, 1, 0), (129 * 32 + 1, 32, 1, 0), (129 * 32, 32, 1, 1),
                               (129 * 32, 33, 1, 0), (128 * 32, 32, 1, 0), (129 * 32, 32, 2, 0)]:
        x = backing.as_strided((3, 129, 32), (sb, st, sd), offset)
        c = context_of(layer, x, stateful=True, output="projected")
        weights = layer._weights(x)
        for batch in (1, 2, 3):
            for lo, hi in ((0, 64), (64, 128), (128, 129), (0, 129)):
                copies = []
                for b in range(0, c.batch, batch):
                    part = x[b:b + batch, lo:hi]
                    made = _inputs(part, weights)[0]
                    assert made.dtype == torch.bfloat16 and made.data_ptr() % 16 == 0
                    assert torch.equal(made, part)
                    direct = (part.data_ptr() % 16 == 0 and sd == 1
                              and (hi == lo + 1 or st == 32)
                              and (len(part) == 1 or (sb >= (hi - lo) * 32 and sb % 8 == 0)))
                    assert (made.data_ptr() == part.data_ptr()) == direct
                    if not direct:
                        assert made.is_contiguous()
                    copies.append(0 if direct else made.nbytes)
                assert _input_bytes(c, batch, hi - lo) == max(copies)


@pytest.mark.parametrize("order", [fsla.HeadFirst, fsla.TokenFirst])
def test_misaligned_second_sequence_is_charged_before_the_first_write(monkeypatch, order):
    """An odd batch pitch can hide a later singleton copy. Choose a producer-dominated peak."""
    from fsla.execution import memory

    layer = fsla.FSLA(_routing(widths=(16, 16)), hidden_size=2048, num_heads=1, d_v=8)
    x = torch.empty_strided((2, 64, 2048), (64 * 2048 + 1, 2048, 1), dtype=torch.bfloat16)
    c = dataclasses.replace(context_of(layer, x, stateful=True, output="projected"), window=64)
    monkeypatch.setattr(memory, "step_bytes", lambda b, t: (384, b.batch * t * 128))
    choice = order(max_tokens=64, max_heads=1)
    peak = fsla.working_memory_bytes(c, choice)
    assert peak == 2 * 64 * c.value_width * 2 + 4 + 64 * (128 - 8) + 8 * (1 + c.producer_rows) + x[1].nbytes
    assert fsla.largest_fitting_tokens(c, peak, order=order, max_heads=1) == 64
    assert fsla.largest_fitting_tokens(c, peak - 1, order=order, max_heads=1) is None


def test_hidden_map_stride_limits_and_unused_dimensions():
    from fsla.ops.produce import hidden_copy_bytes

    def cost(batch, pitch, *, decode=False):
        return hidden_copy_bytes((pitch, 1, 1), 0, batch, 1, 64, decode=decode)

    limit = 2 ** 39  # BF16 elements
    assert cost(1, limit) == 0
    assert cost(2, limit - 8) == 0
    assert cost(2, limit) == 256
    assert cost(2, limit // 2 - 8, decode=True) == 0
    assert cost(2, limit // 2, decode=True) == 256


@pytest.mark.parametrize("terms", [1, 4])
def test_full_projection_sets_the_peak_with_all_writers_in_one_step(monkeypatch, terms):
    from fsla.execution import memory

    route = _routing(("write", "read", "write", "read"), widths=(16,) * 4)
    layer = fsla.FSLA(dataclasses.replace(route, read=route.read * terms), hidden_size=2048, num_heads=4, d_v=64)
    x = torch.empty(1, 65536, 2048, device="meta", dtype=torch.bfloat16)
    c = dataclasses.replace(context_of(layer, x, stateful=False, output="full"), window=4096,
                            multiprocessors=148, device=torch.device("cuda:0"))

    class Native:
        @staticmethod
        def fsla_step_bytes(device, widths, masks, planes, writers, channels, hidden, gains, tokens):
            row = _step(tokens, 148, heads=writers, read_terms=planes // writers, widths=widths,
                        masks=masks, channels=channels, hidden=hidden, gains=gains)
            return row["workspace"], row["inputs"], row["fill"], row["intra_tokens"]

    monkeypatch.setattr("fsla.ops._ext.extension", Native)
    assert memory._grid_limits(c) == (2, 20480)
    assert fsla.default_execution(c) == fsla.HeadFirst()
    peak = 288 * 2**20
    for order in (fsla.HeadFirst, fsla.TokenFirst):
        for heads in (2, 3, 4):
            for span in range(20480, 65537, 4096):
                assert fsla.working_memory_bytes(c, order(max_heads=heads, max_tokens=span)) >= peak
        assert fsla.largest_fitting_tokens(c, peak, order=order) == c.length
        assert fsla.largest_fitting_tokens(c, x.nbytes - 1, order=order) is None
    assert fsla.working_memory_bytes(c, fsla.HeadFirst()) == peak
    assert fsla.working_memory_bytes(c, fsla.TokenFirst(c.length)) == peak


def test_minimum_chooses_the_longest_split_on_a_projection_plateau(monkeypatch):
    from fsla.execution import memory

    layer = _host_layer(heads=1)
    x = torch.empty(1, 257, 32, dtype=torch.bfloat16)
    c = dataclasses.replace(context_of(layer, x, stateful=True, output="full"), window=64,
                            hidden_width=512, input_strides=(257 * 512, 512, 1))
    monkeypatch.setattr(memory, "step_bytes", lambda block, n: (128, n * 1152))
    # Projection needs 257 * (512 + 64) * 2 bytes. The attention phase crosses it at 192 tokens.
    budget = 257 * (512 + 64) * 2
    assert fsla.working_memory_bytes(c, fsla.HeadFirst(max_tokens=64)) == budget
    assert fsla.working_memory_bytes(c, fsla.HeadFirst(max_tokens=128)) == budget
    assert fsla.working_memory_bytes(c, fsla.HeadFirst(max_tokens=192)) > budget
    assert fsla.minimize_working_memory()(c) == fsla.HeadFirst(max_tokens=128)
    assert fsla.largest_fitting_tokens(c, budget, order=fsla.HeadFirst) == 128
    assert fsla.largest_fitting_tokens(c, budget - 1, order=fsla.HeadFirst) is None
