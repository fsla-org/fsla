# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""SEGMENTATION (docs/specs/interface/segments.md): the policy, the plan of a call over its
head blocks and token steps, the memory handle's policy, and the layer's loop over the plan.

The plan is the planner's (`csrc/fsla/src/common/plan/segments.h`): on the host `plan_tool --segments` prints it for a window
given by hand, no GPU; on a card `fsla.segment_plan` asks the library at the card's window,
selected by the prefill matcher. A policy states the most tokens and the
most write heads a step may hold; the plan takes the largest whole number of windows under the first, and whole
sequences, or a range of one sequence's write heads, under the second. The layer's loop is pinned on the host with a
stand-in for the op (the prefill's kernels are the card's): the producer's per-head weights sliced against a whole-heads
produce in fp64, the output assembled block by block, and each block's state a view that lands in the caller's plane.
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
from fsla.segmentation import HeadBlock, SegmentPlan, SegmentPolicy  # noqa: E402

TOOL = ROOT / "csrc" / "fsla" / "plan_tool"
W = 1024
_ON_A_CARD = pytest.mark.skipif(not torch.cuda.is_available(), reason="the library's planner reads the card")


def _planned(calls: list[tuple], window: int = W) -> list[SegmentPlan]:
    """The planner's plans of ``(length, max_tokens, max_heads, batch, heads)`` calls at ``window`` (a maximum ``None``: no
    limit); ``steps`` 0 where a call has none."""
    text = ";".join(
        f"{length},{tokens or 0},{most or 0},{batch},{heads},{window}" for length, tokens, most, batch, heads in calls
    )
    run = subprocess.run([str(TOOL), "--segments", text], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    out = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(out) == len(calls)
    return [
        SegmentPlan(
            length=length,
            batch=batch,
            heads=heads,
            steps=o["steps"],
            tokens=o["tokens"],
            block_sequences=o["sequences"],
            block_heads=o["heads"],
        )
        for o, (length, _, _, batch, heads) in zip(out, calls, strict=True)
    ]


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
    assert (plan.steps, plan.tokens, plan.last) == (steps, tokens, last)
    assert plan.blocks() == [HeadBlock(batch=(0, 2), heads=(0, 4))], "no head maximum: one block of every head"
    bounds = plan.bounds()
    assert len(bounds) == steps and bounds[0][0] == 0 and bounds[-1][1] == length
    assert all(a_end == b_start for (_, a_end), (b_start, _) in zip(bounds, bounds[1:], strict=False))
    assert all(start % W == 0 for start, _ in bounds), "every step starts on a window boundary"
    assert all(end - start <= (maximum or length) for start, end in bounds)


def test_a_sequence_that_must_be_split_under_a_maximum_below_one_window_has_no_plan_whatever_the_heads():
    calls = [(length, maximum, most, 2, 4) for length, maximum in REFUSED for most in (None, 1, 3)]
    assert [plan.steps for plan in _planned(calls)] == [0] * len(calls)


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
    assert plan.steps == 1 and [(b.batch, b.heads) for b in plan.blocks()] == blocks


def test_every_plan_of_a_sweep_covers_each_write_head_once_in_contiguous_blocks_under_both_maxima():
    calls = [(length, tokens, most, batch, heads) for length in (1, 1_025, 5_000) for tokens in (None, 1_024, 3_000)
             for most in (None, 1, 2, 3, 5, 8, 13, 64) for batch in (1, 3) for heads in (1, 4, 6)]
    for (length, tokens, most, batch, heads), plan in zip(calls, _planned(calls), strict=True):
        covered = []
        for block in plan.blocks():
            (b0, b1), (h0, h1) = block.batch, block.heads
            assert b1 - b0 == 1 or (h0, h1) == (0, heads), "a block of several sequences holds all their write heads"
            assert (b1 - b0) * (h1 - h0) <= (most or batch * heads), "no block passes the head maximum"
            covered += [(b, h) for b in range(b0, b1) for h in range(h0, h1)]
        assert covered == [(b, h) for b in range(batch) for h in range(heads)], "each write head once, batch-major"
        if most is not None and most < batch * heads:
            whole = most // heads if most >= heads else 0
            assert (plan.block_sequences, plan.block_heads) == ((whole, heads) if whole else (1, most)), "the most a block"
        assert plan.bounds()[-1][1] == length and 0 < plan.last <= plan.tokens <= (tokens or length)


# --- the policy and the plan's Python face ----------------------------------------

def test_a_call_no_maximum_cuts_is_one_op_call_and_asks_no_card():
    for policy in (SegmentPolicy(), SegmentPolicy(max_tokens=500, max_heads=8), fsla.max_tokens(300)):
        assert fsla.segment_plan(300, policy, batch=2, heads=4) == SegmentPlan.whole(300, 2, 4)


@pytest.mark.parametrize(
    "call",
    [
        lambda: SegmentPolicy(max_tokens=0),
        lambda: SegmentPolicy(max_heads=True),
        lambda: SegmentPolicy(max_heads=2.0),
        lambda: fsla.max_tokens(0),
        lambda: fsla.max_memory(-1),
        lambda: fsla.segment_plan(0, SegmentPolicy(), batch=1, heads=1),
        lambda: fsla.segment_plan(8, SegmentPolicy(), batch=0, heads=1),
        lambda: fsla.segment_plan(8, SegmentPolicy(), batch=1, heads=1.0),
    ],
)
def test_a_maximum_a_length_a_batch_heads_and_a_limit_are_positive_exact_ints(call):
    with pytest.raises(ValueError, match="positive exact int"):
        call()


def test_the_policy_is_frozen_and_the_token_maker_is_a_policy():
    policy = fsla.max_tokens(5_000)
    assert policy == SegmentPolicy(max_tokens=5_000) and policy.max_heads is None and "SegmentPolicy" in fsla.__all__
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.max_tokens = 1  # type: ignore[misc]
    with pytest.raises(TypeError, match="SegmentPolicy"):
        fsla.segment_plan(8, 8, batch=1, heads=1)  # type: ignore[arg-type]


def _routing(sparse: tuple[str | None, str | None] = ("write", "read"), widths: tuple[int, int] = (256, 256),
             **kwargs) -> fsla.Routing:
    """A level a width, entmax on its ``sparse`` side (``None``: softmax on both) and softmax on the other."""
    def side(duty, name):
        return fsla.entmax(1.5) if duty == name else fsla.softmax()

    return fsla.Routing(topology=tuple(widths), write=fsla.RoutingTerm(tuple(side(duty, "write") for duty in sparse)),
                        read=(fsla.RoutingTerm(tuple(side(duty, "read") for duty in sparse)),), **kwargs)


def _block_tensors(routes, values):
    """The rows, scales and values a step holds as stored: the rows tile-major ``[B, H, ...]``, the scales ``[B, H, T]``, the
    raw values ``[B, T, H_w, d_v]``."""
    return [*(b.data for b in routes.read), *(b.data for b in routes.write), *routes.scales("read"), *routes.scales("write"),
            values]


def test_the_layer_takes_a_policy_a_handle_or_none_and_its_default_is_64_windows_of_every_head():
    assert fsla.FSLA(_routing(), hidden_size=64, num_heads=2).segments == SegmentPolicy(max_tokens=65_536)
    with pytest.raises(TypeError, match="SegmentPolicy"):
        fsla.FSLA(_routing(), hidden_size=64, num_heads=2, segments=4096)
    layer = fsla.FSLA(_routing(), hidden_size=64, num_heads=2, segments=lambda context: 4096)
    with pytest.raises(TypeError, match="returns a fsla.SegmentPolicy or None"):
        layer._segment_plan(torch.randn(1, 8, 64))


def test_a_handle_is_told_the_calls_context():
    told = []
    layer = fsla.FSLA(_routing(), hidden_size=64, num_heads=2, segments=lambda context: told.append(context))
    x = torch.randn(3, 8, 64)
    assert layer._segment_plan(x) == SegmentPlan.whole(8, 3, 2)
    (context,) = told
    assert (context.batch, context.write_heads, context.read_terms, context.device, context.length) == (
        3, 2, layer.read_terms, x.device, 8)
    assert context.value_width == layer.op_d_v and context.widths == tuple(layer.routing.topology.padded_widths)
    assert len(context.masked) == 2


# --- the layer's loop, on the host with a stand-in for the op --------------------------

_HOST_WIDTHS = (16, 32)


def _host_layer(heads: int = 4, read_terms: int = 1) -> fsla.FSLA:
    torch.manual_seed(0)
    routing = _routing(widths=_HOST_WIDTHS)
    routing = fsla.Routing(topology=_HOST_WIDTHS, write=routing.write, read=routing.read * read_terms)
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
            topology=(16, 32), write=fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax())),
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
                part = reference_produce(_Weighted(layer, layer._block_weights(weights, block)), x[b])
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
    the read side, the term planes'): the rows tile-major ``[B, H, ...]``, the scales ``[B, H, T]`` (plane-major), the values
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

    def prefill(routes, values, masks, density, *, state=None, decay=None):
        calls.append((routes.batch, routes.write_heads, routes.tokens))
        y = values.bfloat16()
        if state is None:
            return y, None
        plane = state._entry(routes, d_v=values.shape[-1])
        plane += 1
        return y, state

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
    monkeypatch.setattr("fsla.layer.prefill", _stand_in(calls))
    layer = _host_layer(read_terms=read_terms)
    x = torch.randn(batch, length, 32)
    with torch.no_grad():
        whole, _ = layer._prefill(x, None, None)
        (plan,) = _planned([(length, tokens, most, batch, layer.num_heads)], window)
        monkeypatch.setattr("fsla.segmentation._plan", lambda *_: plan)
        calls.clear()
        cut, state = layer._prefill(x, None, None)
    assert state is None, "a stateless call hands no state back, however it is cut"
    assert whole.shape == cut.shape == (batch, length, layer.num_heads, layer.op_d_v)
    assert calls == [
        (b1 - b0, h1 - h0, -(-(end - start) // 64) * 64)
        for block in plan.blocks()
        for (b0, b1), (h0, h1) in [(block.batch, block.heads)]
        for start, end in plan.bounds()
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
    monkeypatch.setattr("fsla.layer.prefill", _stand_in(calls))
    layer = _host_layer()
    x = torch.randn(batch, length, 32)
    state = layer.new_state(batch, x.device)
    if carrying:
        state._plane.fill_(5)
    plane = state._plane
    (plan,) = _planned([(length, tokens, most, batch, layer.num_heads)], window)
    monkeypatch.setattr("fsla.segmentation._plan", lambda *_: plan)
    with torch.no_grad():
        _, out_state = layer._prefill(x, state, None)
    assert out_state is state and state.shape == (batch, layer.num_heads, _HOST_WIDTHS[0] * _HOST_WIDTHS[1], layer.d_v + 1)
    assert state._plane is plane, "a carried plane is advanced in place, never replaced"
    assert bool((state._plane == (5 if carrying else 0) + plan.steps).all())


def _step(tokens, limit, *, heads=6, read_terms=3, widths=(16, 128), masks=(1, 2), channels=40):
    values = (tokens, W, limit, heads * read_terms, heads, channels, *masks, *widths)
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
    assert unmasked["workspace"] == 384
    inputs = 6 * rows * ((read_terms + 1) * (144 + 3 * 4) + 40 * 2)
    assert unmasked["inputs"] == inputs and step["inputs"] == inputs + masks


def _cut(length, limit, *, batch=4, heads=8, sms=40, channels=40, widths=(16, 128), read_terms=1, masks=(0, 0)):
    """The memory handle's cut of a call at a limit: ``served``, ``tokens`` and ``heads`` (0: no maximum), the fill bound
    ``fill`` and the carry's ``ctas`` a write head."""
    values = (length, W, limit, batch * heads * read_terms, batch * heads, channels, *masks, batch, sms, *widths)
    run = subprocess.run([str(TOOL), "--cut", ",".join(map(str, values))], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def _cost(count, tokens, **shape):
    size = _step(tokens, 1, heads=count, read_terms=1, masks=(0, 0), **shape)
    return size["workspace"] + size["inputs"]


def _took(cut):
    return cut["tokens"], cut["heads"]


def test_a_short_step_fits_the_byte_limit_at_its_tile_boundary_even_below_the_fill_bound():
    one = _cost(1, 64)
    assert _cost(1, 1) == _cost(1, 40) == one < _cost(1, 65)
    assert _took(_cut(40, _cost(32, 64))) == (0, 0)
    assert _took(_cut(40, _cost(32, 64) - 1)) == (0, 24)
    assert _took(_cut(40, one)) == (0, 1)
    assert not _cut(40, one - 1)["served"]
    assert not _cut(65, one)["served"]


@pytest.mark.parametrize("length", [1, 32, 40, 64, 65, 129])
def test_the_memory_planner_prices_the_very_operands_the_layer_hands_to_prefill(monkeypatch, length):
    """Include masked and dense levels, a padded value width and two sequences."""
    from fsla.ops.carry import scale_products

    layer = fsla.FSLA(_routing(widths=(13, 35), bias=True), hidden_size=32, num_heads=3, d_v=35).eval()
    x = torch.randn(2, length, 32)

    def check(routes, values, masks, density, *, state, decay):
        physical = (length + 63) // 64 * 64
        assert routes.tokens == physical and values.shape == (2, physical, 3, 40)
        masks.check(routes)
        planes = [*_block_tensors(routes, values), *masks.tensors(), *scale_products(routes)]
        context = layer._segment_context(x)
        step = _step(length, 1, widths=context.widths, masks=context.masked, read_terms=context.read_terms)
        assert sum(t.numel() * t.element_size() for t in planes) == step["inputs"]
        assert not values[:, length:].any()
        for block in (*routes.read, *routes.write):
            assert not block.rows()[:, length:].any() and not block.scale[..., length:].any()
        return values, state

    monkeypatch.setattr("fsla.layer.prefill", check)
    with torch.no_grad():
        out, _ = layer._prefill(x, None, None)
    assert out.shape == (2, length, 3, 40)


def test_the_fill_bound_is_the_cards_sms_over_the_carrys_ctas_a_write_head():
    """The carry's grid is the write heads times ``blocks_per_writer``: two to the leaf bits left over a box of the arm's
    leaves (the share is the narrow one up to its width, else the wide one) times the value slices."""
    for widths, channels, ctas in [((16, 128), 40, 4), ((16, 128), 32, 2), ((256,), 128, 2), ((16, 16), 8, 1)]:
        for sms in (1, 40, 148, 1000):
            cut = _cut(2048, 1 << 40, widths=widths, channels=channels, sms=sms)
            assert cut["ctas"] == ctas and cut["fill"] == -(-sms // ctas)


def test_a_call_that_fits_is_one_step_and_a_call_that_does_not_cuts_whole_sequences_first():
    assert _took(_cut(2048, _cost(32, 2048))) == (0, 0)
    assert _took(_cut(2048, _cost(24, 2048))) == (0, 24), "three of four sequences a block"
    assert _took(_cut(2048, _cost(16, 2048))) == (0, 16), "two sequences, the smallest block that fills the card"


def test_head_ranges_come_after_whole_sequences_and_tokens_only_after_the_smallest_block_that_fills_the_card():
    assert _cut(2048, 1, sms=40)["fill"] == 10
    assert _took(_cut(2048, _cost(16, 2048) - 1)) == (W, 16), "the filling block, in windows"
    assert _took(_cut(5000, _cost(16, 3 * W))) == (3 * W, 16), "the most whole windows of it that fit"
    #: one window of the filling block does not fit: below the fill bound, whole sequences, then a range of one's heads
    assert _took(_cut(2048, _cost(8, W))) == (W, 8)
    assert _took(_cut(2048, _cost(5, W))) == (W, 5)
    assert not _cut(2048, _cost(1, W) - 1)["served"], "one window of one write head is the least"
    #: one sequence: a range of its heads down to the fill bound, 3 write heads on 12 SMs at 4 CTAs a head
    one = dict(batch=1, heads=8, sms=12)
    assert _cut(2048, 1, **one)["fill"] == 3
    assert _took(_cut(2048, _cost(5, 2048), **one)) == (0, 5), "a range of the one sequence's heads"
    assert _took(_cut(2048, _cost(3, 2048) - 1, **one)) == (W, 3), "tokens past the fill bound"


def test_a_card_the_calls_heads_cannot_fill_is_cut_by_tokens_not_heads():
    cut = _cut(2048, _cost(32, W), sms=4000)
    assert cut["fill"] == 1000 and _took(cut) == (W, 0)


def test_no_block_is_below_the_fill_bound_unless_one_window_of_the_filling_block_does_not_fit():
    fill, smallest = 10, 16
    seen = set()
    least, most = _cost(1, W), _cost(32, 4 * W)
    for limit in [*range(least - 1, most, (most - least) // 97), most]:
        cut = _cut(4 * W, limit)
        if not cut["served"]:
            assert limit < least
            continue
        block = cut["heads"] or 32
        seen.add((block, cut["tokens"]))
        if cut["tokens"] == 0:
            assert block >= fill, "a call cut by heads alone holds the fill bound"
        elif block < fill:
            assert cut["tokens"] == W and limit < _cost(smallest, W), "below the bound only past a window of it"
        else:
            assert block == smallest, "tokens only at the smallest block that fills the card"
        assert _cost(block, cut["tokens"] or 4 * W) <= limit, "the step fits"
    assert {block for block, _ in seen} >= {32, 24, 16}, "the sweep reaches every whole-sequence cut"


def test_every_cut_the_memory_handle_makes_is_a_plan_that_covers_each_write_head_and_token_once():
    batch, heads = 4, 8
    limits = [_cost(n, t) for n in (1, 5, 8, 16, 24, 32) for t in (W, 2 * W, 4 * W)]
    cuts = [(length, limit, _cut(length, limit)) for length in (W, 2_500, 4 * W) for limit in limits]
    cuts = [(length, limit, cut) for length, limit, cut in cuts if cut["served"]]
    plans = _planned([(length, cut["tokens"], cut["heads"], batch, heads) for length, _, cut in cuts])
    for (length, _, cut), plan in zip(cuts, plans, strict=True):
        assert plan.steps >= 1, "a cut is served by a plan"
        covered = [(b, h) for block in plan.blocks()
                   for b in range(*block.batch) for h in range(*block.heads)]
        assert covered == [(b, h) for b in range(batch) for h in range(heads)]
        assert plan.bounds()[0][0] == 0 and plan.bounds()[-1][1] == length
        assert all(end - start == plan.tokens for start, end in plan.bounds()[:-1])
        assert plan.tokens % W == 0 or plan.steps == 1


@pytest.mark.parametrize("suffix", ["7,2,64,1,1,16", "2,2,64,2,0,16", "2,2,64,0,0,48",
                                    "34,2,64,1,1,16", "2,2,64,1,1,16,16,16,16,16"])
def test_step_refuses_invalid_groups_masks_and_aligned_widths(suffix):
    run = subprocess.run([str(TOOL), "--step", f"1024,1024,1,{suffix}"],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 1 and "invalid carry shape" in run.stderr


def test_step_refuses_a_size_that_would_wrap_its_byte_count():
    run = subprocess.run([str(TOOL), "--step", "2147483647,1024,1,4000000000,500000000,128,15,15,256,256,256,256"],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 1 and "int64 bytes" in run.stderr


def test_memory_handle_forwards_the_budget_and_all_read_terms(monkeypatch):
    from fsla.segmentation import SegmentContext, step_bytes

    class Planner:
        @staticmethod
        def fsla_step_policy(*args):
            assert args == (1, [16, 128], [1, 2], 18, 6, 40, 2, 777, 1234567)
            return [W, 3]

        @staticmethod
        def fsla_step_bytes(*args):
            assert args == (1, [16, 128], [1, 2], 18, 6, 40, 33)
            return [111, 222]

    monkeypatch.setattr("fsla.ops._ext.extension", Planner)
    monkeypatch.setattr("fsla.ops._ext.device_index", lambda device: device.index)
    context = SegmentContext((16, 128), (1, 2), 2, 3, 3, 40, torch.device("cuda:1"), 777)
    assert fsla.max_memory(1234567)(context) == SegmentPolicy(max_tokens=W, max_heads=3)
    assert step_bytes(context, 33) == (111, 222)


# --- on a card --------------------------------------------------------------------

@pytest.mark.cuda
@_ON_A_CARD
def test_the_librarys_plan_on_the_card_is_the_cases_at_the_cards_window_and_its_refusal_names_the_window():
    from fsla.ops.window import window_of

    window = window_of()
    scale = lambda n: None if n is None else n * window // W  # noqa: E731
    for length, maximum, steps, tokens, _ in CASES:
        plan = fsla.segment_plan(scale(length), SegmentPolicy(max_tokens=scale(maximum), max_heads=3), batch=2, heads=4)
        assert (plan.steps, plan.tokens, plan.block_sequences, plan.block_heads) == (steps, scale(tokens), 1, 3)
    for batch, heads, most, blocks in HEAD_CASES:
        plan = fsla.segment_plan(300, SegmentPolicy(max_heads=most), batch=batch, heads=heads)
        assert [(b.batch, b.heads) for b in plan.blocks()] == blocks
    with pytest.raises(RuntimeError, match=rf"the window is {window} tokens") as refused:
        fsla.segment_plan(3 * window, SegmentPolicy(max_tokens=window - 1), batch=1, heads=1)
    assert f"maximum of {window - 1}" in str(refused.value)


def _host_planner(monkeypatch, *, window=64, fill=2):
    """Call the production plan_tool at a chosen window instead of asking a GPU."""
    import fsla.segmentation as seg

    def plan(length, policy, batch, heads, _window):
        made, = _planned([(length, policy.max_tokens, policy.max_heads, batch, heads)], window=window)
        if made.steps == 0:
            raise RuntimeError(f"the window is {window} tokens")
        return made

    def size(context, length):
        step = _step(length, 1, heads=context.batch * context.write_heads, widths=context.widths,
                     read_terms=context.read_terms, masks=context.masked, channels=context.value_width)
        return step["workspace"], step["inputs"]

    monkeypatch.setattr(seg, "_plan", plan)
    monkeypatch.setattr(seg, "step_bytes", size)
    monkeypatch.setattr(seg, "_fill_heads", lambda _: fill)


@pytest.mark.parametrize("order", [fsla.TokenFirst, fsla.HeadFirst])
@pytest.mark.parametrize("retained", [False, True])
@pytest.mark.parametrize("most", [1, 4, 6])
def test_binding_execution_traverses_in_order_and_selects_once(monkeypatch, order, retained, most):
    from fsla.segmentation import _observe_execution

    _host_planner(monkeypatch)
    layer = _host_layer(heads=2, read_terms=2)
    x = torch.randn(3, 129, 32)
    expected = []
    monkeypatch.setattr("fsla.layer.prefill", _stand_in(expected))
    with torch.no_grad():
        reference = layer(x)[0]
    calls, contexts, projections = [], [], []
    choice = order(max_heads=most, max_tokens=65)
    layer.execution = lambda c: contexts.append(c) or choice
    state = layer.new_state(3, "cpu") if retained else None
    original, project = layer._prefill_step, layer._project

    def step(part, weights, state, decay):
        calls.append((part.storage_offset(), weights.route_W.storage_offset()))
        return original(part, weights, state, decay)

    def output(part, dtype):
        projections.append(tuple(part.shape))
        return project(part, dtype)

    monkeypatch.setattr(layer, "_prefill_step", step)
    monkeypatch.setattr(layer, "_project", output)
    with torch.no_grad(), _observe_execution() as records:
        result, after = layer(x, continuation=fsla.LayerContinuation(state))
    context, = contexts
    record, = records
    assert record.context == context and record.strategy == choice
    assert context.output == "full" and context.stateful == retained
    assert context.length == 129 and context.read_terms == 2
    assert context.capability == (0, 0) and context.multiprocessors == 0
    assert context.logical_widths == _HOST_WIDTHS and context.hidden_width == 32
    assert record.working_memory_bytes == choice.working_memory_bytes(context)
    plan = record.plan
    assert plan.bounds() == [(0, 64), (64, 128), (128, 129)]
    visits = ([(b, i) for b in plan.blocks() for i, _ in plan.bounds()] if order is fsla.HeadFirst else
              [(b, i) for i, _ in plan.bounds() for b in plan.blocks()])
    assert calls == [(x[b.batch[0], i].storage_offset(), layer.route_W[b.heads[0]].storage_offset()) for b, i in visits]
    assert projections == ([(3, 129, 128)] if order is fsla.HeadFirst else [(3, 64, 128)] * 2 + [(3, 1, 128)])
    torch.testing.assert_close(result, reference, rtol=2 ** -7, atol=2 ** -7)
    assert after.state is state
    if retained:
        assert (state._plane == 3).all()
    calls.clear()
    projections.clear()
    with torch.no_grad():
        y, _ = layer._prefill(x, None, None)
    assert len(contexts) == 2 and contexts[-1].output == "projected" and not projections
    assert y.shape == (3, 129, 2, 64)


def test_migration_and_rejected_choices_precede_any_projection_or_mutation(monkeypatch):
    _host_planner(monkeypatch)
    with pytest.raises(TypeError, match="either"):
        fsla.FSLA(_routing(), hidden_size=32, num_heads=2, segments=None, execution=fsla.default_execution)
    with pytest.raises(TypeError, match="callable"):
        fsla.FSLA(_routing(), hidden_size=32, num_heads=2, execution=fsla.Unsegmented())
    layer = _host_layer()
    x = torch.randn(1, 65, 32)
    state = layer.new_state(1, "cpu")
    state._plane.fill_(7)
    monkeypatch.setattr(layer, "_produce", lambda *args, **kwargs: pytest.fail("producer ran"))
    for choice, error in [(None, TypeError), (SegmentPolicy(), TypeError), (fsla.TokenFirst(63), fsla.InfeasibleStrategy)]:
        layer.execution = lambda context, choice=choice: choice
        with pytest.raises(error):
            layer(x, fsla.LayerContinuation(state))
        assert (state._plane == 7).all()
    layer.execution = fsla.default_execution
    with pytest.raises(ValueError, match="continuation state"):
        layer(x.expand(2, -1, -1), fsla.LayerContinuation(state))
    assert (state._plane == 7).all()
    with pytest.raises(fsla.InfeasibleStrategy, match="positive length"):
        layer(x[:, :0])
    with pytest.raises(dataclasses.FrozenInstanceError):
        layer._execution_context(x, stateful=False, output="full").length = 1
    for invalid in [0, -1, True, 1.5]:
        with pytest.raises(ValueError):
            fsla.TokenFirst(invalid)
        with pytest.raises(ValueError):
            fsla.HeadFirst(invalid)


def test_live_decode_never_calls_the_execution_selector(monkeypatch):
    layer = _host_layer()
    layer.execution = lambda _: pytest.fail("selected on decode")
    monkeypatch.setattr(layer, "_step", lambda x, state: x)
    state = layer.new_state(1, "cpu")
    _, after = layer(torch.randn(1, 1, 32), fsla.LayerContinuation(state))
    assert after.state is state and layer.last_execution_backend == "decode"


def test_padded_peak_includes_the_op_planes_and_counts_shared_mask_storage_only_once(monkeypatch):
    _host_planner(monkeypatch)
    term = fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax()))
    read = fsla.RoutingTerm((fsla.tied(), fsla.softmax()))
    layer = fsla.FSLA(fsla.Routing(topology=(13, 35), write=term, read=(read,)), hidden_size=32, num_heads=2, d_v=35)
    x = torch.empty(2, 33, 32, dtype=torch.bfloat16)
    full = layer._execution_context(x, stateful=False, output="full")
    assert (full.logical_value_width, full.value_width, full.stored_value_width) == (35, 40, 64)
    assert full.widths == (16, 64) and full.aliased_mask_digits == 16
    assert full.state_bytes_per_head == layer.new_state(2, "cpu")._plane.nbytes // 4
    base = _step(33, 1, heads=4, widths=full.widths, masks=full.masked, read_terms=1, channels=40)
    total = base["workspace"] + base["inputs"] - 4 * 64 * 16 // 8 + 4 + 4 * 64 * 41 * 4
    whole = fsla.Unsegmented()
    assert whole.working_memory_bytes(full) == total + 4 * 64 * 40 * 2
    assert whole.working_memory_bytes(dataclasses.replace(full, output="projected")) == total
    assert whole.working_memory_bytes(dataclasses.replace(full, stateful=True)) == whole.working_memory_bytes(full)


def test_budget_checks_whole_length_even_when_one_split_window_is_too_large(monkeypatch):
    _host_planner(monkeypatch)
    layer = fsla.FSLA(_routing(widths=(64, 64)), hidden_size=32, num_heads=4)
    x = torch.empty(1, 129, 32, dtype=torch.bfloat16)
    c = dataclasses.replace(layer._execution_context(x, stateful=False, output="full"), window=64)
    limit = fsla.HeadFirst(1).working_memory_bytes(c)
    assert fsla.HeadFirst(1, 64).working_memory_bytes(c) > limit
    assert fsla.TokenFirst(64, 1).working_memory_bytes(c) > limit
    assert fsla.max_memory(limit)(c) == fsla.HeadFirst(1)
    with pytest.raises(fsla.InfeasibleStrategy, match=f"requiring {limit} bytes"):
        fsla.max_memory(limit - 1)(c)
    assert fsla.max_memory(fsla.Unsegmented().working_memory_bytes(c))(c) == fsla.Unsegmented()


def test_budget_prefers_a_filling_full_span_then_longest_filling_split_and_head_first_on_ties(monkeypatch):
    _host_planner(monkeypatch)
    layer = _host_layer()
    x = torch.empty(1, 256, 32, dtype=torch.bfloat16)
    c = dataclasses.replace(layer._execution_context(x, stateful=True, output="projected"), window=64)
    for best in (fsla.HeadFirst(3), fsla.HeadFirst(2), fsla.HeadFirst(2, 192), fsla.HeadFirst(2, 128)):
        assert fsla.max_memory(best.working_memory_bytes(c))(c) == best
    full = dataclasses.replace(c, output="full")
    token = fsla.TokenFirst(128, 2)
    limit = token.working_memory_bytes(full)
    assert fsla.HeadFirst(2, 128).working_memory_bytes(full) > limit
    assert fsla.max_memory(limit)(full) == token


def test_estimates_reject_unrepresentable_lengths_and_reference_arithmetic(monkeypatch):
    from fsla.segmentation import _fill_heads

    layer = _host_layer()
    context = layer._execution_context(torch.empty(1, 8, 32), stateful=False, output="projected")
    with pytest.raises(fsla.InfeasibleStrategy, match="signed int32"):
        fsla.Unsegmented().working_memory_bytes(dataclasses.replace(context, length=2**31 - 1))
    with pytest.raises(fsla.InfeasibleStrategy, match="FP64"):
        fsla.Unsegmented().working_memory_bytes(dataclasses.replace(context, input_dtype=torch.float64))
    with pytest.raises(fsla.InfeasibleStrategy, match="prefill window"):
        fsla.max_memory(1)(context)

    def unsupported():
        raise RuntimeError("unsupported device")

    monkeypatch.setattr("fsla.ops._ext.extension", unsupported)
    with pytest.raises(fsla.InfeasibleStrategy, match="unsupported device"):
        _fill_heads(context)


def test_selector_failure_preserves_state(monkeypatch):
    layer = _host_layer()
    state = layer.new_state(1, "cpu")
    state._plane.fill_(11)

    def reject(context):
        raise ValueError("request refused")

    layer.execution = reject
    monkeypatch.setattr(layer, "_produce", lambda *args, **kwargs: pytest.fail("producer ran"))
    with pytest.raises(ValueError, match="request refused"):
        layer(torch.randn(1, 5, 32), continuation=fsla.LayerContinuation(state))
    assert (state._plane == 11).all()
