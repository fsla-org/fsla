"""THE OP ON ONE SEGMENT, AND THE LAYER'S SEGMENTS.

`fsla.prefill` runs the prefill call over the segment it is handed, building its own descriptor and workspace, and
continues the state it is handed; the layer cuts a call into the head blocks and token steps of its strategy's
plan, so its projections are bounded with the op. Graded here: the op against the fp64 oracle per slot, and a segmented
call against the whole call, over token steps (short first segments among them), head blocks of whole sequences and of a
range of one sequence's heads, stateless and on views of the caller's state, and the refusal of a plan no split can serve
(docs/specs/interface/op.md section 4.2).

Whole-window cuts preserve the intra and carry partition. Check both paths against the same FP64 recurrence,
then check the tighter difference due to state storage, BF16 publication and output rounding
(docs/guides/testing.md#segmented-prefill).
"""
from __future__ import annotations

import dataclasses

import pytest
import torch
from fsla_devtools.compare import assert_slots_close

import fsla
from fsla.execution.context import context_of
from fsla.execution.geometry import _shape
from fsla.operands.quant import ScaledBlock, plane_major
from fsla.ops.produce import produce_prefill
from fsla.ops.window import window_of
from fsla.oracle.naive import naive_fsla
from fsla.state_format import bytes_equal
from tests.integration.segmentation import publication_error
from tests.oracle.cells import chunked_prefill_cells, prefill_readout_cell, prefill_state_from_magnitudes, state_quantum
from tests.oracle.chunked import recurrence
from tests.oracle.tolerances import (
    PREFILL_READOUT,
    PREFILL_STATE,
    TRAINING_GRADIENT,
    assert_oracle_pair,
    projected_readout_reference,
    segmented_readout_distance,
)

pytestmark = [pytest.mark.cuda,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="the prefill kernels are CUDA")]

WIDTHS = (256, 256)


def _routing() -> fsla.Routing:
    return fsla.Routing(widths=tuple(WIDTHS[:2]), write=fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax())),
                        read=(fsla.RoutingTerm((fsla.softmax(), fsla.entmax(1.5))),))


def _layer(hidden: int = 64, heads: int = 2, **kwargs) -> fsla.FSLA:
    torch.manual_seed(0)
    return fsla.FSLA(_routing(), hidden_size=hidden, num_heads=heads, d_v=64, **kwargs)


def _bundles(tokens: int, heads: int = 2):
    layer = _layer(heads=heads).cuda().eval()
    with torch.no_grad():
        #: the shipped producer (the fused kernel): the torch composition's solve is not a kernel every line builds
        x = torch.randn(1, tokens, 64, device="cuda", dtype=torch.bfloat16)
        routes, _values, masks, _density = produce_prefill(x, layer.routing, layer._weights(x))
        values = torch.randn(1, tokens, heads, 64, device="cuda", dtype=torch.bfloat16)
    return routes, values, masks


@pytest.mark.parametrize("tokens", [17, 40, 65])
def test_only_real_tokens_contribute_to_the_carry_fold(tokens):
    """Every input contributes one unit of mass and one in each value channel to the first leaf.
    A nonzero bias would route a zero input there too. The layer must request inert extra positions."""
    term = fsla.RoutingTerm((fsla.entmax(2.0), fsla.entmax(2.0)), gain=False)
    routing = fsla.Routing(widths=(16, 16), write=term, read=(term,), bias=True)
    layer = fsla.FSLA(routing, hidden_size=64, num_heads=1, d_v=64).cuda().eval()
    with torch.no_grad():
        layer.route_W.zero_()
        layer.route_bias.zero_()
        layer.route_bias[:, ::16] = 4
        layer.v_proj.weight.zero_()
        layer.v_proj.weight[:, 0] = 1
        x = torch.ones(1, tokens, 64, device="cuda", dtype=torch.bfloat16)
        state = layer.new_state(1, x.device)
        out, after = layer._prefill(x, state, output="projected")
    assert after is state and out.shape == (1, tokens, 1, 64)
    leaves = state.materialize()
    assert not leaves[:, :, 1:].any()
    torch.testing.assert_close(leaves[:, :, 0], torch.full_like(leaves[:, :, 0], tokens))


def _cut_masks(masks, span: slice):
    """One stretch of a call's masks: the token-packed words of the stretch, whole 32-token words (a window is); an
    absent (dense) entry stays absent."""
    first, last = span.start // 32, -(-span.stop // 32)
    cut = lambda m: None if m is None else m[:, :, first:last].contiguous()  # noqa: E731
    return fsla.Masks(masks.consumer, tuple(tuple(cut(m) for m in term) for term in masks.read),
                      tuple(cut(m) for m in masks.write))


def _cut_block(block: ScaledBlock, span: slice) -> ScaledBlock:
    """One stretch of tokens of a level-side: its rows re-tiled from the stretch, its scales sliced."""
    return ScaledBlock(data=plane_major(block.rows()[:, span]), scale=block.scale[:, :, span].contiguous(), form=block.form,
                       width=block.width)


def _cut(routes, span: slice):
    """One stretch of tokens of a bundle: every level-side's."""
    return dataclasses.replace(routes, read=tuple(_cut_block(b, span) for b in routes.read),
                               write=tuple(_cut_block(b, span) for b in routes.write))


@torch.no_grad()
def test_direct_ops_reject_strided_operands_without_repacking():
    from fsla.ops.produce import produce_decode

    term = fsla.RoutingTerm((fsla.entmax(),))
    layer = fsla.FSLA(fsla.Routing((16,), term, (term,)), hidden_size=64, num_heads=2).cuda().eval()
    x = torch.randn(2, 64, 64, dtype=torch.bfloat16, device="cuda")
    state = layer.new_state(2, x.device)
    routes, v, masks, density = produce_prefill(x, layer.routing, layer._weights(x))

    def strided(t):
        return torch.stack((t, t), dim=-1)[..., 0]

    scale = routes.read[0].scale
    shifted = scale.new_empty(scale.numel() + 1)[1:].view_as(scale)
    with pytest.raises(ValueError, match="16-byte alignment"):
        dataclasses.replace(routes.read[0], scale=shifted)
    with pytest.raises(ValueError, match="prefill values must be contiguous"):
        fsla.prefill(routes, strided(v), masks, density, state=state)
    with pytest.raises(ValueError, match="contiguous"):
        fsla.prefill(routes, v, masks, strided(density), state=state)
    mask = masks.write[0]
    offset = mask.new_zeros(mask.numel() + 1)[1:].view_as(mask)
    with pytest.raises(ValueError, match="prefill mask must have a 16-byte aligned base"):
        fsla.prefill(routes, v, dataclasses.replace(masks, write=(offset,)), density, state=state)
    routes, v = produce_decode(x[:, :1], layer.routing, layer._weights(x))
    with pytest.raises(RuntimeError, match="contiguous"):
        fsla.decode_step(routes, strided(v), state)
    assert not state._plane.any()


def test_the_op_matches_the_fp64_oracle_per_slot():
    routes, values, masks = _bundles(2 * window_of())
    with torch.no_grad():
        y, state = fsla.prefill(routes, values, masks, fsla.density_of_masks(routes, masks))
    assert state is None and tuple(y.shape) == (1, 2 * window_of(), 2, 64)
    _, write = routes.dequantized()
    ref = naive_fsla(
        values.double(),
        tuple(r.double() for r in routes.dequantized()[0]),
        tuple(w.double() for w in write),
        routes.topology,
        None,
    )[0]
    assert_slots_close(y.double(), ref, rule=PREFILL_READOUT, what="prefill readout",
                       cell=prefill_readout_cell(routes, values, ref))


#: a call of four windows cut at these windows: a short first segment of one window, then the rest; three windows then
#: one; two short segments then the rest
_SPLITS = [(1,), (3,), (1, 2)]


def _windowed_reference(routes, values, window):
    """Retain FP64 prefixes and magnitude planes for the boundary checks."""
    read, write = routes.dequantized()
    widths = routes.topology.widths
    parts, prefixes, entry, magnitude = [], {}, None, None
    for start in range(0, routes.tokens, window):
        stop = start + window
        span = slice(start, stop)
        levels = tuple(r[:, span] for r in read), tuple(w[:, span] for w in write)
        part = recurrence(values[:, span], *levels, widths, entry=entry)
        parts.append(part.y())
        entry = part.state
        if stop < routes.tokens:
            magnitude = recurrence(values[:, span].double().abs(), *levels, widths, entry=magnitude).state
            prefixes[stop] = (entry, prefill_state_from_magnitudes(entry, magnitude))
    return torch.cat(parts, dim=1), prefixes


@pytest.mark.parametrize("splits", _SPLITS, ids=lambda splits: "-".join(map(str, splits)))
@torch.no_grad()
def test_segments_carried_through_a_state_are_the_whole_call(splits):
    """Observe every affected window's prefix without inserting extra stores into either call."""
    W = window_of()
    routes, values, masks = _bundles(4 * W)
    bounds = [0, *(k * W for k in splits), 4 * W]

    def fresh():
        return fsla.dense_state(routes.topology, batch=routes.batch, write_heads=routes.write_heads,
                                d_v=values.shape[-1], device=routes.device)

    def run(start, stop, state):
        span = slice(start, stop)
        r, m = _cut(routes, span), _cut_masks(masks, span)
        return fsla.prefill(r, values[:, span], m, fsla.density_of_masks(r, m), state=state)

    whole, _ = fsla.prefill(routes, values, masks, fsla.density_of_masks(routes, masks))
    upstream = torch.zeros_like(whole, dtype=torch.float64)
    ref, prefixes = _windowed_reference(routes, values, W)
    state, parts, stores = fresh(), [], []
    for start, stop in zip(bounds, bounds[1:]):
        if start:
            stores.append(state.materialize())
            for t in range(start, stop, W):
                span = slice(t, t + W)
                # Replay prefixes on independent state. Inside a segment the split path also reads a live accumulator.
                live = run(0, t, fresh())[1].materialize()
                split = stores[-1] if t == start else run(start, t, state.clone())[1].materialize()
                _check_prefix_state(live, split, stores[:-1] if t == start else stores, *prefixes[t])
                read, _ = _cut(routes, span).dequantized()
                upstream[:, span] = publication_error(live, split, reloaded=t == start, read=read, output=whole[:, span])
        y, state = run(start, stop, state)
        parts.append(y)

    segmented = torch.cat(parts, dim=1)
    pair = prefill_readout_cell(routes, values, ref, upstream=upstream)
    # Both oracle checks use the unmodified FP64 rule. Only the pair check includes the publication difference.
    anchor = dataclasses.replace(pair, upstream_atol=0.0)
    assert_oracle_pair(whole, segmented, ref, rule=PREFILL_READOUT, what="segmented prefill", cell=anchor,
                       pair_atol=segmented_readout_distance(ref, pair))


def _check_prefix_state(whole, split, earlier, reference, cell):
    """Check each prefix independently before using it to bound the readout difference."""
    split_cell = dataclasses.replace(cell, upstream_atol=cell.upstream_atol + store_rounding(earlier))
    assert_oracle_pair(whole, split, reference, rule=PREFILL_STATE, cell=cell,
                       other_reference=reference, other_cell=split_cell, what="segmented prefix state")


def store_rounding(states) -> torch.Tensor:
    """The declared store's rounding of each of ``states`` (twice its s24 quantum a leaf-channel, `state_quantum`), summed:
    what states stored at those points move a later state by, the state being a sum."""
    return sum(2.0 * state_quantum(s) for s in states)


#: the policies a call of 2 sequences of 4 heads is cut by: token steps, whole sequences a block, a range of one sequence's
#: heads a block, and both axes at once
_POLICIES = [
    lambda w: fsla.HeadFirst(max_tokens=2 * w),
    lambda w: fsla.HeadFirst(max_heads=4),
    lambda w: fsla.HeadFirst(max_heads=3),
    lambda w: fsla.HeadFirst(max_tokens=w, max_heads=1),
    lambda w: fsla.TokenFirst(max_tokens=w, max_heads=3),
]


def _layer_oracle(layer, x, entry=None):
    routes, values, _, _ = produce_prefill(x, layer.routing, layer._weights(x))
    read, write = routes.dequantized()
    results = recurrence(values, read, write, routes.topology.widths, entry=entry)
    y = results.y()
    return y, results.state, chunked_prefill_cells(read, write, values, y, results.state, entry, routes.read_terms)


def _check_layer_output(layer, x, whole, segmented):
    readout, _, cells = _layer_oracle(layer, x)
    ref, cell = projected_readout_reference(readout, PREFILL_READOUT, cells["y"], layer.o_proj.weight)
    assert_oracle_pair(whole, segmented, ref, rule=TRAINING_GRADIENT, cell=cell, what="projected layer")


@torch.no_grad()
def test_projected_views_replay_into_a_packed_logical_result():
    """Exercise both a final one-head block and the one-token tail of a second range."""
    layer = _layer(heads=3, execution=lambda c: fsla.TokenFirst(max_tokens=c.window, max_heads=2)).cuda().eval()
    x = torch.randn(2, window_of() + 1, 64, device="cuda", dtype=torch.bfloat16)
    expected, _ = layer._prefill(x, None, output="projected")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y, _ = layer._prefill(x, None, output="projected")
    assert y.is_contiguous() and y.untyped_storage().nbytes() == y.nbytes
    graph.replay()
    ref, _, cells = _layer_oracle(layer, x)
    assert_oracle_pair(expected, y, ref, rule=PREFILL_READOUT, cell=cells["y"], what="projected views replay")
    x.zero_()
    graph.replay()
    assert not y.any()


@pytest.mark.parametrize("policy", _POLICIES)
def test_a_segmented_layer_matches_the_whole_call(policy):
    layer = _layer(heads=4, execution=lambda _: fsla.HeadFirst()).cuda().eval()
    x = torch.randn(2, 4 * window_of(), 64, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        whole, whole_cont = layer(x)
    assert whole_cont.state is None
    layer.execution = lambda context: policy(context.window)
    with torch.no_grad():
        segmented, cont = layer(x)
    assert cont.state is None, "a stateless call hands no state back, however it is cut"
    with torch.no_grad():
        _check_layer_output(layer, x, whole, segmented)


@pytest.mark.parametrize("policy", _POLICIES)
def test_a_stateful_segmented_call_leaves_the_whole_calls_state(policy):
    """Head blocks run on views of the caller's state, bound to the whole call first, so the segmented call's state is the
    whole call's; a continuation after it, on the whole state, is the whole call's continuation."""
    layer = _layer(heads=4, execution=lambda _: fsla.HeadFirst()).cuda().eval()
    x = torch.randn(2, 4 * window_of(), 64, device="cuda", dtype=torch.bfloat16)
    more = torch.randn(2, window_of(), 64, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        _, whole = layer(x, continuation=fsla.LayerContinuation(state=layer.new_state(2, "cuda")))
        entry_whole = whole.state.materialize().double()
        y_whole, whole = layer(more, continuation=whole)
        layer.execution = lambda context: policy(context.window)
        context = context_of(layer, x, stateful=True, output="full")
        plan = _shape(context, layer.execution(context))
        _, segmented = layer(x, continuation=fsla.LayerContinuation(state=layer.new_state(2, "cuda")))
        layer.execution = lambda _: fsla.HeadFirst()
        entry_segmented = segmented.state.materialize().double()
        y_segmented, segmented = layer(more, continuation=segmented)
        #: the states the segmented call stores between its token steps, as the whole call over each step's prefix stores them
        steps = [layer(x[:, :k * plan.tokens], continuation=fsla.LayerContinuation(state=layer.new_state(2, "cuda")))[1]
                 for k in range(1, plan.steps)]
        _, entry_ref, entry_cells = _layer_oracle(layer, x)
        earlier = store_rounding([step.state.materialize() for step in steps])
        split_cell = dataclasses.replace(entry_cells["state"], upstream_atol=entry_cells["state"].upstream_atol + earlier)
        assert_oracle_pair(entry_whole, entry_segmented, entry_ref, rule=PREFILL_STATE, cell=entry_cells["state"],
                           other_reference=entry_ref, other_cell=split_cell, what="segmented call entry state")

        r0, s0, c0 = _layer_oracle(layer, more, entry_whole)
        r1, s1, c1 = _layer_oracle(layer, more, entry_segmented)
        a, b = whole.state.materialize(), segmented.state.materialize()
        assert_oracle_pair(a, b, s0, rule=PREFILL_STATE, cell=c0["state"], other_reference=s1, other_cell=c1["state"],
                           what="continued state")
        output0, projected0 = projected_readout_reference(r0, PREFILL_READOUT, c0["y"], layer.o_proj.weight)
        output1, projected1 = projected_readout_reference(r1, PREFILL_READOUT, c1["y"], layer.o_proj.weight)
        assert_oracle_pair(y_whole, y_segmented, output0, rule=TRAINING_GRADIENT, cell=projected0,
                           other_reference=output1, other_cell=projected1, what="continued output")


def test_the_memory_handle_can_select_a_head_block_without_any_temporary_state():
    layer = _layer(heads=4, execution=lambda _: fsla.HeadFirst()).cuda().eval()
    x = torch.randn(2, 2 * window_of(), 64, device="cuda", dtype=torch.bfloat16)
    context = context_of(layer, x, stateful=False, output="full")
    # The dense intermediate state is larger than the one-head whole-prompt estimate.
    limit = fsla.working_memory_bytes(context, fsla.HeadFirst(1))
    assert fsla.working_memory_bytes(context, fsla.HeadFirst(1, window_of())) > limit
    layer.execution = fsla.maximize_tokens_within_budget(limit)
    plan = _shape(context, layer.execution(context))
    assert (plan.steps, plan.block_sequences, plan.block_heads) == (1, 1, 1)
    with torch.no_grad():
        segmented, _ = layer(x)
        layer.execution = lambda _: fsla.HeadFirst()
        whole, _ = layer(x)
        _check_layer_output(layer, x, whole, segmented)


def test_the_memory_handle_can_cut_heads_for_a_single_partial_tile():
    """A short step needs one tile of one head at minimum, even when the card could run more heads."""
    from fsla.execution.memory import step_bytes

    layer = _layer(heads=4).cuda().eval()
    x = torch.empty(1, 17, 64, device="cuda", dtype=torch.bfloat16)
    one = dataclasses.replace(context_of(layer, x, stateful=False, output="full"), write_heads=1)
    assert step_bytes(one, 17) == step_bytes(one, 64)
    context = context_of(layer, x, stateful=False, output="full")
    limit = fsla.working_memory_bytes(context, fsla.HeadFirst(1))
    assert limit > sum(step_bytes(one, 64))
    layer.execution = fsla.maximize_tokens_within_budget(limit)
    plan = _shape(context, layer.execution(context))
    assert plan.bounds(context.length) == [(0, 17)] and plan.block_heads == 1
    assert len(plan.blocks(context.batch, context.write_heads)) == 4
    layer.execution = fsla.maximize_tokens_within_budget(limit - 1)
    with pytest.raises(RuntimeError, match=rf"fits {limit - 1} working bytes"):
        layer.execution(context)


def test_a_maximum_below_one_window_is_refused_before_anything_runs_when_the_sequence_must_be_split():
    """A split sits on a window boundary, so a sequence longer than a maximum that is below one window has no plan: the planner
    refuses it, naming the window, before the producer or any kernel. A sequence no longer than the maximum is one step."""
    layer = _layer(execution=lambda c: fsla.HeadFirst(max_tokens=c.window - 1, max_heads=1)).cuda().eval()
    with torch.no_grad(), pytest.raises(RuntimeError, match=rf"the window is {window_of()} tokens"):
        layer(torch.randn(2, 3 * window_of(), 64, device="cuda", dtype=torch.bfloat16))
    short = torch.empty(2, window_of() - 1, 64, device="cuda", dtype=torch.bfloat16)
    context = context_of(layer, short, stateful=False, output="full")
    assert _shape(context, layer.execution(context)).steps == 1


@pytest.mark.parametrize("order", [fsla.HeadFirst, fsla.TokenFirst])
@pytest.mark.parametrize("retained", [False, True])
@pytest.mark.parametrize("output", ["full", "projected"])
@torch.no_grad()
def test_peak_of_live_carry_operands_and_assembly(monkeypatch, order, retained, output):
    """Compare requested bytes while the actual prefill allocations coexist, independent of caching or GEMM scratch."""
    from fsla.ops.carry import output_planes, scale_products
    from fsla.ops.prefill import _build_workspace

    window = window_of()
    strategy = order(max_heads=1, max_tokens=window)
    layer = _layer(execution=lambda _: strategy).cuda().eval()
    x = torch.randn(2, window + 17, 64, device="cuda", dtype=torch.bfloat16)
    context = context_of(layer, x, stateful=retained, output=output)
    budget = fsla.working_memory_bytes(context, strategy)
    state = layer.new_state(x.shape[0], x.device) if retained else None
    observed = []

    def requested():
        return torch.cuda.memory_stats(x.device)["requested_bytes.all.current"]

    def allocations(routes, values, masks, density, *, state, out, order=None):
        workspace = _build_workspace(routes, masks)
        products = scale_products(routes)
        joint = output_planes(routes, values)
        observed.append(requested() - initial)
        assert workspace.nbytes and density.nbytes and len(products) == len(joint) == 2
        return out.zero_()

    monkeypatch.setattr("fsla.execution.prefill._prefill_into", allocations)
    initial = requested()
    layer._prefill(x, state, output=output)
    initial = requested()
    observed.clear()
    result, _ = layer._prefill(x, state, output=output)
    if output == "full" and order is fsla.HeadFirst:
        vectors = context.batch * context.length * context.write_heads * context.value_width * 2
        observed.append(result.nbytes + vectors)
    assert max(observed) == budget


@pytest.mark.parametrize("order", [fsla.HeadFirst, fsla.TokenFirst])
@pytest.mark.parametrize("singleton", [False, True])
@torch.no_grad()
def test_sliced_hidden_states_match_packed_steps_and_continuation(monkeypatch, order, singleton):
    """Both traversals see gaps across sequences, a clipped final range and a nonzero batch origin."""
    from fsla.execution import prefill
    from fsla.ops import produce

    torch.manual_seed(7)
    window = window_of()
    batch, length, hidden = 4, window + 17, 64
    choice = order(max_tokens=window, max_heads=1 if singleton else 2)
    term = fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax()))
    routing = fsla.Routing(widths=(16, 16), write=term, read=(term,))
    layer = fsla.FSLA(routing, hidden_size=hidden, num_heads=1, d_v=16, execution=lambda _: choice).cuda().eval()
    pitch = (length + 2) * hidden + int(singleton)
    storage = torch.full((batch + 1, pitch), torch.nan, dtype=torch.bfloat16, device="cuda")
    x = storage[1:, hidden:(length + 1) * hidden].view(batch, length, hidden).normal_()
    fresh = layer.new_state(batch, x.device)
    # Only input preparation changes. Capture what both producers actually handed to each step.
    steps = []
    run = prefill._prefill_into

    def observe(routes, values, masks, density, *, state, out, order=None):
        steps.append((routes, values, masks, density, state.clone(), out))
        return run(routes, values, masks, density, state=state, out=out, order=order)

    monkeypatch.setattr(prefill, "_prefill_into", observe)
    pack = produce._inputs
    with monkeypatch.context() as control:
        control.setattr(produce, "_inputs", lambda part, w: pack(part.clone(memory_format=torch.contiguous_format), w))
        expected, after = layer._prefill(x, fresh.clone(), output="projected")
    packed = steps.copy()
    steps.clear()
    actual, state = layer._prefill(x, fresh, output="projected")
    assert state is fresh
    assert bytes_equal(state._plane, after._plane)
    # One intra term, zero incoming state. Only the continuation can reorder nonzero carry adds.
    assert torch.equal(actual[:, :window], expected[:, :window])
    tail_rows = 0
    for left, right in zip(packed, steps, strict=True):
        routes, values, masks, density, before, y = left
        other, v, other_masks, d, entry, result = right
        assert y.shape == result.shape
        assert torch.equal(v, values) and torch.equal(d, density)
        assert bytes_equal(before._plane, entry._plane)
        for a, b in zip((*routes.read, *routes.write), (*other.read, *other.write), strict=True):
            assert torch.equal(a.data, b.data) and torch.equal(a.scale, b.scale)
        for a, b in zip(masks.tensors(), other_masks.tensors(), strict=True):
            assert torch.equal(a, b)
        if y.shape[1] == window:
            continue
        tail_rows += y.shape[0] * y.shape[1]
        _check_continued_readout(routes, values, before, y, result)
    assert tail_rows == batch * (length - window)


@pytest.mark.parametrize("operation,heads", [("prefill", 1), ("prefill", None), ("clone", None), ("materialize", None)])
@torch.no_grad()
def test_stream_handoff_protects_state_backing(monkeypatch, operation, heads):
    """Dropping a continuation on another stream protects both the plane and views of it."""
    from tests.integration.stream_discipline import allocator_pressure

    term = fsla.RoutingTerm((fsla.softmax(), fsla.softmax()))
    layer = fsla.FSLA(fsla.Routing(widths=(16, 16), write=term, read=(term,)), hidden_size=64,
                      num_heads=2, d_v=32, execution=lambda _: fsla.HeadFirst(max_heads=heads)).cuda().eval()
    x = torch.randn(2, 65, 64, device="cuda", dtype=torch.bfloat16)
    state = layer.new_state(2, x.device)
    layer(x, fsla.LayerContinuation(state))

    def read(source):
        if operation == "clone":
            return source.clone()._plane
        if operation == "materialize":
            return source.materialize()
        return layer(x, fsla.LayerContinuation(source))[0]

    expected = read(state.clone())
    base = state._plane.untyped_storage().data_ptr()
    recorded = []
    record = torch.Tensor.record_stream

    def observe(tensor, stream):
        if tensor.untyped_storage().data_ptr() == base:
            recorded.append(stream)
        return record(tensor, stream)

    monkeypatch.setattr(torch.Tensor, "record_stream", observe)
    reader = torch.cuda.Stream()
    reader.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(reader):
        torch.cuda._sleep(5_000_000)
        actual = read(state)
    del state
    allocator_pressure()
    torch.cuda.current_stream().wait_stream(reader)
    assert reader in recorded
    if operation == "prefill":
        torch.testing.assert_close(actual, expected)
    else:
        assert bytes_equal(actual, expected)


def _check_continued_readout(routes, values, before, packed, sliced):
    """Anchor both orders to the same FP64 result. Their distance is bounded by the sum of their slot errors."""
    valid = slice(0, packed.shape[1])
    routes, values = _cut(routes, valid), values[:, valid]
    read, write = routes.dequantized()
    initial = before.materialize().double()
    ref, _ = naive_fsla(values.double(), read, write, routes.topology, None, initial_state=initial)
    cell = prefill_readout_cell(routes, values, ref, initial)
    assert_oracle_pair(packed, sliced, ref, rule=PREFILL_READOUT, cell=cell, what="continued readout")
