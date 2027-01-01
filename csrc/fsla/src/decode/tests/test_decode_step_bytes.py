# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A decoded token's state bytes and per-head scratch (docs/specs/kernels/decode.md).
Each written leaf has one depositor at every grid size. The other leaves keep their entry bytes.
After the last CTA finishes, another token can use the same joint rows and arrival counts.
"""
from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from fsla_devtools.compare import assert_slots_close

from csrc.fsla.src.decode.tests.oracle_pair import Call, reference
from tests.oracle.tolerances import (
    DECODE_PAIR_ATOL,
    DECODE_PAIR_RTOL,
    DECODE_POWER_OF_TWO_MASS,
    DECODE_STATE,
    DECODE_Y,
    TRAINING_GRADIENT,
    assert_oracle_pair,
    projected_readout_reference,
)

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="the decode step is a CUDA kernel"),
]

#: the one-step cells at d_v 64 (the step's cases: their widths, live digits and declared orders)
STEPS = (
    "decode-alt-k16-256x256-carried-h2-s7201",
    "decode-alt-k4-64x64-carried-h2-s7202",
    "decode-dense-16x16-carried-h2-s7203",
    "decode-w.zero.zero-r.zero.zero-16x16-carried-h2-s7204",
    "decode-w.k2.dense.k3.dense-r.dense.k2.dense.k5-16x16x16x16-carried-h2-s7205",
    "decode-w.dense.k3-r.dense.dense-16x64-carried-o01-h2-s7206",
    "decode-w.k4.dense-r.zero.zero-64x64-carried-h2-s7207",
    "decode-w.zero.zero-r.dense.k4-64x64-carried-o01-h2-s7208",
    "decode-w.k5-r.k40-256-carried-h2-s7209",
    "decode-w.k3.k5-r.k7.k2-64x64-carried-h2-s7210",
    "decode-w.k2.dense.k4-r.dense.k3.dense-16x32x16-carried-h2-s7211",
)
#: the grouped cells at G 4 and 8, d_v 64 (heads alike, each its draw, heads disagreeing, nothing read)
GROUPED = (
    "decode-alt-k16-256x256-q4-carried-h2-s7221",
    "decode-alt-k16-256x256-q8-carried-h2-s7221",
    "decode-w.k2.dense.k3.dense-r.dense.k2.dense.k5-r.k3.dense.k2.dense-16x16x16x16-q4-carried-o1230-h2-s7222",
    "decode-w.k2.dense.k3.dense-r.dense.k2.dense.k5-r.k3.dense.k2.dense-16x16x16x16-q8-carried-o1230-h2-s7222",
    "decode-w.k4.dense-r.dense.k4-r.k4.dense-64x64-q4-carried-o10-h2-s7223",
    "decode-w.k4.dense-r.dense.k4-r.k4.dense-64x64-q8-carried-o10-h2-s7223",
    "decode-w.k4.dense-r.zero.zero-64x64-q4-carried-o10-h2-s7224",
    "decode-w.k4.dense-r.zero.zero-64x64-q8-carried-o10-h2-s7224",
    "decode-w.k3.k5-r.k7.k2-64x64-q4-carried-o10-h2-s7225",
    "decode-w.k3.k5-r.k7.k2-64x64-q8-carried-o10-h2-s7225",
)
#: three sequences of the step's cases, the plane under every forced CTA count
CTA_COUNTS = (
    "decode-alt-k16-256x256-carried-h2-s7231",
    "decode-w.k3.k5-r.k7.k2-64x64-carried-h2-s7232",
    "decode-w.k2.dense.k3.dense-r.dense.k2.dense.k5-16x16x16x16-carried-h2-s7233",
    "decode-w.k4.dense-r.dense.k4-r.k4.dense-64x64-q4-carried-o10-h2-s7234",
    "decode-w.k4.dense-r.dense.k4-r.k4.dense-64x64-q8-carried-o10-h2-s7234",
)


def _step(name):
    from measure.cells import by_name
    from measure.cells.decode import step

    return step(by_name(name))


def _launch(routes, values, state):
    from fsla.ops import decode as decode_ops

    descriptor, held, plane = decode_ops.prepare(routes, values, state)
    return decode_ops.build_launch(descriptor, routes, values, plane, held), held


def _reference_step(routes, values, state, entry):
    return reference(Call(routes.topology, [(routes, values)], state, entry))


def _check_readout_pair(left, right, oracle, *, weight=None):
    rule, reference_, cell = DECODE_Y, oracle, None
    if weight is not None:
        reference_, cell = projected_readout_reference(oracle, rule, None, weight)
        rule = TRAINING_GRADIENT
    assert_oracle_pair(left, right, reference_, rule=rule, cell=cell, what="decode readouts",
                       pair_atol=DECODE_PAIR_ATOL + DECODE_PAIR_RTOL * right.double().abs())


@pytest.mark.parametrize("name", [STEPS[0], *GROUPED[:2]])
def test_decode_refuses_prefill_rows_and_misaligned_views_before_updating(name):
    from fsla.ops import decode as decode_ops
    from fsla.state_format import bytes_equal

    routes, values, state = _step(name)
    launch, _ = _launch(routes, values, state)
    entry = launch.state_plane.clone()
    for side in ("read", "write"):
        rows, *rest = getattr(launch, side)
        padded = rows.new_full((*rows.shape[:-2], 64, rows.shape[-1]), 173)
        padded[..., :1, :].copy_(rows)
        view = rows.new_empty(rows.numel() + 64)[64:].view_as(rows)
        for invalid, message in ((padded, f"decode {side} needs"), (view, "128-byte alignment")):
            with pytest.raises(RuntimeError, match=message):
                decode_ops.step(replace(launch, **{side: (invalid, *rest)}), ctas=1)
            assert bytes_equal(launch.state_plane, entry)


def test_raw_decode_rejects_overlapping_views_before_writing():
    from fsla.ops._ext import extension
    from fsla.ops.constants import READOUT_EPS
    from fsla.state_format import bytes_equal

    launch, held = _launch(*_step("decode-dense-16x16-carried-h2-s7203"))
    inputs = launch
    entry = inputs.state_plane.clone()
    arena = torch.zeros_like(held.joint)
    counter = arena.view(torch.int32).flatten()[4:4 + held.arrivals.numel()]
    out = torch.empty_like(inputs.v)

    def run(output, joint, arrivals):
        extension().decode(output, inputs.state_plane, joint, arrivals, list(inputs.read), list(inputs.write),
                           list(inputs.read_scale), list(inputs.write_scale), inputs.v, READOUT_EPS, 7,
                           list(launch.descriptor.words), False)

    with pytest.raises(RuntimeError, match="arrivals overlaps decode joint"):
        run(out, arena, counter)
    with pytest.raises(RuntimeError, match="output overlaps decode values"):
        run(inputs.v, held.joint, held.arrivals)
    with pytest.raises(RuntimeError, match="state overlaps decode output"):
        run(inputs.state_plane.flatten().view(torch.bfloat16)[:out.numel()].view_as(out), held.joint, held.arrivals)
    assert bytes_equal(inputs.state_plane, entry)
    assert not torch.count_nonzero(arena)

    # Adjacent buffers in a single allocation are disjoint.
    storage = torch.zeros(held.joint.numel() + held.arrivals.numel(), device=out.device, dtype=torch.float32)
    run(out, storage[:held.joint.numel()].view_as(held.joint), storage[held.joint.numel():].view(torch.int32))
    assert not torch.count_nonzero(storage)


def test_stamp_rows_require_an_aligned_pair():
    from fsla.ops._ext import extension

    ops = extension()
    storage = torch.zeros(257, dtype=torch.int32, device="cuda")
    try:
        with pytest.raises(RuntimeError, match="8-byte aligned"):
            ops.fsla_trace_bind(storage[1:].view(-1, 2))
        ops.fsla_trace_bind(storage[:-1].view(-1, 2))
    finally:
        ops.fsla_trace_reset()


@pytest.mark.parametrize("exponent", [125, 126, 127])
@pytest.mark.parametrize("width", [32, 128])
def test_large_joint_mass_preserves_the_quotient(exponent, width):
    """A single matching leaf has equal numerator and mass on both decode join paths."""
    import fsla
    from fsla.operands.factors import RouteFactors
    from fsla.topology import Topology

    topology = Topology((16,))
    row = torch.zeros((1, 1, 1, 16), device="cuda")
    row[..., 0] = 1
    routes = RouteFactors.from_levels(topology, (row * 2.0**(exponent - 63),), (row * 2.0**63,), decode=True)
    values = torch.ones((1, 1, 1, width), dtype=torch.bfloat16, device="cuda")
    state = fsla.dense_state(topology, batch=1, write_heads=1, d_v=width, device=values.device)
    y, _ = fsla.decode_step(routes, values, state)
    torch.testing.assert_close(y, values, rtol=0, atol=0)


@pytest.mark.parametrize("exponent", [0, -30, 30])
@pytest.mark.parametrize("width", [32, 96, 128])
def test_digit_scaling_preserves_small_coefficients(exponent, width):
    """Four matching one-hot levels give unit joint mass even when one coefficient is tiny."""
    import fsla
    from fsla.operands.factors import RouteFactors
    from fsla.topology import Topology

    topology = Topology((16,) * 4)
    row = torch.zeros((1, 1, 1, 16), device="cuda")
    row[..., 0] = 1
    routes = RouteFactors.from_levels(topology, (row * 2.0**-exponent,) * 4, (row * 2.0**exponent,) * 4, decode=True)
    values = torch.ones((1, 1, 1, width), dtype=torch.bfloat16, device="cuda")
    state = fsla.dense_state(topology, batch=1, write_heads=1, d_v=width, device=values.device)
    expected, cells = _reference_step(routes, values, state, state.materialize().double())
    y, _ = fsla.decode_step(routes, values, state)
    actual = state.materialize()
    assert_slots_close(actual, expected["state"], rule=DECODE_STATE, cell=cells["state"], what="scaled decode state")
    assert_slots_close(actual[..., -1], expected["state"][..., -1], rule=DECODE_POWER_OF_TWO_MASS, what="scaled decode mass")
    assert torch.equal(y, expected["y"].bfloat16())


@pytest.mark.parametrize("width", range(72, 129, 8))
def test_wide_step_matches_the_same_channels_in_narrow_pages(width):
    """Each 32-channel exponent belongs to its own group. Decode the same leaves in two narrower states."""
    import fsla
    from fsla.state_format import decode_pages
    from measure.cells import by_name
    from measure.cells.decode import seed, step

    # Several overlapping read and write sets, with different scales for each group.
    cell = replace(by_name("decode-w.k3.k5-r.k7.k2-64x64-q4-carried-o10-h2-s7225"), dv=width)
    routes, values, state = step(cell)
    device = values.device
    entry = state.materialize()

    def narrow(start, end):
        part = fsla.dense_state(routes.topology, order=state.format.order, batch=cell.B, write_heads=cell.H,
                                d_v=end - start, device=device)
        seed(part, torch.cat((entry[..., start:end], entry[..., -1:]), dim=-1))
        return part

    states = (state, narrow(0, 64), narrow(64, width))
    scale = torch.exp2((torch.arange(width, device=device) // 32 * 5).float()).bfloat16()

    def pages(state):
        return decode_pages(state._plane, state.format.DV)

    for token in (values * scale, -values * scale * 0.25):
        reference_, _ = _reference_step(routes, token, state, state.materialize().double())
        wide, first, last = [fsla.decode_step(routes, v.contiguous(), state)[0]
                             for v, state in zip((token, token[..., :64], token[..., 64:]), states, strict=True)]
        _check_readout_pair(wide, torch.cat((first, last), dim=-1), reference_["y"])
        full, low, high = map(pages, states)
        assert torch.equal(full[..., :64], low[..., :-1])
        assert torch.equal(full[..., 64:], high)
        assert torch.equal(full[..., -1], low[..., -1])
        assert not torch.count_nonzero(full[..., width:-1])
        assert torch.count_nonzero(wide[..., 64:])


@pytest.mark.parametrize("width", [32, 64, 96, 128])
@pytest.mark.parametrize("ctas", [1, 4])
def test_read_only_negative_endpoint(width, ctas):
    """The first two pages contribute to the read. Only the third page receives a write."""
    import fsla
    from fsla.operands.factors import RouteFactors
    from fsla.ops import decode as decode_ops
    from fsla.topology import Topology

    topology = Topology((64,))
    row = torch.zeros((1, 1, 1, 64), device="cuda")
    row[..., :32] = 1
    weight = (2 - 2.0**-22) * 2.0**63
    routes = RouteFactors.from_levels(topology, (torch.zeros_like(row),), (row * weight,), decode=True)
    values = torch.full((1, 1, 1, width), -2.0**64, dtype=torch.bfloat16, device="cuda")
    state = fsla.dense_state(topology, batch=1, write_heads=1, d_v=width, device=values.device)
    fsla.decode_step(routes, values, state)
    before = state._plane.clone()
    assert torch.all(state.materialize()[..., :32, :-1] == -weight * 2.0**64)

    other = torch.zeros_like(row)
    other[..., 32] = 1
    read = RouteFactors.from_levels(topology, (row * 2.0**-64,), (other,), decode=True)
    launch, _ = _launch(read, torch.zeros_like(values), state)
    y = decode_ops.step(launch, ctas=ctas)
    assert torch.equal(state._plane[:, :2], before[:, :2])
    assert not torch.equal(state._plane[:, 2], before[:, 2])
    # The 32 equal deposits have joint mass near 32, so adding eps leaves the BF16 quotient unchanged.
    assert torch.equal(y, values)


@pytest.mark.parametrize("ctas", [1, 2])
def test_zero_write_scale_preserves_page_bytes_and_full_read(ctas):
    """Live write digits still select the full read when their scale is zero."""
    import fsla
    from fsla.operands.factors import RouteFactors
    from fsla.ops import decode as decode_ops
    from fsla.state_format import EXP_AT, bytes_equal, encode_pages, page_layout
    from fsla.topology import Topology

    topology = Topology((32,))
    row = torch.zeros((1, 1, 1, 32), device="cuda")
    row[..., 1] = 1
    write = row.clone()
    write[..., 0] = 1
    routes = RouteFactors.from_levels(topology, (row,), (write,), decode=True)
    values = torch.ones((1, 1, 1, 32), dtype=torch.bfloat16, device="cuda")
    state = fsla.dense_state(topology, batch=1, write_heads=1, d_v=32, device=values.device)
    launch, _ = _launch(routes, values, state)
    launch = replace(launch, write_scale=(torch.zeros_like(launch.write_scale[0]),))

    # Leaf zero rounds to zero mantissas at exponent -126. Re-encoding it would change that byte to zero.
    # Leaf one's second channel needs the low byte of its mantissa to survive the read.
    pages = torch.zeros((1, 2, 16, 33), dtype=torch.float32)
    pages[0, 0, 0, 0] = 2.0**-128
    pages[0, 0, 0, -1] = 2.0**-100
    pages[0, 0, 1, 0] = 256
    pages[0, 0, 1, 1] = 2.0**-7
    pages[0, 0, 1, -1] = 1
    entry = encode_pages(pages)
    assert entry[0, 0, page_layout(32).tail(0) + EXP_AT] == 0x82
    launch.state_plane.copy_(entry)
    y = decode_ops.step(launch, ctas=ctas)
    assert bytes_equal(launch.state_plane.cpu(), entry)
    assert y[0, 0, 0, 1].item() == 2.0**-7


def test_a_leaf_not_written_keeps_its_bytes():
    """The step stores only the leaves the write side touches: every other leaf's bytes are the entry's, exactly."""
    import fsla
    from fsla.state_format import decode_pages

    routes, values, state = _step("decode-alt-k4-64x64-carried-h2-s7202")
    before = state._entry(routes, d_v=64).clone()
    fsla.decode_step(routes, values, state)
    after = decode_pages(state._entry(routes, d_v=64), 64)
    entry = decode_pages(before, 64)
    write = routes.dequantized()[1]
    live = [(w.reshape(-1, w.shape[-1]) != 0) for w in write]
    written = (live[0][:, :, None] & live[1][:, None, :]).reshape(live[0].shape[0], -1, 16)
    assert torch.equal(after[~written], entry[~written])
    assert not torch.equal(after[written], entry[written]), "the nonzero deposit must change state"


@pytest.mark.parametrize("name", CTA_COUNTS)
def test_the_state_is_the_same_bytes_under_every_cta_count(name):
    """A leaf has one depositing lane group whatever CTAs visit its head, so the plane is byte-identical."""
    import fsla
    from fsla.ops import decode as decode_ops
    from fsla.state_format import bytes_equal

    planes = []
    for ctas in (None, 1, 3, 7, 200):
        routes, values, state = _step(name)
        if ctas is None:
            fsla.decode_step(routes, values, state)
        else:
            launch, _ = _launch(routes, values, state)
            decode_ops.step(launch, ctas=ctas)
        planes.append(state._entry(routes, d_v=64).clone())
    for plane in planes[1:]:
        assert bytes_equal(plane, planes[0])


@pytest.mark.parametrize("name", STEPS + GROUPED)
def test_joint_rows_and_arrivals_are_reusable_after_each_step(name):
    import fsla

    routes, values, state = _step(name)
    _, held = _launch(routes, values, state)
    for _ in range(2):
        y, advanced = fsla.decode_step(routes, values, state)
        assert advanced is state
        assert y.shape == values.shape and y.dtype == values.dtype
        assert torch.isfinite(y).all()
        assert _launch(routes, values, state)[1] is held
        assert not torch.count_nonzero(held.arrivals)
        assert not torch.count_nonzero(held.joint)


@pytest.mark.parametrize("width", [24, 64, 72, 96, 104, 128])
def test_repeated_visits_and_split_heads(width):
    """Exercise slot reuse and both ways of finishing a head from the same entry bytes."""
    from fsla.ops import decode as decode_ops
    from measure.cells import by_name
    from measure.cells.decode import step

    cell = replace(by_name("decode-dense-16x16-carried-h2-s7203"), dv=width)
    routes, values, state = step(cell)
    launch, held = _launch(routes, values, state)
    plane = launch.state_plane
    entry = plane.clone()
    # One CTA visits both whole heads. With three CTAs the middle CTA crosses the head boundary.
    reference_, _ = _reference_step(routes, values, state, state.materialize().double())
    whole = decode_ops.step(launch, ctas=1)
    expected = plane.clone()
    for _ in range(2):
        plane.copy_(entry)
        split = decode_ops.step(launch, ctas=3)
        assert torch.equal(plane, expected)
        _check_readout_pair(split, whole, reference_["y"])
        assert not torch.count_nonzero(held.joint)
        assert not torch.count_nonzero(held.arrivals)


@pytest.mark.parametrize("width", [24, 64, 72, 96, 104, 128])
def test_walk_with_one_piece_in_the_last_batch(width):
    """A final batch of one piece must still retire both pending copies."""
    from fsla.ops import decode as decode_ops
    from measure.cells import by_name
    from measure.cells.decode import step

    cell = replace(by_name("decode-dense-16x16x16x16-q4-carried-h4-s7433"), dv=width)
    routes, values, state = step(cell)
    launch, _ = _launch(routes, values, state)
    plane = launch.state_plane
    entry = plane.clone()
    # 128 CTAs per head give each of the 16 warps exactly 32 leaves, a full batch.
    decode_ops.step(launch, ctas=128 * cell.B * cell.H)
    expected = plane.clone()
    plane.copy_(entry)
    # Choose a cut where some warps have one extra piece and others still have a full batch.
    per_head = 121 if width > 64 else 114
    decode_ops.step(launch, ctas=per_head * cell.B * cell.H)
    assert torch.equal(plane, expected)


@pytest.mark.parametrize("whole_heads", [False, True], ids=["split", "whole"])
@pytest.mark.parametrize("projected", [False, True], ids=["step", "layer"])
@pytest.mark.parametrize("width", [45, 64, 71, 101, 128])
@torch.no_grad()
def test_decode_graph_replays_a_chain(projected, width, whole_heads, monkeypatch):
    """State bytes always match. A single CTA per head also fixes the output reduction order."""
    from functools import partial

    import fsla
    from fsla.ops import decode as decode_ops
    from fsla.ops.produce import produce_decode

    torch.manual_seed(7433)
    routing = fsla.Routing(widths=(16, 32), write=fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax())),
                           read=(fsla.RoutingTerm((fsla.softmax(), fsla.entmax(1.5))),) * 2)
    layer = fsla.FSLA(routing, hidden_size=256, num_heads=2, d_v=width).cuda().eval()
    if whole_heads:
        monkeypatch.setattr(decode_ops, "step", partial(decode_ops.step, ctas=layer.num_heads))
    tokens = torch.randn(6, 1, 1, 256, device="cuda", dtype=torch.bfloat16)
    replay = layer.new_state(1, tokens.device)
    eager = layer.new_state(1, tokens.device)
    token = tokens[0].clone()

    def produce(x):
        return produce_decode(x, routing, layer._weights(x))

    if projected:
        def call():
            y, continuation = layer(token, continuation=fsla.LayerContinuation(state=replay))
            assert continuation.state is replay
            return y
    else:
        routes, values = produce(token)

        def call():
            return fsla.decode_step(routes, values, replay)[0]

    # Warm the scratch and descriptors before capture, then restore the empty plane.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
        replay._plane.zero_()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = call()

    for x in tokens:
        given, v = produce(x)
        # An ordinary stream-ordered call also checks the layer's producer-to-step dependency.
        if not whole_heads:
            reference_, _ = _reference_step(given, v, eager, eager.materialize().double())
        expected, _ = fsla.decode_step(given, v, eager)
        if projected:
            expected = layer.o_proj.project(expected.flatten(2))
            token.copy_(x)
        else:
            for target, source in zip(routes.tensors(), given.tensors(), strict=True):
                target.copy_(source)
            values.copy_(v)
        graph.replay()
        if whole_heads:
            assert torch.equal(actual, expected)
        else:
            # Concurrent CTAs can add their FP32 partials to the joint row in either order.
            _check_readout_pair(actual, expected, reference_["y"], weight=layer.o_proj.weight if projected else None)
        assert torch.equal(replay._plane, eager._plane)
