# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S CONTRACT AT ITS BOUNDARY (docs/specs/interface/two-contracts.md), on a card: the call takes its descriptor's
strict shape -- each level at its aligned width (the producer's, `fsla.topology.padded_level_width`) -- and refuses
a value width off the kernel's 8-channel piece by name before any launch.

Symbols: ``B`` batch, ``T`` tokens, ``H`` read terms, ``H_w`` write heads, ``d_v`` value channels."""
from __future__ import annotations

import re
from contextlib import contextmanager

import pytest
import torch

pytestmark = pytest.mark.cuda


@contextmanager
def _invalid_operand(match):
    """A bad operand must be rejected at the call boundary."""
    try:
        yield
    except (RuntimeError, ValueError) as error:
        assert re.search(match, str(error)), str(error)
    else:
        pytest.fail("carry accepted an invalid operand")


def _bundle(logical, d_v, *, shape=(1, 64, 1), live=None, empty_prefix=0):
    """A bundle of the given batch, token and write-head counts with aligned routing levels. `live` keeps that many
    digits a row of each level it names a count for, the rest exact zeros."""
    import fsla
    from fsla.operands.factors import RouteFactors
    from fsla.topology import Topology

    gen = torch.Generator(device="cuda").manual_seed(0)
    B, T, H = shape

    def level(width, kept):
        rows = torch.rand(B, T, H, width, device="cuda", generator=gen).softmax(-1)
        if kept is None:
            return rows
        return rows * (rows >= rows.topk(kept, -1).values[..., -1:])

    def levels():
        return [level(w, k) for w, k in zip(logical, live or (None,) * len(logical), strict=True)]

    read, write = levels(), levels()
    if empty_prefix:
        for rows in write:
            rows[:, :empty_prefix].zero_()
    routes = RouteFactors.from_levels(Topology(logical), read, write)
    values = torch.randn(B, T, H, d_v, device="cuda", generator=gen).to(torch.bfloat16)
    masks, density = fsla.masks_and_density(routes)
    return routes, values, masks, density


def _launch(routes, values, masks, density):
    """Carry over the call, its descriptor the call's own."""
    from fsla.ops.carry import carry
    from tests.descriptors import call_descriptor

    carry(routes, values, masks, density, call_descriptor(routes, values, serving="carry"))


def test_each_write_head_owns_consecutive_token_rows():
    """Each batch and head writes a distinct channel. The first window has no prior writes."""
    from fsla.ops.carry import carry
    from fsla.ops.window import window_of
    from tests.descriptors import call_descriptor

    window = window_of()
    batch, heads, channels = 2, 3, 40
    routes, values, masks, density = _bundle((16, 16), channels, shape=(batch, 2 * window, heads))
    markers = torch.eye(batch * heads, channels, device=values.device, dtype=values.dtype)
    markers = markers.reshape(batch, heads, channels)
    values.copy_(markers[:, None])
    num, den = carry(routes, values, masks, density, call_descriptor(routes, values, serving="carry"))
    assert num.shape == (batch, heads, 2 * window, channels) and num.is_contiguous()
    assert den.shape == (batch, heads, 2 * window) and den.is_contiguous()
    assert not num[:, :, :window].count_nonzero() and not den[:, :, :window].count_nonzero()
    assert (den[:, :, window:] > 0).all()
    assert torch.equal(num[:, :, window:] > 0, markers.bool().unsqueeze(2).expand(-1, -1, window, -1))


def test_empty_middle_fold_preserves_mass_in_the_last_interval():
    """All writes go to the last interval, followed by two windows with no writes."""
    from fsla_devtools.compare import assert_slots_close

    import fsla
    from csrc.fsla.src.carry.tests import oracle_pair
    from fsla.operands.factors import RouteFactors
    from fsla.ops.window import window_of
    from fsla.topology import Topology
    from tests.oracle.tolerances import CARRY_DEN, CARRY_NUM, CARRY_STATE

    window = window_of()
    tokens = 2 * window + 64
    top = Topology((128,))
    read = torch.zeros(1, tokens, 1, 128, device="cuda")
    read[..., 112] = 1
    write = torch.zeros_like(read)
    write[:, :window, :, 112] = 1
    routes = RouteFactors.from_levels(top, [read], [write])
    values = torch.ones(1, tokens, 1, 8, device="cuda", dtype=torch.bfloat16)
    state = fsla.dense_state(top, batch=1, write_heads=1, d_v=8, device=values.device)
    call = oracle_pair.Call(routes, values, *fsla.masks_and_density(routes), entry=state, carried=False)
    got = oracle_pair.subject(call)
    want, cells = oracle_pair.reference(call)
    for slot, rule in (("num", CARRY_NUM), ("den", CARRY_DEN), ("state", CARRY_STATE)):
        assert_slots_close(got[slot], want[slot], rule=rule, what=slot, cell=cells[slot])


def test_a_bundle_of_unpadded_logical_widths_runs_at_its_aligned_widths():
    """The levels 24 and 16 digits wide are written at 32 and 16 (the bundle's aligned topology), the widths the carry's
    descriptor states: the call runs."""
    routes, values, masks, density = _bundle((24, 16), 32)
    _launch(routes, values, masks, density)
    torch.cuda.synchronize()


def test_carry_accepts_native_prefill_rows_across_a_window_tail():
    """Feed the producer's mixed-width, tied, two-term output directly to carry."""
    from fsla.ops.produce import produce_prefill
    from fsla.ops.window import window_of
    from fsla.routing.types import entmax, softmax, tied
    from tests.oracle.producer_inputs import biased_layer

    layer, routing = biased_layer((13, 35), (entmax(1.5), softmax()),
                                  ((tied(), entmax(2.0)), (softmax(), entmax(1.5))),
                                  hidden=72, heads=2, d_v=40, seed=53)
    window = window_of()
    with torch.no_grad():
        x = torch.randn(2, window + 17, 72, device="cuda", dtype=torch.bfloat16)
        routes, values, masks, density = produce_prefill(x, routing, layer._weights(x), whole_tiles=True)
        assert routes.tokens == window + 64
        for blocks, planes in ((routes.write, 2), (routes.read, 4)):
            for block, width in zip(blocks, (16, 64), strict=True):
                assert block.data.shape == (2, planes, routes.tokens, width)
                assert not block.data[:, :, window + 17:].count_nonzero()
        _launch(routes, values, masks, density)
        torch.cuda.synchronize()


@pytest.mark.parametrize("channels", [32, 64])
def test_a_sparse_call_of_several_windows_runs(channels):
    """One CTA's call that reuses every ring: three windows, a sparse level over a dense one, so the box holds many
    execution tiles whose lists differ."""
    from fsla.ops.window import window_of

    window = window_of()
    routes, values, masks, density = _bundle((32, 16), channels, shape=(1, 3 * window, 1), live=(2, None))
    _launch(routes, values, masks, density)
    torch.cuda.synchronize()


@pytest.mark.parametrize(("logical", "channels", "live"), [
    pytest.param((256,), 8, (None,), id="implicit-single-level"),
    pytest.param((128, 16), 24, (2, 2), id="two-halves"),
    pytest.param((16, 16, 16), 64, (2, None, 2), id="short-lists"),
    pytest.param((16, 16, 16, 16), 72, (2, 2, 2, 2), id="two-passes"),
    pytest.param((32, 16), 128, (None, None), id="repeated-list"),
])
def test_schedule_retires_empty_full_and_partial_windows(logical, channels, live):
    """All workers must retire each generation before recycling the ring."""
    from fsla.ops.window import window_of

    window = window_of()
    bundle = _bundle(logical, channels, shape=(1, 2 * window + 64, 1), live=live,
                     empty_prefix=window if live[0] else 0)
    _launch(*bundle)
    torch.cuda.synchronize()


@pytest.mark.parametrize(("logical", "live", "tail", "empty_first"), [
    pytest.param((64, 64), (None, None), 0, False, id="dense"),
    pytest.param((16, 16, 16), (4, None, 4), 0, False, id="sparse"),
    pytest.param((16, 16, 16), (2, None, 2), 64, False, id="sparse-short-last-window"),
    pytest.param((32, 16), (1, 1), 0, True, id="empty-first-window"),
])
def test_the_state_crosses_windows_as_the_oracles_does(logical, live, tail, empty_first):
    """A carried call of three windows, or of two and one row tile, leaves the oracle's state, under the rule the
    carry's oracle arms are held to: each window folds onto what the one before it left."""
    from fsla_devtools.compare import assert_slots_close

    import fsla
    from csrc.fsla.src.carry.tests import oracle_pair
    from fsla.ops.window import window_of
    from measure.cells.decode import seed
    from tests.oracle.tolerances import CARRY_STATE

    tokens = 2 * window_of() + (tail or window_of())
    routes, values, masks, density = _bundle(logical, 64, shape=(1, tokens, 1), live=live,
                                            empty_prefix=window_of() if empty_first else 0)
    entry = fsla.dense_state(routes.topology, batch=1, write_heads=1, d_v=64, device=values.device)
    gen = torch.Generator(device="cuda").manual_seed(1)
    seed(entry, torch.rand(1, *entry.shape[2:], device="cuda", generator=gen))
    call = oracle_pair.Call(routes=routes, values=values, masks=masks, density=density, entry=entry, carried=True)
    got = oracle_pair.subject(call)
    want, cells = oracle_pair.reference(call)
    assert_slots_close(got["state"], want["state"], rule=CARRY_STATE, what="the state after the last window",
                       cell=cells["state"])


@pytest.mark.parametrize(("widths", "sparse", "channels"), [((32, 32), False, 64), ((16, 16, 16), True, 40)])
def test_continuation_matches_whole_carry(widths, sparse, channels):
    """Integer updates survive each store exactly. Read the first exit in place, then into a distinct plane."""
    from fsla_devtools.compare import assert_slots_close

    import fsla
    from csrc.fsla.src.carry.tests import oracle_pair
    from fsla.operands.factors import RouteFactors
    from fsla.ops.carry import carry
    from fsla.ops.window import window_of
    from fsla.topology import Topology
    from tests.descriptors import call_descriptor
    from tests.oracle.tolerances import CARRY_DEN, CARRY_NUM, CARRY_STATE

    window = window_of()
    tokens = 2 * window + 64
    topology = Topology(widths)
    t = torch.arange(tokens, device="cuda")
    levels = []
    stride = 1
    for width in widths:
        x = torch.ones(1, tokens, 1, width, device="cuda")
        if sparse:
            x.zero_().scatter_(-1, ((t // stride) % width).view(1, tokens, 1, 1), 1)
        levels.append(x)
        stride *= width
    values = ((t[:, None] + torch.arange(channels, device="cuda")) % 7 - 3).bfloat16().view(1, tokens, 1, channels)

    def bundle(start, stop):
        rows = [x[:, start:stop] for x in levels]
        routes = RouteFactors.from_levels(topology, rows, rows)
        return routes, values[:, start:stop], *fsla.masks_and_density(routes)

    state = fsla.dense_state(topology, batch=1, write_heads=1, d_v=channels, device=values.device)
    call = oracle_pair.Call(*bundle(0, tokens), entry=state, carried=False)
    whole = oracle_pair.subject(call)
    want, cells = oracle_pair.reference(call)
    for slot, rule in (("num", CARRY_NUM), ("den", CARRY_DEN), ("state", CARRY_STATE)):
        assert_slots_close(whole[slot], want[slot], rule=rule, what=slot, cell=cells[slot])

    for start, stop in ((0, window), (window, 2 * window), (2 * window, tokens)):
        routes, part, masks, density = bundle(start, stop)
        output = state if stop < tokens else state.clone()
        if output is not state:
            output._plane.zero_()
        num, den = carry(routes, part, masks, density, call_descriptor(routes, part, state, serving="carry"),
                         state_in=state._plane if start else None, state_out=output._plane)
        assert torch.equal(num.transpose(1, 2), whole["num"][:, start:stop])
        assert torch.equal(den.transpose(1, 2), whole["den"][:, start:stop])
        state = output
    assert torch.equal(state.materialize(), whole["state"])


@pytest.mark.parametrize("live", [(1, 1), (None, None)], ids=["sparse-read", "dense-read"])
@pytest.mark.parametrize("channels", [32, 64])
def test_read_only_windows_preserve_full_precision_mass(live, channels):
    """Readout must preserve the unrounded mass columns across every window."""
    import fsla
    from fsla.ops.carry import carry
    from fsla.ops.window import window_of
    from measure.cells.decode import seed
    from tests.descriptors import call_descriptor

    tokens = 2 * window_of() + 64
    routes, values, masks, density = _bundle((32, 32), channels, shape=(1, tokens, 1), live=live, empty_prefix=tokens)
    state = fsla.dense_state(routes.topology, batch=1, write_heads=1, d_v=channels, device=values.device)
    entry = torch.zeros(1, *state.shape[2:], device=values.device)
    entry[..., -1] = 1 + torch.arange(entry.shape[1], device=values.device) * 2.0**-19
    seed(state, entry)
    _, den = carry(routes, values, masks, density, call_descriptor(routes, values, state, serving="carry"),
                   state_in=state._plane, state_out=state._plane)
    assert (den > 0).all()
    assert torch.equal(state.materialize()[0, 0, :, -1], entry[0, :, -1])


@pytest.mark.parametrize("widths", [(16,), (32,), (64,), (32, 32), (16, 16, 16, 16)])
def test_result_ready_survives_repeated_input_port_reuse(widths):
    """Exercise one, two and four K=16 steps, including input parity wraps within a stripe."""
    from fsla_devtools.compare import assert_slots_close

    import fsla
    from csrc.fsla.src.carry.tests import oracle_pair
    from fsla.ops.window import window_of
    from measure.cells.decode import seed
    from tests.oracle.tolerances import CARRY_DEN, CARRY_NUM

    tokens = window_of() if len(widths) == 2 else 192
    bundle = _bundle(widths, 64, shape=(1, tokens, 1), empty_prefix=tokens)
    state = fsla.dense_state(bundle[0].topology, batch=1, write_heads=1, d_v=64, device=bundle[1].device)
    leaves = state.shape[2]
    entry = torch.arange(leaves * 65, device=bundle[1].device).reshape(1, leaves, 65).float() % 31
    seed(state, entry)
    call = oracle_pair.Call(*bundle, entry=state, carried=True)
    got = oracle_pair.subject(call)
    want, cells = oracle_pair.reference(call)
    for slot, rule in (("num", CARRY_NUM), ("den", CARRY_DEN)):
        assert_slots_close(got[slot], want[slot], rule=rule, what=slot, cell=cells[slot])


def test_empty_fold_preserves_the_next_read_landing():
    """A carried window reads all four ranks of a group with no fold packets."""
    from fsla_devtools.compare import assert_slots_close

    import fsla
    from csrc.fsla.src.carry.tests import oracle_pair
    from fsla.operands.factors import RouteFactors
    from fsla.topology import Topology
    from measure.cells.decode import seed
    from tests.oracle.tolerances import CARRY_DEN, CARRY_NUM, CARRY_STATE

    read = torch.zeros(1, 128, 1, 128, device="cuda")
    write = torch.zeros_like(read)
    read[..., 0] = 1
    write[..., 32] = 1
    top = Topology((128,))
    routes = RouteFactors.from_levels(top, [read], [write])
    values = torch.ones(1, 128, 1, 64, dtype=torch.bfloat16, device=read.device)
    state = fsla.dense_state(top, batch=1, write_heads=1, d_v=64, device=read.device)
    seed(state, torch.ones(1, 128, 65, device=read.device))
    call = oracle_pair.Call(routes, values, *fsla.masks_and_density(routes), entry=state, carried=True)
    got = oracle_pair.subject(call)
    want, cells = oracle_pair.reference(call)
    for slot, rule in (("num", CARRY_NUM), ("den", CARRY_DEN), ("state", CARRY_STATE)):
        assert_slots_close(got[slot], want[slot], rule=rule, what=slot, cell=cells[slot])


def test_read_mass_preserves_small_terms():
    """Four subnormal contributions sum exactly to a normal denominator."""
    import fsla
    from fsla.operands.factors import RouteFactors
    from fsla.ops.carry import carry
    from fsla.topology import Topology
    from measure.cells.decode import seed
    from tests.descriptors import call_descriptor

    read = torch.zeros(1, 64, 4, 16, device="cuda")
    read[..., 0] = 2.0 ** -63
    routes = RouteFactors.from_levels(Topology((16,)), [read], [torch.zeros_like(read[:, :, :1])])
    values = torch.zeros(1, 64, 1, 32, dtype=torch.bfloat16, device="cuda")
    state = fsla.dense_state(routes.topology, batch=1, write_heads=1, d_v=32, device="cuda")
    entry = torch.zeros(1, 16, 33, device="cuda")
    entry[:, 0, -1] = 2.0 ** -64
    seed(state, entry)
    _, den = carry(routes, values, *fsla.masks_and_density(routes),
                   call_descriptor(routes, values, state, serving="carry"), state_in=state._plane)
    assert torch.equal(den, torch.full_like(den, 2.0 ** -125))


@pytest.mark.parametrize("writers", [1, 33, 65])
def test_odd_packet_runs_update_each_leaf_once(writers):
    """Both full intervals receive an odd explicit run, an empty window and a full implicit run."""
    import fsla
    from fsla.operands.factors import RouteFactors
    from fsla.ops.carry import carry
    from fsla.ops.window import window_of
    from fsla.topology import Topology
    from tests.descriptors import call_descriptor

    window = window_of()
    levels = torch.ones(1, 3 * window, 1, 32, device="cuda")
    write = levels.clone()
    write[:, writers:2 * window] = 0
    routes = RouteFactors.from_levels(Topology((32, 32)), [levels, levels], [write, levels])
    masks, density = fsla.masks_and_density(routes)
    values = torch.ones(1, 3 * window, 1, 64, device="cuda", dtype=torch.bfloat16)
    state = fsla.dense_state(routes.topology, batch=1, write_heads=1, d_v=64, device=values.device)
    num, den = carry(routes, values, masks, density, call_descriptor(routes, values, state, serving="carry"),
                     state_out=state._plane)
    assert (den[..., window:] == 1024 * writers).all()
    assert (num[:, :, window:] == 1024 * writers).all()
    assert (state.materialize() == writers + window).all()


@pytest.mark.parametrize("width", [64, 128])
def test_exit_mass_retains_small_writes_after_a_large_one(width):
    """Eight small writes together fall just below one fp32 ulp at the first rounded coefficient."""
    from fsla_devtools.compare import assert_slots_close

    import fsla
    from csrc.fsla.src.carry.tests import oracle_pair
    from fsla.operands.factors import RouteFactors
    from fsla.operands.masks import PREFILL, Masks
    from fsla.topology import Topology
    from tests.oracle.tolerances import CARRY_STATE

    tokens = 1 << 18
    read = torch.ones(1, tokens, 1, width, device="cuda")
    write = torch.full_like(read, 255 * 2.0**-34)
    write[:, 0] = 1.0077663660049438
    routes = RouteFactors.from_levels(Topology((width,)), [read], [write])
    values = torch.zeros(1, tokens, 1, 64, device=read.device, dtype=torch.bfloat16)
    masks = Masks(PREFILL, ((None,),), (None,))
    density = torch.full((1, 1, 2, 1), 255, dtype=torch.uint8, device=read.device)
    entry = fsla.dense_state(routes.topology, batch=1, write_heads=1, d_v=64, device=read.device)
    call = oracle_pair.Call(routes=routes, values=values, masks=masks, density=density, entry=entry, carried=False)
    got = oracle_pair.subject(call)
    want, cells = oracle_pair.reference(call)
    assert_slots_close(got["state"], want["state"], rule=CARRY_STATE, what="exit state", cell=cells["state"])


@pytest.mark.parametrize("channels", [8, 16, 24, 32, 40, 72, 104, 112, 128])
def test_carry_channel_tails_and_batch_stride(channels):
    """Each 32-channel slice owns an exponent. Distinct values across batches and heads
    expose an incorrect row stride or channel owner."""
    from fsla_devtools.compare import assert_slots_close

    import fsla
    from csrc.fsla.src.carry.tests import oracle_pair
    from measure.cells.decode import seed
    from tests.oracle.tolerances import CARRY_DEN, CARRY_NUM, CARRY_STATE

    routes, values, masks, density = _bundle((64, 32), channels, shape=(2, 128, 2), live=(3, None))
    entry = fsla.dense_state(routes.topology, batch=2, write_heads=2, d_v=channels, device=values.device)
    gen = torch.Generator(device="cuda").manual_seed(3)
    seed(entry, torch.rand(4, *entry.shape[2:], device=values.device, generator=gen))
    call = oracle_pair.Call(routes=routes, values=values, masks=masks, density=density, entry=entry, carried=True)
    got = oracle_pair.subject(call)
    want, cells = oracle_pair.reference(call)
    for slot, rule in (("num", CARRY_NUM), ("den", CARRY_DEN), ("state", CARRY_STATE)):
        assert_slots_close(got[slot], want[slot], rule=rule, what=slot, cell=cells[slot])


@pytest.mark.parametrize("side", ["read", "write"])
def test_a_level_at_an_unaligned_width_is_refused_at_the_launch(side):
    """A 40-digit level has contiguous rows at the aligned width of 64."""
    routes, values, masks, density = _bundle((40, 16), 64)
    block = getattr(routes, side)[0]
    assert block.data.shape == (1, 1, 64, 64)
    bad = block.data[..., :40].contiguous()
    object.__setattr__(block, "data", bad)
    with _invalid_operand(rf"carry {side} needs \D*1, 1, 64, 64"):
        _launch(routes, values, masks, density)


@pytest.mark.parametrize("side", ["read", "write"])
@pytest.mark.parametrize("offset", [16, 32, 64, 112, 128])
def test_routing_alignment_uses_the_effective_base_before_planning(side, offset):
    """A displaced routing view may start at the next aligned address. Reject weaker bases before writes."""
    from fsla.ops.carry import carry
    from fsla.ops.carry_plan import plan_workspace, present_masks
    from tests.descriptors import call_descriptor

    routes, values, masks, density = _bundle((16, 32), 64, live=(3, None))
    block = getattr(routes, side)[1]
    storage = torch.empty(block.data.numel() + offset, device=values.device, dtype=torch.uint8)
    shifted = storage[offset:].view_as(block.data).copy_(block.data)
    assert shifted.data_ptr() % 128 == offset % 128
    object.__setattr__(block, "data", shifted)
    descriptor = call_descriptor(routes, values, serving="carry")
    heads = routes.batch * routes.term_planes, routes.batch * routes.write_heads
    workspace = plan_workspace(routes.topology.padded_widths, present_masks(masks)[2], heads,
                               routes.tokens, values.device)

    def launch():
        carry(routes, values, masks, density, descriptor, workspace=workspace)

    if offset == 128:
        launch()
        return
    workspace.fill_(37)
    with _invalid_operand(rf"carry {side} requires 128-byte alignment"):
        launch()
    assert torch.all(workspace == 37)


def test_a_mask_at_an_unaligned_width_is_refused_at_the_launch():
    """The same level's mask at its logical 40 columns, not the aligned 64, is refused by the planning launch."""
    from fsla.operands.masks import Masks

    routes, values, masks, density = _bundle((40, 16), 64, live=(4, None))
    narrow = Masks(masks.consumer, masks.read, (masks.write[0][..., :40].contiguous(), masks.write[1]))
    with _invalid_operand("aligned width"):
        _launch(routes, values, narrow, density)


def test_a_value_width_off_the_piece_is_refused_by_name():
    """Values of 39 channels (`fsla.ops.prefill.VALUE_PIECE` is 8) are refused before any launch, naming the width, by
    the call's descriptor (the prefill contract's `d_v`)."""
    routes, values, masks, density = _bundle((16, 16), 64)
    with pytest.raises((RuntimeError, ValueError), match=r"d_v=39|d_v\D+39"):
        _launch(routes, values[..., :39].contiguous(), masks, density)


def test_carry_records_only_the_planner_until_reset():
    """Reject overlapping and misaligned binds and stream changes. A failed pass leaves ordinary launches live."""
    from concurrent.futures import ThreadPoolExecutor

    from fsla.ops._ext import extension
    from fsla.ops.carry import carry
    from fsla.ops.prefill import PrefillContext, descriptor_of

    bundle = _bundle((16, 16), 64)
    descriptor = descriptor_of(PrefillContext(*bundle, stamp=1), serving="carry")
    ops = extension()
    rows = torch.zeros((1 << 20, 2), dtype=torch.int32, device="cuda")
    ops.fsla_trace_bind(rows)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(RuntimeError, match="another thread"):
            pool.submit(ops.fsla_trace_bind, rows).result()
        carry(*bundle, descriptor)
        launches = ops.fsla_trace_launches()
        records = [line.split() for line in launches.splitlines()]
        assert [record[0] for record in records] == ["carry_plan_kernel"]
        assert [int(record[3]) for record in records] == [4]
        shifted = torch.zeros(17, dtype=torch.int32, device="cuda")[1:].view(-1, 2)
        assert shifted.is_contiguous() and shifted.data_ptr() % 8 == 4
        with pytest.raises(RuntimeError, match="8-byte aligned"):
            ops.fsla_trace_bind(shifted)
        assert ops.fsla_trace_launches() == launches
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), pytest.raises(RuntimeError, match="bound device and stream"):
            carry(*bundle, descriptor)
        assert not ops.fsla_trace_launches()
        assert all(rows[int(record[1]), 0].item() for record in records)
        _launch(*bundle)
    finally:
        ops.fsla_trace_reset()


@pytest.mark.parametrize(("batch", "heads"), [(1, 2), (2, 1)])
def test_mixed_writer_continuation_changes_tiles(batch, heads):
    """Switch the writer with the sparse tile and keep the original state layout across calls."""
    from fsla_devtools.compare import assert_slots_close

    import fsla
    from csrc.fsla.src.carry.tests import oracle_pair
    from fsla.operands.factors import RouteFactors
    from fsla.ops.carry import carry
    from fsla.topology import Topology
    from tests.descriptors import call_descriptor
    from tests.oracle.tolerances import CARRY_DEN, CARRY_NUM, CARRY_STATE

    topology = Topology((32, 16))
    tokens = 128
    state = fsla.dense_state(topology, batch=batch, write_heads=heads, d_v=64, device="cuda")
    axis = torch.arange(32, device="cuda")
    position = torch.arange(tokens, device="cuda").view(1, tokens, 1, 1)
    dense = torch.ones(batch, tokens, heads, 16, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(27)
    for step, widths in enumerate([(2, 30), (30, 2)]):
        count = torch.tensor(widths, device="cuda").view(batch, 1, heads, 1)
        rows = ((axis - position) % 32 < count).float()
        routes = RouteFactors.from_levels(topology, (rows, dense), (rows, dense))
        masks, density = fsla.masks_and_density(routes)
        assert density[:, :, 0, 0].flatten().tolist() == [8 * width - 1 for width in widths]
        values = torch.rand(batch, tokens, heads, 64, device="cuda", generator=gen).bfloat16()
        call = oracle_pair.Call(routes, values, masks, density, state, bool(step))
        want, cells = oracle_pair.reference(call)
        num, den = carry(routes, values, masks, density, call_descriptor(routes, values, state, serving="carry"),
                         state_in=state._plane if step else None, state_out=state._plane)
        got = {"num": num.transpose(1, 2), "den": den.transpose(1, 2), "state": state.materialize()}
        for slot, rule in (("num", CARRY_NUM), ("den", CARRY_DEN), ("state", CARRY_STATE)):
            assert_slots_close(got[slot].double(), want[slot], rule=rule, what=slot, cell=cells[slot])


def test_mixed_local_and_distributed_publications():
    """Oppose traversal orders on just one writer. Exercise 512-leaf boxes and the last eight channels."""
    from fsla_devtools.compare import assert_slots_close

    import fsla
    from csrc.fsla.src.carry.tests import oracle_pair
    from csrc.fsla.src.carry_plan.tests.record import publication_group
    from fsla.operands.factors import RouteFactors
    from fsla.ops.carry import carry
    from fsla.ops.carry_plan import plan_workspace, present_masks
    from fsla.ops.window import window_of
    from fsla.topology import Topology
    from tests.descriptors import call_descriptor
    from tests.oracle.tolerances import CARRY_DEN, CARRY_NUM, CARRY_STATE

    tokens, heads, channels = 3 * window_of() + 64, 2, 72
    topology = Topology((64, 64))
    index = torch.arange(tokens, device="cuda").view(1, tokens, 1, 1)
    one = (torch.arange(64, device="cuda") == index % 64).float()
    all_digits = torch.ones_like(one)
    write = (torch.cat((all_digits, one), dim=2), torch.cat((one, all_digits), dim=2))
    read = (one.expand_as(write[0]), all_digits.expand_as(write[1]))
    routes = RouteFactors.from_levels(topology, read, write)
    masks, density = fsla.masks_and_density(routes)
    gen = torch.Generator(device="cuda").manual_seed(17)
    values = torch.rand(1, tokens, heads, channels, device="cuda", generator=gen).bfloat16()
    state = fsla.dense_state(topology, batch=1, write_heads=heads, d_v=channels, device="cuda")
    call = oracle_pair.Call(routes, values, masks, density, state, True)
    want, cells = oracle_pair.reference(call)
    workspace = plan_workspace(topology.widths, present_masks(masks)[2], (heads, heads), tokens, values.device)
    num, den = carry(routes, values, masks, density, call_descriptor(routes, values, state, serving="carry"),
                     state_in=state._plane, state_out=state._plane, workspace=workspace)
    plan = workspace.cpu().numpy()
    assert publication_group(plan, 0) in (2, 4, 8, 16)
    assert publication_group(plan, 1) == 1
    got = {"num": num.transpose(1, 2), "den": den.transpose(1, 2), "state": state.materialize()}
    for slot, rule in (("num", CARRY_NUM), ("den", CARRY_DEN), ("state", CARRY_STATE)):
        assert_slots_close(got[slot].double(), want[slot], rule=rule, what=slot, cell=cells[slot])
