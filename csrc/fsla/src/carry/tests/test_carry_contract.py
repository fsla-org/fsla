# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S CONTRACT AT ITS BOUNDARY (docs/specs/interface/two-contracts.md), on a card: the call takes its descriptor's
strict shape -- each level at its aligned width (the producer's, `fsla.routing.topology.padded_level_width`) -- and refuses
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
    """A missing kernel must escape to the strict requires_kernel check."""
    from fsla.ops._ext import KernelNotBuilt

    try:
        yield
    except KernelNotBuilt:
        raise
    except (RuntimeError, ValueError) as error:
        assert re.search(match, str(error)), str(error)
    else:
        pytest.fail("carry accepted an invalid operand")


def _bundle(logical, d_v, *, shape=(1, 64, 1), live=None, empty_prefix=0):
    """A bundle of the given batch, token and write-head counts with aligned routing levels. `live` keeps that many
    digits a row of each level it names a count for, the rest exact zeros."""
    import fsla
    from fsla.routing.factors import RouteFactors
    from fsla.routing.types import Topology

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
    routes = RouteFactors.from_levels(Topology.opaque(logical), read, write)
    values = torch.randn(B, T, H, d_v, device="cuda", generator=gen).to(torch.bfloat16)
    masks, density = fsla.masks_and_density(routes)
    return routes, values, masks, density


def _launch(routes, values, masks, density):
    """Carry over the call, its descriptor the call's own."""
    from fsla.ops.carry import carry
    from tests.descriptors import call_descriptor

    carry(routes, values, masks, density, call_descriptor(routes, values, serving="carry"))


@pytest.mark.requires_kernel("carry")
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


@pytest.mark.requires_kernel("carry")
def test_a_bundle_of_unpadded_logical_widths_runs_at_its_aligned_widths():
    """The levels 24 and 16 digits wide are written at 32 and 16 (the bundle's aligned topology), the widths the carry's
    descriptor states: the call runs."""
    routes, values, masks, density = _bundle((24, 16), 64)
    _launch(routes, values, masks, density)
    torch.cuda.synchronize()


@pytest.mark.requires_kernel("carry")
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


@pytest.mark.requires_kernel("carry")
def test_a_sparse_call_of_several_windows_runs():
    """One CTA's call that reuses every ring: three windows, a sparse level over a dense one, so the box holds many
    execution tiles whose lists differ."""
    from fsla.ops.window import window_of

    window = window_of()
    routes, values, masks, density = _bundle((32, 16), 64, shape=(1, 3 * window, 1), live=(2, None))
    _launch(routes, values, masks, density)
    torch.cuda.synchronize()


@pytest.mark.parametrize(("logical", "channels", "live"), [
    pytest.param((256,), 8, (None,), id="implicit-single-level"),
    pytest.param((128, 16), 24, (2, 2), id="two-halves"),
    pytest.param((16, 16, 16), 64, (2, None, 2), id="short-lists"),
    pytest.param((16, 16, 16, 16), 72, (2, 2, 2, 2), id="two-passes"),
    pytest.param((32, 16), 128, (None, None), id="repeated-list"),
])
@pytest.mark.requires_kernel("carry")
def test_schedule_retires_empty_full_and_partial_windows(logical, channels, live):
    """All readers and both partners must retire each generation before recycling the ring."""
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
@pytest.mark.requires_kernel("carry")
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


@pytest.mark.parametrize("channels", [8, 24, 32, 40, 72, 104, 128])
@pytest.mark.requires_kernel("carry")
def test_carry_channel_tails_and_batch_stride(channels):
    """The pair shares a narrow exponent or reuses one wide coefficient tile. A different entry and
    value stream in each batch and head catches an incorrect global row stride or channel owner."""
    from fsla_devtools.compare import assert_slots_close

    import fsla
    from csrc.fsla.src.carry.tests import oracle_pair
    from measure.cells.decode import seed
    from tests.oracle.tolerances import CARRY_STATE

    routes, values, masks, density = _bundle((64, 32), channels, shape=(2, 128, 2), live=(3, None))
    entry = fsla.dense_state(routes.topology, batch=2, write_heads=2, d_v=channels, device=values.device)
    gen = torch.Generator(device="cuda").manual_seed(3)
    seed(entry, torch.rand(4, *entry.shape[2:], device=values.device, generator=gen))
    call = oracle_pair.Call(routes=routes, values=values, masks=masks, density=density, entry=entry, carried=True)
    got = oracle_pair.subject(call)
    want, cells = oracle_pair.reference(call)
    assert_slots_close(got["state"], want["state"], rule=CARRY_STATE, what="paired fold state", cell=cells["state"])


@pytest.mark.parametrize("side", ["read", "write"])
@pytest.mark.parametrize("legacy", [False, True], ids=["logical-width", "rank-six"])
@pytest.mark.requires_kernel("carry")
def test_a_level_at_an_unaligned_width_is_refused_at_the_launch(side, legacy):
    """A 40-digit level has contiguous rows at the aligned width of 64."""
    routes, values, masks, density = _bundle((40, 16), 64)
    block = getattr(routes, side)[0]
    assert block.data.shape == (1, 1, 64, 64)
    bad = block.data.view(1, 1, 1, 4, 64, 16) if legacy else block.data[..., :40].contiguous()
    object.__setattr__(block, "data", bad)
    with _invalid_operand(rf"carry {side} needs \D*1, 1, 64, 64"):
        _launch(routes, values, masks, density)


@pytest.mark.parametrize("side", ["read", "write"])
@pytest.mark.parametrize("offset", [16, 32, 64, 112, 128])
@pytest.mark.requires_kernel("carry")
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
    workspace = plan_workspace(routes.aligned_topology.widths, present_masks(masks)[2], heads,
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


@pytest.mark.requires_kernel("carry")
def test_a_mask_at_an_unaligned_width_is_refused_at_the_launch():
    """The same level's mask at its logical 40 columns, not the aligned 64, is refused by the planning launch."""
    from fsla.routing.masks import Masks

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


@pytest.mark.requires_kernel("carry")
def test_stamped_carry_owns_its_rows_until_reset():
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
        assert [record[0] for record in records] == ["carry_plan_kernel", "carry_kernel"]
        # The planner uses four warps. The paired carry records all eight warpgroups.
        assert [int(record[3]) for record in records] == [4, 32]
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
