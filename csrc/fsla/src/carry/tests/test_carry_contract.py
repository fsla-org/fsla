# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S CONTRACT AT ITS BOUNDARY (docs/specs/interface/two-contracts.md), on a card: the call takes its descriptor's
strict shape -- each level at its aligned width (the producer's, `fsla.routing.topology.padded_level_width`) -- and refuses
a value width off the kernel's 8-channel piece by name before any launch.

Symbols: ``B`` batch, ``T`` tokens, ``H`` read terms, ``H_w`` write heads, ``d_v`` value channels."""
from __future__ import annotations

import pytest
import torch

pytestmark = [
    pytest.mark.cuda,
]


def _bundle(logical, d_v, *, shape=(1, 64, 1), live=None):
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

    routes = RouteFactors.from_levels(Topology.opaque(logical), levels(), levels())
    values = torch.randn(B, T, H, d_v, device="cuda", generator=gen).to(torch.bfloat16)
    masks, density = fsla.masks_and_density(routes)
    return routes, values, masks, density


def _launch(routes, values, masks, density):
    """The carry's op over the call, its descriptor the call's own."""
    from fsla.ops.carry import carry
    from tests.descriptors import call_descriptor

    return carry(routes, values, masks, density, call_descriptor(routes, values, serving="carry"))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="the carry's read phase is not built: its outputs stay zero")
def test_each_write_head_owns_consecutive_token_rows():
    """Each batch and head writes a distinct channel. The first window has no prior writes."""
    from fsla.ops.window import window_of

    window = window_of()
    batch, heads, channels = 2, 3, 40
    routes, values, masks, density = _bundle((16, 16), channels, shape=(batch, 2 * window, heads))
    markers = torch.eye(batch * heads, channels, device=values.device, dtype=values.dtype)
    markers = markers.reshape(batch, heads, channels)
    values.copy_(markers[:, None])
    num, den = _launch(routes, values, masks, density)
    assert num.shape == (batch, heads, 2 * window, channels) and num.is_contiguous()
    assert den.shape == (batch, heads, 2 * window) and den.is_contiguous()
    assert not num[:, :, :window].count_nonzero() and not den[:, :, :window].count_nonzero()
    assert (den[:, :, window:] > 0).all()
    assert torch.equal(num[:, :, window:] > 0, markers.bool().unsqueeze(2).expand(-1, -1, window, -1))


def test_a_bundle_of_unpadded_logical_widths_runs_at_its_aligned_widths():
    """The levels 24 and 16 digits wide are written at 32 and 16 (the bundle's aligned topology), the widths the carry's
    descriptor states: the call runs."""
    routes, values, masks, density = _bundle((24, 16), 64)
    _launch(routes, values, masks, density)
    torch.cuda.synchronize()


def test_a_sparse_call_of_several_windows_runs():
    """One CTA's call that reuses every ring: three windows, a sparse level over a dense one, so the box holds many
    execution tiles whose lists differ. The first window has no prior writes."""
    from fsla.ops.window import window_of

    window = window_of()
    routes, values, masks, density = _bundle((32, 16), 64, shape=(1, 3 * window, 1), live=(2, None))
    num, den = _launch(routes, values, masks, density)
    torch.cuda.synchronize()
    assert not num[:, :, :window].count_nonzero() and not den[:, :, :window].count_nonzero()


@pytest.mark.parametrize(("logical", "live", "tail"), [
    pytest.param((64, 64), (None, None), 0, id="dense"),
    pytest.param((16, 16, 16), (4, None, 4), 0, id="sparse"),
    pytest.param((16, 16, 16), (2, None, 2), 64, id="sparse-short-last-window"),
])
def test_the_state_crosses_windows_as_the_oracles_does(logical, live, tail):
    """A carried call of three windows, or of two and one row tile, leaves the oracle's state, under the rule the
    carry's oracle arms are held to: each window folds onto what the one before it left."""
    from fsla_devtools.compare import assert_slots_close

    import fsla
    from csrc.fsla.src.carry.tests import oracle_pair
    from fsla.ops.window import window_of
    from measure.cells.decode import seed
    from tests.oracle.tolerances import CARRY_STATE

    tokens = 2 * window_of() + (tail or window_of())
    routes, values, masks, density = _bundle(logical, 64, shape=(1, tokens, 1), live=live)
    entry = fsla.dense_state(routes.topology, batch=1, write_heads=1, d_v=64, device=values.device)
    gen = torch.Generator(device="cuda").manual_seed(1)
    seed(entry, torch.rand(1, *entry.shape[2:], device="cuda", generator=gen))
    call = oracle_pair.Call(routes=routes, values=values, masks=masks, density=density, entry=entry, carried=True)
    got = oracle_pair.subject(call)
    want, cells = oracle_pair.reference(call)
    assert_slots_close(got["state"], want["state"], rule=CARRY_STATE, what="the state after the last window",
                       cell=cells["state"])


def test_a_value_width_off_the_piece_is_refused_by_name():
    """Values of 39 channels (`fsla.ops.prefill.VALUE_PIECE` is 8) are refused before any launch, naming the width, by
    the call's descriptor (the prefill contract's `d_v`)."""
    routes, values, masks, density = _bundle((16, 16), 64)
    with pytest.raises((RuntimeError, ValueError), match=r"d_v=39|d_v\D+39"):
        _launch(routes, values[..., :39].contiguous(), masks, density)
