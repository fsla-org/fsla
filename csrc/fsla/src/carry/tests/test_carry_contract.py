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
    pytest.mark.requires_kernel("carry"),
]


def _bundle(logical, d_v):
    """A call of one batch and one head over levels of the ``logical`` widths, 64 tokens: its bundle (each level written
    at its aligned width), its values of ``d_v`` channels, its masks and its density."""
    import fsla
    from fsla.routing.factors import RouteFactors
    from fsla.routing.types import Topology

    gen = torch.Generator(device="cuda").manual_seed(0)
    B, T, H = 1, 64, 1

    def levels():
        return [torch.rand(B, T, H, w, device="cuda", generator=gen).softmax(-1) for w in logical]

    routes = RouteFactors.from_levels(Topology.opaque(logical), levels(), levels())
    values = torch.randn(B, T, H, d_v, device="cuda", generator=gen).to(torch.bfloat16)
    masks, density = fsla.masks_and_density(routes)
    return routes, values, masks, density


def _launch(routes, values, masks, density):
    """The carry's op over the call, its descriptor the call's own."""
    from fsla.ops.carry import carry
    from tests.descriptors import call_descriptor

    carry(routes, values, masks, density, call_descriptor(routes, values, serving="carry"))


def test_a_bundle_of_unpadded_logical_widths_runs_at_its_aligned_widths():
    """The levels 24 and 16 digits wide are written at 32 and 16 (the bundle's aligned topology), the widths the carry's
    descriptor states: the call runs."""
    routes, values, masks, density = _bundle((24, 16), 64)
    _launch(routes, values, masks, density)
    torch.cuda.synchronize()


def test_a_value_width_off_the_piece_is_refused_by_name():
    """Values of 39 channels (`fsla.ops.prefill.VALUE_PIECE` is 8) are refused before any launch, naming the width, by
    the call's descriptor (the prefill contract's `d_v`)."""
    routes, values, masks, density = _bundle((16, 16), 64)
    with pytest.raises((RuntimeError, ValueError), match=r"d_v=39|d_v\D+39"):
        _launch(routes, values[..., :39].contiguous(), masks, density)
