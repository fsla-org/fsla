# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S CONTRACT AT ITS BOUNDARY (docs/specs/interface/two-contracts.md), on a card: the launch surface takes only
its descriptor's strict shape and refuses the rest by name before any launch -- a level width the caller did not pad to
its aligned width (the producer's, `fsla.routing.topology.padded_level_width`), and a value width off the kernel's
8-channel piece. A call that is not whole 64-token row tiles is a central cell's, refused by the carry's `refuses` arms
(`csrc/fsla/src/carry/BUILD.bazel`).

Symbols: ``B`` batch, ``T`` tokens, ``H`` read heads, ``H_w`` write heads, ``d_v`` value channels."""
from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.cuda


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


def _launch(routes, values, masks, density, widths):
    """The carry's launch surface over the call, its levels stated at ``widths``: what `fsla.ops.carry.carry` hands the
    extension, its descriptor the call's own."""
    from fsla._state import level_order
    from fsla.ops._ext import extension
    from fsla.ops.carry_plan import plan_workspace, present_masks
    from tests.descriptors import call_descriptor

    B, T, H, H_w = routes.batch, routes.tokens, routes.heads, routes.write_heads
    num = torch.zeros((B, T, H, values.shape[-1]), dtype=torch.float32, device=values.device)
    den = torch.zeros((B, T, H), dtype=torch.float32, device=values.device)
    tensors, slots, masked = present_masks(masks)
    aligned = [int(w) for w in routes.aligned_topology.widths]
    workspace = plan_workspace(aligned, masked, (B * H, B * H_w), T, values.device)
    order = list(level_order(routes.topology))
    extension().carry(tensors, slots, [b.data for b in routes.read], [b.data for b in routes.write],
                      [b.scale for b in routes.write], list(widths), values, density, order[-1], order, None, None,
                      workspace, num, den, list(call_descriptor(routes, values, serving="carry").words), None)


def test_a_level_width_not_padded_to_its_aligned_width_is_refused_by_name():
    """The levels 24 and 16 digits wide are written at 32 and 16 (the bundle's aligned topology); a launch that states
    the logical 24 is refused, naming the level, and one at the aligned widths runs."""
    routes, values, masks, density = _bundle((24, 16), 64)
    with pytest.raises(RuntimeError, match=r"carry's level 0 is the descriptor's width"):
        _launch(routes, values, masks, density, routes.topology.widths)
    _launch(routes, values, masks, density, routes.aligned_topology.widths)
    torch.cuda.synchronize()


def test_a_value_width_off_the_piece_is_refused_by_name():
    """Values of 39 channels (`fsla.ops.prefill.VALUE_PIECE` is 8) are refused before any launch, naming the width: by
    the call's descriptor (the prefill contract's `d_v`) or by the extension's entry (whole 8-channel pieces)."""
    routes, values, masks, density = _bundle((16, 16), 64)
    with pytest.raises((RuntimeError, ValueError), match=r"whole 16-byte pieces|d_v=39|d_v\D+39"):
        _launch(routes, values[..., :39].contiguous(), masks, density, routes.aligned_topology.widths)
