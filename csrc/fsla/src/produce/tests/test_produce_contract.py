# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S CONTRACT AT ITS CALL FACTS (docs/specs/kernels/producer.md), on a card: a context no descriptor allows is
refused by name, a ValueError before the launch, and a call of one CTA writes rows, masks and a density that agree with
one another. The launch against the fp64 composition is its oracle (`csrc/fsla/src/produce/tests/oracle_pair.py`).

Symbols: ``G`` read terms, ``H_w`` write heads, ``d_v`` value channels."""
from __future__ import annotations

import dataclasses

import pytest
import torch

pytestmark = [pytest.mark.cuda,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="the producer's launch is on a card")]


@pytest.mark.parametrize("hidden, v_rows, words", [(60, 64, "a multiple of 8"), (64, 62, "even and at most 256")])
def test_the_producer_refuses_a_shape_outside_its_descriptors_by_name(hidden, v_rows, words):
    """The producer's call facts refuse (a ValueError, before the launch) a context no descriptor allows, naming the bound: a
    hidden width that is not a 16-byte row stride, an odd value width. The layer rounds its own ``d_v`` up to 8 (``FSLA``'s
    producer writes ``v`` at that width), so an odd ``d_v`` is stated by the weights: ``v_W`` holds ``H_w * d_v`` rows, 62
    of two heads is a ``d_v`` of 31."""
    import fsla
    from fsla.ops.produce import launch
    from fsla.routing.types import entmax, softmax

    routing = fsla.Routing(topology=(4, 5), write=fsla.RoutingTerm((entmax(1.5), softmax())),
                           read=(fsla.RoutingTerm((entmax(1.5), softmax())),), bias=True)
    layer = fsla.FSLA(routing, hidden_size=hidden, num_heads=2, d_v=32).cuda().eval()
    x = torch.randn(1, 8, hidden, device="cuda").bfloat16()
    weights = layer._weights(x)
    weights = dataclasses.replace(weights, v_W=weights.v_W[:v_rows])
    with torch.no_grad(), pytest.raises(ValueError, match=words):
        launch(x, routing, weights)


@pytest.mark.parametrize("tokens", [40, 200])
def test_a_call_of_one_cta_writes_unit_max_rows_and_the_masks_and_density_of_those_rows(tokens):
    """One write head of one sequence is one CTA, of one token block (40 tokens) or two (200). Every row's largest digit
    is 255; a level that can make zeros has its mask, a bit set exactly where the row's digit is not zero, a tied term's
    the write side's own tensor; the density is that of the masks. The routing takes an entmax 1.5, a sparsemax and a
    softmax solve, a tied level, widths that are no multiple of 16, and a gain a term."""
    import fsla
    from fsla.ops.produce import launch
    from fsla.routing.masks import density_of_masks
    from fsla.routing.types import entmax, softmax, tied

    routing = fsla.Routing(topology=(12, 20), write=fsla.RoutingTerm((entmax(1.5), softmax())),
                           read=(fsla.RoutingTerm((softmax(), entmax(2))), fsla.RoutingTerm((tied(), entmax(1.5)))),
                           bias=True)
    torch.manual_seed(11)
    layer = fsla.FSLA(routing, hidden_size=64, num_heads=1, d_v=32).cuda().eval()
    x = torch.randn(1, tokens, 64, device="cuda").bfloat16()
    with torch.no_grad():
        made = launch(x, routing, layer._weights(x))
    routes, masks, terms = made.routes, made.masks, len(routing.read)
    assert made.values.shape == (1, tokens, 1, 32) and bool(torch.isfinite(made.values.float()).all())
    for row in range(terms + 1):
        side = "write" if row == terms else "read"
        for level in range(2):
            rows = routes.rows(level, side)
            rows = rows[:, :, row:row + 1] if side == "read" else rows
            assert bool((rows.amax(dim=-1) == 255).all()), (row, level)
            if masks.entry(row, level) is not None:
                assert torch.equal(masks.live(routes, row, level), rows != 0), (row, level)
    assert masks.entry(terms, 0) is not None and masks.entry(terms, 1) is None
    assert masks.entry(1, 0) is masks.entry(terms, 0)
    assert torch.equal(made.density, density_of_masks(routes, masks))
