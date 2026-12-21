# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S CONTRACT AT ITS CALL FACTS (docs/specs/kernels/producer.md), on a card: a context no descriptor allows is
refused by name, a ValueError before the launch; a call of one CTA writes rows, masks and a density that agree with one
another; and a CTA's run of several pairs of token blocks writes each pair as a call of that pair alone does. The launch
against the fp64 composition is its oracle (`csrc/fsla/src/produce/tests/oracle_pair.py`).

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


def test_a_run_of_several_pairs_writes_each_pair_as_a_call_of_that_pair_alone():
    """A token's rows, scales, values and mask bits are a function of its own hidden state, so a pair of token blocks is
    written bit for bit as a call of that pair alone writes it, wherever the pair sits in its CTA's run. Two sequences of
    sixteen heads over 2,900 tokens are 32 CTAs a run, each a run of three pairs on a card of more than 128 SMs, the
    sequence's last pair one live block of 84 tokens."""
    import fsla
    from fsla.ops.produce import launch
    from fsla.routing.types import entmax, softmax, tied

    tokens, pair = 2900, 256
    routing = fsla.Routing(topology=(12, 20), write=fsla.RoutingTerm((entmax(1.5), softmax())),
                           read=(fsla.RoutingTerm((softmax(), entmax(2))), fsla.RoutingTerm((tied(), entmax(1.5)))),
                           bias=True)
    torch.manual_seed(13)
    layer = fsla.FSLA(routing, hidden_size=64, num_heads=16, d_v=32).cuda().eval()
    x = torch.randn(2, tokens, 64, device="cuda").bfloat16()
    with torch.no_grad():
        weights = layer._weights(x)
        whole = launch(x, routing, weights)
        for first in (0, pair, 2 * pair, 5 * pair, 11 * pair):
            last = min(first + pair, tokens)
            alone = launch(x[:, first:last].contiguous(), routing, weights)
            assert torch.equal(whole.values[:, first:last], alone.values), first
            for side in ("read", "write"):
                for level in range(2):
                    assert torch.equal(whole.routes.rows(level, side)[:, first:last], alone.routes.rows(level, side)), \
                        (first, side, level)
                for mine, its in zip(whole.routes.scales(side), alone.routes.scales(side), strict=True):
                    assert torch.equal(mine[..., first:last], its), (first, side)
            for row in range(len(routing.read) + 1):
                for level in range(2):
                    if whole.masks.entry(row, level) is not None:
                        assert torch.equal(whole.masks.live(whole.routes, row, level)[:, first:last],
                                           alone.masks.live(alone.routes, row, level)), (first, row, level)


_ALT, _DENSE = "alt", "dense"
#: (batch, write heads, read terms, widths, routing, tokens, hidden): the centre of the measurement sweep and one
#: shape an axis value
_SWEEP = [
    (1, 4, 4, (16, 16, 16, 16), _ALT, 65536, 2048),
    (1, 4, 4, (16, 16, 16, 16), _ALT, 65536, 1024),
    (1, 4, 4, (16, 16, 16, 16), _ALT, 65536, 4096),
    (1, 4, 4, (16, 16, 16, 16), _ALT, 65536, 8192),
    (1, 4, 4, (256, 256), _ALT, 65536, 2048),
    (1, 4, 4, (32, 64, 32), _ALT, 65536, 2048),
    (1, 4, 4, (16, 16), _ALT, 65536, 2048),
    (1, 4, 4, (16, 16), _DENSE, 65536, 2048),
    (1, 4, 4, (16, 16, 16), _ALT, 65536, 2048),
    (1, 4, 4, (16, 16, 16), _DENSE, 65536, 2048),
    (1, 4, 4, (16, 16, 16, 16), _DENSE, 65536, 2048),
    (1, 4, 4, (32, 32, 32, 32), _ALT, 65536, 2048),
    (1, 4, 4, (32, 32, 32, 32), _DENSE, 65536, 2048),
    (1, 4, 1, (16, 16, 16, 16), _ALT, 65536, 2048),
    (1, 4, 2, (16, 16, 16, 16), _ALT, 65536, 2048),
    (1, 4, 8, (16, 16, 16, 16), _ALT, 65536, 2048),
    (1, 4, 16, (16, 16, 16, 16), _ALT, 65536, 2048),
    (4, 4, 4, (16, 16, 16, 16), _ALT, 65536, 2048),
    (16, 4, 4, (16, 16, 16, 16), _ALT, 65536, 2048),
    (1, 4, 4, (16, 16, 16, 16), _ALT, 4096, 2048),
    (1, 4, 4, (16, 16, 16, 16), _ALT, 8192, 2048),
    (1, 4, 4, (16, 16, 16, 16), _ALT, 16384, 2048),
    (1, 4, 4, (16, 16, 16, 16), _ALT, 32768, 2048),
    (1, 4, 4, (16, 16, 16, 16), _ALT, 131072, 2048),
    (1, 4, 4, (16, 16, 16, 16), _ALT, 262144, 2048),
    (1, 4, 4, (16, 16, 16, 16), _ALT, 524288, 2048),
    (1, 4, 4, (16, 16, 16, 16), _ALT, 1048576, 2048),
]


@pytest.mark.parametrize(("batch", "heads", "terms", "widths", "kind", "tokens", "hidden"), _SWEEP)
def test_a_call_of_each_shape_of_the_measurement_sweep_runs(batch, heads, terms, widths, kind, tokens, hidden):
    """The launch runs on each shape the measurement sweep times, and its first and last tokens' rows are unit-max."""
    import fsla
    from fsla.ops.produce import launch
    from fsla.routing.types import entmax, softmax

    depth = len(widths)
    write = tuple(softmax() if kind == _DENSE or level % 2 else entmax(1.5) for level in range(depth))
    read = tuple(softmax() if kind == _DENSE or level % 2 == 0 else entmax(1.5) for level in range(depth))
    routing = fsla.Routing(topology=widths, write=fsla.RoutingTerm(write),
                           read=tuple(fsla.RoutingTerm(read) for _ in range(terms)))
    torch.manual_seed(17)
    layer = fsla.FSLA(routing, hidden_size=hidden, num_heads=heads, d_v=64).cuda().bfloat16().eval()
    x = torch.randn(batch, tokens, hidden, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        made = launch(x, routing, layer._weights(x))
        torch.cuda.synchronize()
    for block in (*made.routes.write, *made.routes.read):
        rows = block.data.reshape(batch, -1, block.data.shape[2], block.data.shape[3], 64, 16)
        first, last = rows[:, :, 0, :, 0, :], rows[:, :, (tokens - 1) // 64, :, (tokens - 1) % 64, :]
        assert bool((first.amax(dim=(-1, -2)) == 255).all()) and bool((last.amax(dim=(-1, -2)) == 255).all())
