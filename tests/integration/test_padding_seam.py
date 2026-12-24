# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The producer alone pads the level widths: a routing declared at any LOGICAL width (1 to 256) is written by the
producer in the ALIGNED topology, and the state holds both (docs/specs/state/format.md#two-topologies). The value width
is never padded at an interface (docs/specs/interface/two-contracts.md#true-d-v); a kernel pads it inside its CTA.

The tests run the producer's torch composition (fp64, CPU) at odd logical widths at every depth and hold its aligned
data to the oracle at the logical widths; the density byte counts the live digits over the ALIGNED width
(docs/specs/interface/density.md#logical-width). The GPU half -- the fused producer kernel and the ops on its bundle --
is a device session's.
"""
from __future__ import annotations

import pytest
import torch

from fsla.oracle.naive import naive_fsla
from fsla.state_format import bytes_equal


def test_the_producers_zero_pad_of_a_solved_level_is_the_ruled_inf_logit_pad():
    """The ruled mechanism pads a level's LOGITS with `-inf` before the solve; the producer solves at the logical width
    and writes the aligned row with exact zeros past it (`RouteFactors.from_levels`). They are the same bytes: the
    bundle's aligned block of a softmax-solved level equals the quantized softmax of the `-inf`-padded logits."""
    from fsla.routing import quant
    from fsla.routing.factors import RouteFactors
    from fsla.routing.quant import ScaledBlock
    from fsla.routing.types import Topology, softmax

    generator = torch.Generator().manual_seed(1)
    logits = torch.randn(1, 5, 2, 31, dtype=torch.float64, generator=generator)
    solved = torch.softmax(logits, dim=-1)
    ruled = torch.softmax(torch.cat([logits, torch.full((1, 5, 2, 1), float("-inf"), dtype=torch.float64)], dim=-1), dim=-1)
    topology = Topology(widths=(31,), write=(softmax(),), read=((softmax(),),))
    routes = RouteFactors.from_levels(topology, (solved,), (solved,))
    expected = ScaledBlock.quantize(ruled, quant.ROWS, checked=True)
    for block in (routes.read[0], routes.write[0]):
        assert block.width == 32
        assert torch.equal(block.data, expected.data) and torch.equal(block.scale, expected.scale)


# -- ANY LEVEL WIDTH: TWO TOPOLOGIES (docs/specs/state/format.md#two-topologies). Symbols: `b_l` a level's LOGICAL width
# (1 to 256), `B_l` its ALIGNED width (the next power of two at or above 16), the data format every kernel reads.

#: each odd logical width at each depth, beside small odd widths at the other levels (the aligned leaves at most 2^21)
ODD_WIDTHS = (1, 3, 31, 100, 200)
DEPTH_SHAPES = {1: lambda w: (w,), 2: lambda w: (3, w), 3: lambda w: (w, 1, 3), 4: lambda w: (3, w, 1, 17)}
ODD_CASES = [(depth, DEPTH_SHAPES[depth](w)) for depth in DEPTH_SHAPES for w in ODD_WIDTHS]


def _produced(widths, *, read_terms=1, seed=0, B=1, T=3, H_w=1, d_v=4, hidden=8, whole_tiles=False):
    """``(routing, routes, v, masks, density)``: the producer's torch composition in fp64 on the CPU
    (`fsla.ops.produce.produce_prefill`) over a routing declared at the logical ``widths`` -- entmax 1.5 on the even levels
    (masked), softmax on the odd (dense), both sides, ``G`` read terms per write head."""
    from fsla import Routing, RoutingTerm
    from fsla.ops.produce import produce_prefill
    from fsla.routing.projection import ProducerWeights
    from fsla.routing.types import entmax, softmax

    row = tuple(entmax(1.5) if level % 2 == 0 else softmax() for level in range(len(widths)))
    routing = Routing(topology=tuple(widths), write=RoutingTerm(row, gain=True), read=(RoutingTerm(row),) * read_terms,
                      bias=False)
    generator = torch.Generator().manual_seed(seed)
    weights = ProducerWeights(
        route_W=torch.randn(H_w, routing.columns(), hidden, dtype=torch.float64, generator=generator),
        route_bias=None, gain_bias=torch.zeros(H_w, routing.gain_columns, dtype=torch.float64),
        v_W=torch.randn(H_w * d_v, hidden, dtype=torch.float64, generator=generator))
    x = 2.0 * torch.randn(B, T, hidden, dtype=torch.float64, generator=generator)
    routes, v, masks, density = produce_prefill(x, routing, weights, whole_tiles=whole_tiles)
    return routing, routes, v, masks, density


@pytest.mark.parametrize("tokens", [1, 40, 64, 65])
def test_filling_the_last_tile_preserves_every_real_output_and_the_final_state(tokens):
    """The fp64 recurrence over the padded bundle must advance exactly as far as the logical inputs."""
    def run(whole_tiles):
        _, routes, v, masks, density = _produced((3, 5), T=tokens, read_terms=2, whole_tiles=whole_tiles)
        masks.check(routes)
        assert routes.tokens == ((tokens + 63) // 64 * 64 if whole_tiles else tokens)
        return naive_fsla(v, *routes.dequantized(), routes.topology, None, output_final_state=True)

    expected, state = run(False)
    actual, after = run(True)
    assert torch.equal(actual[:, :tokens], expected)
    assert not actual[:, tokens:].any()
    assert bytes_equal(after, state)


def _embedded(state, widths, aligned):
    """The aligned state's leaves of the LOGICAL digits, ``[B, H_w, N, cols]`` in their mixed-radix order, and the rest."""
    B, H, _, cols = state.shape
    grid = state.reshape(B, H, *aligned, cols)
    keep = torch.zeros(aligned, dtype=torch.bool)
    keep[tuple(slice(0, w) for w in widths)] = True
    return grid[:, :, keep].reshape(B, H, -1, cols), grid[:, :, ~keep]


def _both(widths, **call):
    """``(routes, masks, aligned, logical)``: the oracle's ``(y, state)`` over the producer's data in the ALIGNED topology
    (its blocks as written, `ScaledBlock.dequantized`) and over the same bundle's LOGICAL view (`RouteFactors.dequantized`)."""
    _, routes, v, masks, _density = _produced(widths, **call)
    aligned = naive_fsla(v, tuple(block.dequantized() for block in routes.read),
                         tuple(block.dequantized() for block in routes.write), routes.aligned_topology, None,
                         output_final_state=True)
    read, write = routes.dequantized()
    logical = naive_fsla(v, read, write, routes.topology, None, output_final_state=True)
    return routes, masks, aligned, logical


@pytest.mark.parametrize("depth,widths", ODD_CASES, ids=[f"d{d}-{'x'.join(map(str, w))}" for d, w in ODD_CASES])
def test_any_logical_width_written_aligned_equals_the_oracle_at_the_logical_width(depth, widths):
    """The bundle carries the LOGICAL topology (the declared widths) and the ALIGNED one, its data written in the aligned
    -- every byte and mask bit past the logical width zero. The fp64 oracle over the aligned data equals the oracle at
    the logical widths -- ``y`` to fp64 summation order, the logical leaves of the state BIT FOR BIT -- and every aligned
    leaf past a logical digit is exactly zero, value and mass: such a digit is never routed."""
    from fsla.routing.quant import BLOCK_DIGITS
    from fsla.routing.topology import padded_level_width

    routes, masks, (y_al, leaves_al), (y_lo, leaves_lo) = _both(widths)
    aligned = tuple(padded_level_width(w) for w in widths)
    assert len(widths) == depth and routes.topology.widths == widths and routes.aligned_topology.widths == aligned
    for side in ("read", "write"):
        for level, (b, block) in enumerate(zip(widths, routes.side(side), strict=True)):
            assert block.width == aligned[level] and block.data.shape[3] == aligned[level] // BLOCK_DIGITS
            assert not block.rows()[..., b:].any() and routes.rows(level, side).shape[-1] == b
    for row in range(masks.read_terms + 1):
        for level, b in enumerate(widths):
            mask = masks.entry(row, level)
            assert (mask is None) == (level % 2 == 1)
            if mask is not None:
                assert mask.shape[-1] == aligned[level] and not mask[..., b:].any()
    torch.testing.assert_close(y_al, y_lo, rtol=1e-13, atol=1e-15)
    logical, unused = _embedded(leaves_al, widths, aligned)
    assert torch.equal(logical, leaves_lo) and not unused.any()


@pytest.mark.parametrize("widths", [(31, 100), (200, 3)], ids=["31x100", "200x3"])
def test_any_logical_width_with_grouped_reads(widths):
    """The same equality with two read terms per write head and two write heads."""
    routes, _, (y_al, leaves_al), (y_lo, leaves_lo) = _both(widths, read_terms=2, seed=3, B=2, H_w=2)
    torch.testing.assert_close(y_al, y_lo, rtol=1e-13, atol=1e-15)
    logical, unused = _embedded(leaves_al, widths, routes.aligned_topology.widths)
    assert torch.equal(logical, leaves_lo) and not unused.any()


def test_the_state_holds_both_topologies_and_the_density_is_of_the_logical_width():
    """A state made from the declared routing records the logical widths and lays itself out at the aligned ones, and
    admits the producer's bundle; the density byte counts the live digits over the ALIGNED width
    (docs/specs/interface/density.md#logical-width; `fsla.density_of_masks`)."""
    import fsla
    from fsla.routing.masks import density_of_masks

    routing, routes, v, masks, density = _produced((100, 3), seed=5, B=2, T=70, H_w=2)
    assert torch.equal(density_of_masks(routes, masks), density)
    live = masks.live(routes, masks.read_terms, 0)
    assert live.shape[-1] == 100
    total = live.numel() // 100 * 128
    assert int(density[masks.read_terms, 0]) == min(max((2 * 256 * int(live.sum()) + total) // (2 * total), 1), 256) - 1
    state = fsla.dense_state(routing, batch=2, write_heads=2, d_v=v.shape[-1], device="cpu")
    assert (state.format.widths, state.format.B) == ((100, 3), (128, 16))
    assert state.shape[2] == 300 and state._entry(routes, d_v=v.shape[-1]) is state._plane
