# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Compact decode allocation, projection, pipeline reuse and parity with one-token prefill."""
from __future__ import annotations

import pytest
import torch

from fsla.ops.produce import launch_decode, launch_prefill
from fsla.routing.composition import compose
from tests.oracle.producer_inputs import biased_layer
from tests.oracle.tolerances import (
    PRODUCE_DIGIT,
    PRODUCE_DIGIT_ATOL,
    PRODUCE_PAIR_SCALE,
    PRODUCE_PAIR_VALUES_ATOL,
    PRODUCE_PAIR_VALUES_RTOL,
    PRODUCE_SCALE,
    PRODUCE_VALUES,
    assert_oracle_pair,
)

pytestmark = [pytest.mark.cuda,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="the producer's launch is on a card")]


@pytest.mark.parametrize("terms", [1, 4, 16])
def test_decode_allocates_only_the_active_digit_lines(terms):
    from fsla.routing.types import softmax

    levels = (softmax(), softmax())
    layer, routing = biased_layer((256, 256), levels, (levels,) * terms, hidden=64, heads=4, d_v=64, seed=31)
    with torch.no_grad():
        x = torch.randn(1, 1, 64, device="cuda", dtype=torch.bfloat16)
        weights = layer._weights(x)
        compact = launch_decode(x, routing, weights).routes
        tiled = launch_prefill(x, routing, weights).routes

    def digit_bytes(bundle):
        return sum(block.data.untyped_storage().nbytes() for block in bundle.write + bundle.read)

    assert digit_bytes(compact) == 4 * 2 * 256 * (1 + terms)
    assert digit_bytes(tiled) == 64 * digit_bytes(compact)


def test_a_decode_call_is_its_tokens_prefill_call_within_a_digit_and_makes_no_mask():
    """A decode call (docs/specs/kernels/producer.md#decode-mode) is the decode form's
    (docs/specs/kernels/producer/blackwell.md#the-decode-form): its rows are the one-token prefill call's within a digit,
    its scales and values within their roundings, and it makes no mask and no density. Widths that are no multiple of
    8, every solve, tied levels and a hidden width that is no multiple of 64."""
    from fsla.routing.types import entmax, softmax, tied

    layer, routing = biased_layer(
        (12, 100, 20), (entmax(1.5), softmax(), entmax(2.0)),
        ((tied(), entmax(1.5), softmax()), (softmax(), tied(), entmax(1.5))), hidden=72, heads=3, d_v=16, seed=31)
    with torch.no_grad():
        x = torch.randn(5, 1, 72, device="cuda").bfloat16()
        weights = layer._weights(x)
        made, token = launch_decode(x, routing, weights), launch_prefill(x, routing, weights)
    wide = type(weights)(route_W=weights.route_W.double(), route_bias=weights.route_bias.double(),
                         gain_bias=weights.gain_bias.double(), v_W=weights.v_W.double())
    reference, values, _, _ = compose(x.double(), routing, routing.layout(), wide)
    assert set(vars(made)) == {"routes", "values"}
    for side in ("write", "read"):
        for level, (mine, its, want) in enumerate(zip(
            made.routes.side(side), token.routes.side(side), reference.side(side), strict=True,
        )):
            assert mine.data.shape[-2] == 1 and its.data.shape[-2] == 64
            rows = mine.rows()
            assert bool((rows.amax(dim=-1) == 255).all())
            assert not mine.data[..., routing.widths[level]:].any()
            assert not its.data[..., routing.widths[level]:].any()
            assert_oracle_pair(rows, its.rows(), want.rows(), rule=PRODUCE_DIGIT, pair_atol=PRODUCE_DIGIT_ATOL,
                               what=f"{side} {level} digits")
            assert_oracle_pair(mine.scale, its.scale, want.scale, rule=PRODUCE_SCALE,
                               pair_atol=PRODUCE_PAIR_SCALE * its.scale.double().abs(), what=f"{side} {level} scale")
    assert_oracle_pair(made.values, token.values, values, rule=PRODUCE_VALUES,
                       pair_atol=PRODUCE_PAIR_VALUES_ATOL + PRODUCE_PAIR_VALUES_RTOL * token.values.double().abs(),
                       what="one-token producer values")


@pytest.mark.parametrize("width", [256, 12])
def test_a_decode_call_of_many_sequences_writes_each_as_the_call_of_that_sequence_alone(width):
    """A CTA holds up to 16 sequences, a row of the tensor step each, and a sequence's sums do not depend on its row:
    19 sequences, two groups, each bit for bit its own call. A 256-wide row tied by 16 read terms with their gains is the
    widest unit, 35 octets; a 12-wide one stores 17 scales from three lanes where its logits fill two."""
    from fsla.routing.types import entmax, tied

    layer, routing = biased_layer((width,), (entmax(1.5),), tuple((tied(),) for _ in range(16)),
                                   hidden=40, heads=2, d_v=8, seed=37)
    with torch.no_grad():
        x = torch.randn(19, 1, 40, device="cuda").bfloat16()
        weights = layer._weights(x)
        whole = launch_decode(x, routing, weights)
        for sequence in (0, 7, 15, 16, 18):
            alone = launch_decode(x[sequence : sequence + 1].contiguous(), routing, weights)
            assert torch.equal(whole.values[sequence : sequence + 1], alone.values)
            for side in ("write", "read"):
                assert torch.equal(whole.routes.rows(0, side)[sequence : sequence + 1], alone.routes.rows(0, side))
                assert torch.equal(whole.routes.scales(side)[0][sequence : sequence + 1], alone.routes.scales(side)[0])
    write, read = whole.routes.scales("write")[0], whole.routes.scales("read")[0]
    assert bool(torch.isfinite(read).all()) and bool((read > 0).all()) and bool((write > 0).all())
    tied_rows = whole.routes.rows(0, "write")[:, :, :, None].expand(19, 1, 2, 16, width)
    assert torch.equal(whole.routes.rows(0, "read").view(19, 1, 2, 16, width), tied_rows)


@pytest.mark.parametrize(("width", "hidden"), [(8, 1600), (32, 1600), (32, 1608)])
def test_decode_reuses_both_sum_slots_across_units(width, hidden):
    """The 17 independent rows with gains and the values make 18 units. On the B200 the grouped call
    assigns four or five units per CTA. Both slots are reused and the last tile ends with the narrower
    value unit. A single sequence gives each unit a CTA of its own."""
    from fsla.routing.types import entmax, softmax

    layer, routing = biased_layer((width,), (entmax(1.5),), tuple((softmax(),) for _ in range(16)),
                                   hidden=hidden, heads=4, d_v=16, seed=83)
    with torch.no_grad():
        x = torch.randn(113, 1, hidden, device="cuda", dtype=torch.bfloat16)
        weights = layer._weights(x)
        grouped = launch_decode(x, routing, weights)
        for index in (0, 15, 112):
            selected = slice(index, index + 1)
            alone = launch_decode(x[selected], routing, weights)
            assert torch.equal(grouped.values[selected], alone.values)
            for side in ("read", "write"):
                assert torch.equal(grouped.routes.rows(0, side)[selected], alone.routes.rows(0, side))
                assert torch.equal(grouped.routes.scales(side)[0][selected], alone.routes.scales(side)[0])


@pytest.mark.parametrize(("width", "biased"), [(79, False), (87, True), (96, True), (193, True)])
def test_decode_biases_follow_each_pass_and_its_gain_octets(width, biased):
    """Seventeen gains start in a mixed pass or on the next boundary. A different gain per term
    and a peak on the last routing column distinguish both sides of the split from a repeated box."""
    import fsla
    from fsla.routing.types import softmax, tied
    from tests.oracle.tolerances import PRODUCE_SCALE_RTOL

    routing = fsla.Routing(widths=(width,), write=fsla.RoutingTerm((softmax(),)),
                           read=tuple(fsla.RoutingTerm((tied(),)) for _ in range(16)), bias=biased)
    layer = fsla.FSLA(routing, hidden_size=1088, num_heads=2, d_v=8).cuda().eval()
    with torch.no_grad():
        layer.route_W.zero_()
        if biased:
            layer.route_bias.zero_()
            layer.route_bias[:, -1] = 4
        layer.gain_bias.copy_(torch.linspace(-3, 3, 34, device="cuda").view(2, 17))
        x = torch.zeros(9, 1, 1088, device="cuda", dtype=torch.bfloat16)
        weights = layer._weights(x)
        wide = type(weights)(route_W=weights.route_W.double(),
                             route_bias=weights.route_bias.double() if biased else None,
                             gain_bias=weights.gain_bias.double(), v_W=weights.v_W.double())
        ref = compose(x.double(), layer.routing, layer.routing.layout(), wide)[0]
        made = launch_decode(x, routing, weights)
    for side in ("read", "write"):
        got, want = made.routes.side(side)[0], ref.side(side)[0]
        torch.testing.assert_close(got.scale.double(), want.scale.double(), rtol=PRODUCE_SCALE_RTOL, atol=0)
        assert int((got.rows().int() - want.rows().int()).abs().max()) <= PRODUCE_DIGIT_ATOL


@pytest.mark.parametrize("stages", [5, 6, 7, 8])
def test_decode_projects_each_stage_once_through_the_last_copy(stages):
    """Each value channel selects the last element of a different stage. A wide routing row leaves four stages
    per copy, so the last copy holds one to four stages. Nine sequences exercise both halves of the tensor step."""
    from fsla.routing.types import entmax, tied

    hidden = 64 * stages
    layer, routing = biased_layer((256,), (entmax(1.5),), ((tied(),),), hidden=hidden, heads=1, d_v=8, seed=47)
    with torch.no_grad():
        x = torch.zeros(9, 1, hidden, device="cuda", dtype=torch.bfloat16)
        expected = torch.arange(1, 73, device="cuda", dtype=x.dtype).view(9, 1, 1, 8)
        expected[..., stages:] = 0
        x[..., 63::64] = expected[:, :, 0, :stages]
        layer.v_proj.weight.zero_()
        layer.v_proj.weight[:, 63::64] = torch.eye(8, stages, device="cuda")
        made = launch_decode(x, routing, layer._weights(x))
    assert torch.equal(made.values, expected)


@pytest.mark.parametrize(("hidden", "width"), [(1088, 225), (1096, 256)])
def test_decode_selects_routing_columns_across_the_first_ring_and_later_passes(hidden, width):
    """Each of three passes puts one input channel in a different logit. The first pass must reuse a slot
    after the register grant, both for multi-stage copies and for a final partial stage."""
    import fsla
    from fsla.routing.types import entmax, tied

    routing = fsla.Routing(widths=(width,), write=fsla.RoutingTerm((entmax(2.0),), gain=False),
                           read=(fsla.RoutingTerm((tied(),), gain=False),))
    layer = fsla.FSLA(routing, hidden_size=hidden, num_heads=1, d_v=8).cuda().eval()
    with torch.no_grad():
        x = torch.zeros(3, 1, hidden, device="cuda", dtype=torch.bfloat16)
        expected = torch.zeros(3, 1, 1, width, device="cuda", dtype=torch.uint8)
        layer.route_W.zero_()
        for sequence, (column, channel) in enumerate(((0, 0), (96, 640), (width - 1, hidden - 1))):
            x[sequence, 0, channel] = 4
            layer.route_W[0, column, channel] = 1
            expected[sequence, 0, 0, column] = 255
        made = launch_decode(x, routing, layer._weights(x))
    for side in ("write", "read"):
        assert torch.equal(made.routes.rows(0, side), expected)


def test_a_decode_call_of_two_ctas_laps_its_ring_and_writes_unit_max_rows():
    """One sequence and one write head of one 256-wide row and its values are two CTAs. The row with its tied term's
    gain is 33 octets, three passes, and a hidden width of seven stages takes two copies per pass, four stages then
    three. The six copies lap the ring. Every row's largest digit is 255, the tied
    term's digits are the write's, and each scale is finite and positive."""
    from fsla.routing.types import entmax, tied

    layer, routing = biased_layer((256,), (entmax(1.5),), ((tied(),),), hidden=448, heads=1, d_v=8, seed=43)
    with torch.no_grad():
        x = torch.randn(1, 1, 448, device="cuda").bfloat16()
        made = launch_decode(x, routing, layer._weights(x))
    write, read = made.routes.rows(0, "write"), made.routes.rows(0, "read")
    assert bool((write.amax(dim=-1) == 255).all()) and torch.equal(read.view_as(write), write)
    for side in ("write", "read"):
        scale = made.routes.scales(side)[0]
        assert bool(torch.isfinite(scale).all()) and bool((scale > 0).all())
    assert bool(torch.isfinite(made.values.float()).all())


def test_a_decode_call_of_another_length_is_refused_by_name():
    from fsla.routing.types import entmax, softmax

    layer, routing = biased_layer((16, 16), (entmax(1.5), softmax()), ((softmax(), entmax(1.5)),),
                                   hidden=64, heads=1, d_v=8, seed=41)
    x = torch.randn(1, 2, 64, device="cuda").bfloat16()
    with torch.no_grad(), pytest.raises(ValueError, match="a decode call of the producer is one token a sequence, got 2"):
        launch_decode(x, routing, layer._weights(x))
