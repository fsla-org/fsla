# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S CONTRACT AT ITS CALL FACTS (docs/specs/kernels/producer.md), on a card: a context no descriptor allows is
refused by name, a ValueError before the launch; a call of one CTA writes rows, masks and a density that agree with one
another; a CTA's run of several pairs of token blocks writes each pair as a call of that pair alone does; and a head
block's slice of the weights runs as those heads of the whole call do. The launch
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


@pytest.mark.parametrize("sides, biased", [(5, False), (5, True), (2, True)])
def test_prefill_reuses_bias_lines_only_after_the_last_stage(sides, biased):
    """Each 129-wide row occupies a tile. Five tiles wrap both buffers and two reuse them
    across pairs. The first run spans two pairs on B200 and the last pair has 17 live tokens.
    Each head and side has its own winning column, changed by the bias when present."""
    import fsla
    from fsla.ops.produce import launch
    from fsla.routing.types import entmax

    heads, width = 4, 129
    term = fsla.RoutingTerm((entmax(2.0),), gain=False)
    routing = fsla.Routing(topology=(width,), write=term, read=(term,) * (sides - 1), bias=biased)
    layer = fsla.FSLA(routing, hidden_size=256, num_heads=heads, d_v=8).cuda().eval()
    x = torch.ones(1, 37 * 256 + 17, 256, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        index = torch.arange(heads * sides, device="cuda").view(heads, sides)
        signal = torch.nn.functional.one_hot(index, width)
        layer.route_W.zero_()
        layer.route_W[..., ::64] = signal.flatten(1).unsqueeze(-1) * 0.25
        if biased:
            signal = torch.nn.functional.one_hot(width - 1 - index, width)
            layer.route_bias.copy_(signal.flatten(1) * 2)
        routes = launch(x, routing, layer._weights(x)).routes
    expected = signal.byte() * 255
    for side, rows in (("write", expected[:, 0]), ("read", expected[:, 1:].reshape(-1, width))):
        actual = routes.rows(0, side)
        assert torch.equal(actual, rows.expand_as(actual))
        assert bool((routes.scales(side)[0] == 1.0).all())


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


@pytest.mark.parametrize("decode", [False, True])
def test_a_head_blocks_slice_of_the_weights_runs_as_those_heads_of_the_whole_call(decode):
    """A segmented prefill hands the producer a head block's rows of each weight (`block_weights`). A write head's
    rows are a function of its own weights, so heads 1 and 2 of three write every plane bit for bit as the call of
    their slice does; the slice's biases start off a 16-byte boundary (five gains and 155 routing columns a head)."""
    import fsla
    from fsla.ops.produce import launch
    from fsla.routing.types import entmax, softmax

    first, last = 1, 3
    routing = fsla.Routing(topology=(11, 20), write=fsla.RoutingTerm((entmax(1.5), softmax())),
                           read=tuple(fsla.RoutingTerm((softmax(), entmax(1.5))) for _ in range(4)), bias=True)
    torch.manual_seed(23)
    layer = fsla.FSLA(routing, hidden_size=64, num_heads=3, d_v=32).cuda().eval()
    with torch.no_grad():
        layer.route_bias.normal_(std=0.5)
        layer.gain_bias.normal_(std=0.5)
        x = torch.randn(1, 1 if decode else 300, 64, device="cuda").bfloat16()
        weights = layer._weights(x)
        block = dataclasses.replace(weights, route_W=weights.route_W[first:last], v_W=weights.v_W[first * 32 : last * 32],
                                    route_bias=weights.route_bias[first:last], gain_bias=weights.gain_bias[first:last])
        assert block.gain_bias.data_ptr() % 16 != 0 or block.route_bias.data_ptr() % 16 != 0
        whole = launch(x, routing, weights, decode=decode)
        part = launch(x, routing, block, decode=decode)
    terms = len(routing.read)
    assert torch.equal(whole.values[:, :, first:last], part.values)
    for level in range(2):
        assert torch.equal(whole.routes.rows(level, "write")[:, :, first:last], part.routes.rows(level, "write"))
        assert torch.equal(whole.routes.rows(level, "read")[:, :, first * terms : last * terms],
                           part.routes.rows(level, "read"))
    for mine, its in zip(whole.routes.scales("write"), part.routes.scales("write"), strict=True):
        assert torch.equal(mine[:, first:last], its)
    for mine, its in zip(whole.routes.scales("read"), part.routes.scales("read"), strict=True):
        assert torch.equal(mine[:, first * terms : last * terms], its)


def _decode_layer(widths, write, read, *, hidden, heads, d_v, seed):
    """A layer of the declared routing with drawn biases, and its routing."""
    import fsla

    routing = fsla.Routing(topology=widths, write=fsla.RoutingTerm(write),
                           read=tuple(fsla.RoutingTerm(term) for term in read), bias=True)
    torch.manual_seed(seed)
    layer = fsla.FSLA(routing, hidden_size=hidden, num_heads=heads, d_v=d_v).cuda().eval()
    with torch.no_grad():
        layer.route_bias.normal_(std=0.5)
        layer.gain_bias.normal_(std=0.5)
    return layer, routing


@pytest.mark.parametrize("tokens", [1, 31, 32, 40, 64, 65, 129, 200, 19 * 256 + 17, 19 * 256 + 129])
def test_whole_prefill_tiles_extend_all_operands_with_inert_tokens(tokens):
    """The layer's output length may cross a mask word or a tile. Biases and gains cannot revive a tail.
    The standalone call remains at the input length and both calls agree on every real token.
    With two sequences and two heads, twenty pairs put the B200 on the two-block path. The final
    box then holds either 17 tokens and an empty block or one token in the second block."""
    from fsla.ops.produce import launch
    from fsla.routing.masks import density_of_masks
    from fsla.routing.types import entmax, softmax, tied

    layer, routing = _decode_layer((13, 35), (entmax(1.5), softmax()),
                                   ((tied(), entmax(2.0)), (softmax(), entmax(1.5))),
                                   hidden=72, heads=2, d_v=13, seed=53)
    physical = (tokens + 63) // 64 * 64
    with torch.no_grad():
        x = torch.randn(2, tokens, 72, device="cuda", dtype=torch.bfloat16)
        weights = layer._weights(x)
        direct = launch(x, routing, weights)
        routes, values, masks, density = layer._produce(x, weights, whole_tiles=True)
        training = launch(x, routing, weights, lo=True, whole_tiles=True)
    assert direct.routes.tokens == tokens and routes.tokens == physical
    assert values.shape == (2, physical, 2, 16)
    assert torch.equal(values[:, :tokens], direct.values) and not values[:, tokens:].any()
    assert torch.equal(values, training.values)
    assert training.gain.shape[-1] == physical and not training.gain[..., tokens:].any()
    for side, residues in zip(("read", "write"), training.lo, strict=True):
        for level, block in enumerate(routes.side(side)):
            original = direct.routes.side(side)[level]
            assert torch.equal(block.data, original.data)
            assert torch.equal(block.scale[..., :tokens], original.scale)
            assert not block.rows()[:, tokens:].any() and not block.scale[..., tokens:].any()
            assert torch.equal(training.routes.side(side)[level].scale, block.scale)
            if tokens % 64:
                assert not residues[level][:, :, -1, :, tokens % 64:, :].any()
    masks.check(routes)
    for row in range(masks.read_terms + 1):
        for level in range(routes.topology.D):
            if masks.entry(row, level) is not None:
                assert torch.equal(masks.live(routes, row, level)[:, :tokens],
                                   direct.masks.live(direct.routes, row, level))
                assert not masks.bits(row, level, physical)[:, tokens:].any()
    assert torch.equal(density, density_of_masks(routes, masks))


@pytest.mark.parametrize("decode", [False, True])
def test_only_the_declared_routing_and_value_channels_are_live(decode):
    """The two heads each end with three zero value channels. Both sides have a partial digit block and
    a whole padded block. Prefill also has a partial token tile and mask word, decode a partial sequence group."""
    from fsla.ops.produce import launch
    from fsla.routing.masks import WORD_BITS
    from fsla.routing.types import entmax, softmax, tied

    layer, routing = _decode_layer((13, 35), (entmax(1.5), softmax()), ((tied(), entmax(2.0)),),
                                   hidden=72, heads=2, d_v=13, seed=73)
    batch, tokens = (17, 1) if decode else (2, 65)
    with torch.no_grad():
        x = torch.randn(batch, tokens, 72, device="cuda", dtype=torch.bfloat16)
        made = launch(x, routing, layer._weights(x), decode=decode)
    assert made.values.shape == (batch, tokens, 2, 16)
    assert not made.values[..., 13:].any()
    for side in ("read", "write"):
        for block, width in zip(made.routes.side(side), (13, 35), strict=True):
            assert not block.rows()[..., width:].any()
            if not decode:
                assert not block.data[:, :, -1, :, 1:, :].any()
    if not decode:
        for words, width in ((made.masks.entry(1, 0), 13), (made.masks.entry(0, 1), 35)):
            assert not words[..., width:].any()
            assert not (words[..., -1, :] >> (tokens % WORD_BITS)).any()


@pytest.mark.parametrize("terms", [1, 4, 16])
def test_decode_allocates_only_the_active_digit_lines(terms):
    from fsla.ops.produce import launch
    from fsla.routing.types import softmax

    levels = (softmax(), softmax())
    layer, routing = _decode_layer((256, 256), levels, (levels,) * terms, hidden=64, heads=4, d_v=64, seed=31)
    with torch.no_grad():
        x = torch.randn(1, 1, 64, device="cuda", dtype=torch.bfloat16)
        weights = layer._weights(x)
        compact = launch(x, routing, weights, decode=True).routes
        tiled = launch(x, routing, weights).routes

    def digit_bytes(bundle):
        return sum(block.data.untyped_storage().nbytes() for block in bundle.write + bundle.read)

    assert digit_bytes(compact) == 4 * 2 * 256 * (1 + terms)
    assert digit_bytes(tiled) == 64 * digit_bytes(compact)


def test_a_decode_call_is_its_tokens_prefill_call_within_a_digit_and_makes_no_mask():
    """A decode call (docs/specs/kernels/producer.md#decode-mode) is the decode form's
    (docs/specs/kernels/producer/blackwell.md#the-decode-form): its rows are the one-token prefill call's within a digit,
    its scales and values within their roundings, and it makes no mask and no density. Widths that are no multiple of
    8, every solve, tied levels and a hidden width that is no multiple of 64."""
    from fsla.ops.produce import launch
    from fsla.routing.types import entmax, softmax, tied

    layer, routing = _decode_layer(
        (12, 100, 20), (entmax(1.5), softmax(), entmax(2.0)),
        ((tied(), entmax(1.5), softmax()), (softmax(), tied(), entmax(1.5))), hidden=72, heads=3, d_v=16, seed=31)
    with torch.no_grad():
        x = torch.randn(5, 1, 72, device="cuda").bfloat16()
        weights = layer._weights(x)
        made, token = launch(x, routing, weights, decode=True), launch(x, routing, weights)
    assert made.masks is None and made.density is None
    for level in range(3):
        for side in ("write", "read"):
            mine, its = made.routes.rows(level, side).int(), token.routes.rows(level, side).int()
            assert int((mine - its).abs().max()) <= 1 and bool((mine.amax(dim=-1) == 255).all())
    for side in ("write", "read"):
        for mine, its in zip(made.routes.scales(side), token.routes.scales(side), strict=True):
            assert bool(((mine - its).abs() <= 1e-4 * its.abs()).all())
    mine, its = made.values.float(), token.values.float()
    assert bool(((mine - its).abs() <= its.abs() / 64 + 1e-3).all())


@pytest.mark.parametrize("width", [256, 12])
def test_a_decode_call_of_many_sequences_writes_each_as_the_call_of_that_sequence_alone(width):
    """A CTA holds up to 16 sequences, a row of the tensor step each, and a sequence's sums do not depend on its row:
    19 sequences, two groups, each bit for bit its own call. A 256-wide row tied by 16 read terms with their gains is the
    widest unit, 35 octets; a 12-wide one stores 17 scales from three lanes where its logits fill two."""
    from fsla.ops.produce import launch
    from fsla.routing.types import entmax, tied

    layer, routing = _decode_layer((width,), (entmax(1.5),), tuple((tied(),) for _ in range(16)),
                                   hidden=40, heads=2, d_v=8, seed=37)
    with torch.no_grad():
        x = torch.randn(19, 1, 40, device="cuda").bfloat16()
        weights = layer._weights(x)
        whole = launch(x, routing, weights, decode=True)
        for sequence in (0, 7, 15, 16, 18):
            alone = launch(x[sequence : sequence + 1].contiguous(), routing, weights, decode=True)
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
    from fsla.ops.produce import launch
    from fsla.routing.types import entmax, softmax

    layer, routing = _decode_layer((width,), (entmax(1.5),), tuple((softmax(),) for _ in range(16)),
                                   hidden=hidden, heads=4, d_v=16, seed=83)
    with torch.no_grad():
        x = torch.randn(113, 1, hidden, device="cuda", dtype=torch.bfloat16)
        weights = layer._weights(x)
        grouped = launch(x, routing, weights, decode=True)
        for index in (0, 15, 112):
            selected = slice(index, index + 1)
            alone = launch(x[selected], routing, weights, decode=True)
            assert torch.equal(grouped.values[selected], alone.values)
            for side in ("read", "write"):
                assert torch.equal(grouped.routes.rows(0, side)[selected], alone.routes.rows(0, side))
                assert torch.equal(grouped.routes.scales(side)[0][selected], alone.routes.scales(side)[0])


@pytest.mark.parametrize(("width", "biased"), [(79, False), (87, True), (96, True), (193, True)])
def test_decode_biases_follow_each_pass_and_its_gain_octets(width, biased):
    """Seventeen gains start in a mixed pass or on the next boundary. A different gain per term
    and a peak on the last routing column distinguish both sides of the split from a repeated box."""
    import fsla
    from fsla.ops.produce import launch
    from fsla.routing.composition import compose
    from fsla.routing.types import softmax, tied
    from tests.oracle.tolerances import PRODUCE_DIGIT_ATOL, PRODUCE_SCALE_RTOL

    routing = fsla.Routing(topology=(width,), write=fsla.RoutingTerm((softmax(),)),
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
        made = launch(x, routing, weights, decode=True)
    for side in ("read", "write"):
        got, want = made.routes.side(side)[0], ref.side(side)[0]
        torch.testing.assert_close(got.scale.double(), want.scale.double(), rtol=PRODUCE_SCALE_RTOL, atol=0)
        assert int((got.rows().int() - want.rows().int()).abs().max()) <= PRODUCE_DIGIT_ATOL


@pytest.mark.parametrize("stages", [5, 6, 7, 8])
def test_decode_projects_each_stage_once_through_the_last_copy(stages):
    """Each value channel selects the last element of a different stage. A wide routing row leaves four stages
    per copy, so the last copy holds one to four stages. Nine sequences exercise both halves of the tensor step."""
    from fsla.ops.produce import launch
    from fsla.routing.types import entmax, tied

    hidden = 64 * stages
    layer, routing = _decode_layer((256,), (entmax(1.5),), ((tied(),),), hidden=hidden, heads=1, d_v=8, seed=47)
    with torch.no_grad():
        x = torch.zeros(9, 1, hidden, device="cuda", dtype=torch.bfloat16)
        expected = torch.arange(1, 73, device="cuda", dtype=x.dtype).view(9, 1, 1, 8)
        expected[..., stages:] = 0
        x[..., 63::64] = expected[:, :, 0, :stages]
        layer.v_proj.weight.zero_()
        layer.v_proj.weight[:, 63::64] = torch.eye(8, stages, device="cuda")
        made = launch(x, routing, layer._weights(x), decode=True)
    assert torch.equal(made.values, expected)


@pytest.mark.parametrize(("hidden", "width"), [(1088, 225), (1096, 256)])
def test_decode_selects_routing_columns_across_the_first_ring_and_later_passes(hidden, width):
    """Each of three passes puts one input channel in a different logit. The first pass must reuse a slot
    after the register grant, both for multi-stage copies and for a final partial stage."""
    import fsla
    from fsla.ops.produce import launch
    from fsla.routing.types import entmax, tied

    routing = fsla.Routing(topology=(width,), write=fsla.RoutingTerm((entmax(2.0),), gain=False),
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
        made = launch(x, routing, layer._weights(x), decode=True)
    for side in ("write", "read"):
        assert torch.equal(made.routes.rows(0, side), expected)


def test_a_decode_call_of_two_ctas_laps_its_ring_and_writes_unit_max_rows():
    """One sequence and one write head of one 256-wide row and its values are two CTAs. The row with its tied term's
    gain is 33 octets, three passes, and a hidden width of seven stages takes two copies per pass, four stages then
    three. The six copies lap the ring. Every row's largest digit is 255, the tied
    term's digits are the write's, and each scale is finite and positive."""
    from fsla.ops.produce import launch
    from fsla.routing.types import entmax, tied

    layer, routing = _decode_layer((256,), (entmax(1.5),), ((tied(),),), hidden=448, heads=1, d_v=8, seed=43)
    with torch.no_grad():
        x = torch.randn(1, 1, 448, device="cuda").bfloat16()
        made = launch(x, routing, layer._weights(x), decode=True)
    write, read = made.routes.rows(0, "write"), made.routes.rows(0, "read")
    assert bool((write.amax(dim=-1) == 255).all()) and torch.equal(read.view_as(write), write)
    for side in ("write", "read"):
        scale = made.routes.scales(side)[0]
        assert bool(torch.isfinite(scale).all()) and bool((scale > 0).all())
    assert bool(torch.isfinite(made.values.float()).all())


def test_a_decode_call_of_another_length_is_refused_by_name():
    from fsla.ops.produce import launch
    from fsla.routing.types import entmax, softmax

    layer, routing = _decode_layer((16, 16), (entmax(1.5), softmax()), ((softmax(), entmax(1.5)),),
                                   hidden=64, heads=1, d_v=8, seed=41)
    x = torch.randn(1, 2, 64, device="cuda").bfloat16()
    with torch.no_grad(), pytest.raises(ValueError, match="a decode call of the producer is one token a sequence, got 2"):
        launch(x, routing, layer._weights(x), decode=True)


def test_a_level_width_outside_the_contract_is_refused_by_name_before_it_is_rounded():
    """The launch entry itself, handed a level width no routing can declare, refuses it by name: the width is checked
    before anything is derived from it."""
    from fsla.ops._ext import extension

    x = torch.zeros(1, 1, 64, device="cuda", dtype=torch.bfloat16)
    weights = torch.zeros(1, 8, 64, device="cuda", dtype=torch.bfloat16)
    values = torch.zeros(8, 64, device="cuda", dtype=torch.bfloat16)
    empty = torch.empty(0, device="cuda")
    with pytest.raises(RuntimeError, match="level width is 1 to 256, got 2147483647"):
        extension().produce(x, weights, None, torch.zeros(1, 0, device="cuda"), values, [], [], [], empty, empty, empty, [],
                            None, [2 ** 31 - 1], [0, 0], [-1, -1], [])


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("case", ["same", "offset", "outputs", "adjacent"])
def test_raw_producer_checks_writable_byte_ranges_before_writing(decode, case):
    """Check views at the raw binding. Adjacent views of one allocation are valid.
    The counts sentinel detects a late refusal after the prefill memset."""
    from fsla.ops._ext import extension
    from fsla.ops.produce import producer_descriptor
    from fsla.routing.types import softmax

    layer, routing = _decode_layer((16,), (softmax(),), ((softmax(),),),
                                   hidden=64, heads=1, d_v=64, seed=29)
    buffer = torch.ones(128, device="cuda", dtype=torch.bfloat16)
    x = buffer[:64].view(1, 1, 64)
    start = {"same": 0, "offset": 56, "outputs": 64, "adjacent": 64}[case]
    values = buffer[start:start + 64].view(1, 1, 1, 64)
    shape = (1, 1, 1, 1, 1 if decode else 64, 16)
    digits = [torch.empty(shape, device="cuda", dtype=torch.uint8) for _ in range(2)]
    scales = [torch.empty((1, 1, 1), device="cuda") for _ in range(2)]
    if case == "outputs":
        scales[1] = values.view(torch.float32).flatten()[-4:-3].view(1, 1, 1)
    masks = [torch.empty(0, device="cuda", dtype=torch.int32) for _ in range(2)]
    density = torch.empty(0 if decode else (2, 1), device="cuda", dtype=torch.uint8)
    counts = torch.full((0 if decode else 3,), 73, device="cuda", dtype=torch.int64)
    with torch.no_grad():
        weights = layer._weights(x)
        desc = producer_descriptor(x, routing, weights, decode=decode)
        args = (x, weights.route_W.bfloat16(), weights.route_bias, weights.gain_bias,
                2 * torch.eye(64, device="cuda", dtype=torch.bfloat16),
                digits, scales, masks, values, density, counts, [], None, [16], [0, 0], [0, 1],
                list(desc.words))
        if case == "adjacent":
            digits[1] = digits[1].new_empty((1, 1, 1, 1, 64 if decode else 1, 16))
            with pytest.raises(RuntimeError, match="producer's rows"):
                extension().produce(*args)
            digits[1] = torch.empty_like(digits[0])
            extension().produce(*args)
            assert bool((values == 2).all()) and bool((x == 1).all())
        else:
            with pytest.raises(RuntimeError, match="overlap"):
                extension().produce(*args)
            assert bool((counts == 73).all()) and bool((buffer == 1).all())


@pytest.mark.parametrize("operand", ["route", "gain"])
@pytest.mark.parametrize("decode, first", [(True, 1), (True, 2), (True, 3), (True, 4), (False, 1)])
def test_bias_transfer_prefix_cannot_overlap_a_scale(operand, decode, first):
    """With one head the two untied rows and values have separate decode CTAs.
    The second scale precedes a logical bias slice. Only decode reads the aligned prefix."""
    from fsla.ops._ext import extension
    from fsla.ops.produce import producer_descriptor
    from fsla.routing.types import softmax

    layer, routing = _decode_layer((16,), (softmax(),), ((softmax(),),), hidden=64, heads=1, d_v=8, seed=37)
    x = torch.zeros(1, 1, 64, device="cuda", dtype=torch.bfloat16)
    width = 32 if operand == "route" else 2
    shared = torch.zeros(first + width, device="cuda")
    shared[0] = 73
    bias = shared[first:].view(1, width)
    scales = [torch.full((1, 1, 1), 73.0, device="cuda"), shared[:1].view(1, 1, 1)]
    shape = (1, 1, 1, 1, 1 if decode else 64, 16)
    digits = [torch.full(shape, 73, device="cuda", dtype=torch.uint8) for _ in range(2)]
    masks = [torch.empty(0, device="cuda", dtype=torch.int32) for _ in range(2)]
    values = torch.full((1, 1, 1, 8), 73, device="cuda", dtype=torch.bfloat16)
    density = torch.empty(0 if decode else (2, 1), device="cuda", dtype=torch.uint8)
    counts = torch.empty(0 if decode else 3, device="cuda", dtype=torch.int64)
    with torch.no_grad():
        weights = layer._weights(x)
        desc = producer_descriptor(x, routing, weights, decode=decode)
        args = (x, weights.route_W, bias if operand == "route" else weights.route_bias,
                bias if operand == "gain" else weights.gain_bias, weights.v_W,
                digits, scales, masks, values, density, counts, [], None, [16], [0, 0], [0, 1], list(desc.words))
        if decode and first < 4:
            with pytest.raises(RuntimeError, match="overlap"):
                extension().produce(*args)
            assert all(bool((out == 73).all()) for out in (*scales, *digits, values))
        else:
            extension().produce(*args)
            assert 0 < shared[0].item() < 1
        assert not bias.any()


@pytest.mark.parametrize("saved, planes, gains", [
    (False, 2, True), (False, 2, False), (False, 0, True),
    (True, 0, False), (True, 0, True), (True, 1, True), (True, 3, True), (True, 2, False),
    (True, 2, "wrong_shape"), (True, "wrong_shape", True),
])
def test_raw_producer_refuses_residue_mismatches_before_any_write(saved, planes, gains):
    """Pass a valid descriptor with inconsistent buffers. Even the counts memset must wait
    until the registered operation has checked the residual planes and gains."""
    from fsla.ops._ext import extension
    from fsla.ops.produce import producer_descriptor
    from fsla.routing.types import softmax

    layer, routing = _decode_layer((16,), (softmax(),), ((softmax(),),), hidden=64, heads=1, d_v=8, seed=31)
    x = torch.ones(1, 1, 64, device="cuda", dtype=torch.bfloat16)

    def output(shape, dtype):
        return torch.full(shape, 73, device="cuda", dtype=dtype)

    digits = [output((1, 1, 1, 1, 64, 16), torch.uint8) for _ in range(2)]
    scales = [output((1, 1, 1), torch.float32) for _ in range(2)]
    masks = [torch.empty(0, device="cuda", dtype=torch.int32) for _ in range(2)]
    values = output((1, 1, 1, 8), torch.bfloat16)
    density, counts = output((2, 1), torch.uint8), output((3,), torch.int64)
    lo = [output(digits[0].shape, torch.uint8) for _ in range(2 if planes == "wrong_shape" else planes)]
    if planes == "wrong_shape":
        lo[1] = lo[1].flatten()
    gain = output((1, 1, 1 if gains == "wrong_shape" else 2, 1), torch.float32) if gains else None
    with torch.no_grad():
        weights = layer._weights(x)
        desc = producer_descriptor(x, routing, weights, lo=saved)
        assert desc.kernel == "produce" and desc["residues"] == int(saved)
        with pytest.raises(RuntimeError, match="residues|lo plane needs|gains needs"):
            extension().produce(x, weights.route_W.bfloat16(), weights.route_bias, weights.gain_bias,
                                weights.v_W.bfloat16(), digits, scales, masks, values, density, counts,
                                lo, gain, [16], [0, 0], [0, 1], list(desc.words))
    for tensor in (*digits, *scales, values, density, counts, *lo, gain):
        assert tensor is None or bool((tensor == 73).all())


def _held_to_the_composition(routing, *, route_bias, gain_bias=None, hidden=64, route_weight=None):
    """Compare one-token prefill and decode with the fp64 composition under the scale and digit
    tolerances. Use zero weights for bias-only cases and all-one inputs for specified weights."""
    import fsla
    from fsla.ops.produce import launch
    from fsla.routing.composition import compose
    from tests.oracle.tolerances import PRODUCE_DIGIT_ATOL, PRODUCE_SCALE_RTOL

    torch.manual_seed(47)
    layer = fsla.FSLA(routing, hidden_size=hidden, num_heads=1, d_v=8).cuda().eval()
    misses = []
    with torch.no_grad():
        if route_weight is None:
            layer.route_W.zero_()
            x = torch.randn(3, 1, hidden, device="cuda").bfloat16()
        else:
            layer.route_W.copy_(route_weight)
            x = torch.ones(1, 1, hidden, device="cuda", dtype=torch.bfloat16)
        layer.route_bias.copy_(route_bias.to(layer.route_bias).expand_as(layer.route_bias))
        if gain_bias is not None:
            layer.gain_bias.fill_(gain_bias)
        weights = layer._weights(x)
        wide = type(weights)(route_W=weights.route_W.double(), route_bias=weights.route_bias.double(),
                             gain_bias=weights.gain_bias.double(), v_W=weights.v_W.double())
        ref = compose(x.double(), layer.routing, layer.routing.layout(), wide)[0]
        for form, made in (("prefill", launch(x, routing, weights)), ("decode", launch(x, routing, weights, decode=True))):
            for side in ("read", "write"):
                for level in range(ref.topology.D):
                    got, want = made.routes.side(side)[level], ref.side(side)[level]
                    scale = ((got.scale.double() - want.scale.double()).abs() / want.scale.double().abs()).max().item()
                    digit = (got.rows().int() - want.rows().int()).abs().max().item()
                    if not scale <= PRODUCE_SCALE_RTOL or digit > PRODUCE_DIGIT_ATOL:
                        misses.append(f"{form} {side} level {level}: scale off by {scale:.3g} of itself, a digit by {digit}")
    return misses


@pytest.mark.parametrize("widths", [(16, 16, 16), (13, 35, 17), (129, 57, 11)])
def test_prefill_held_rows_keep_their_columns_and_tails(widths):
    """The first chunk is reused in solve order. Exercise whole chunks, partial tails and a
    57-column row left in tensor memory between the held 129- and 11-column rows."""
    import fsla
    from fsla.routing.types import entmax, softmax, tied

    write = fsla.RoutingTerm((entmax(1.5), softmax(), entmax(2.0)), gain=False)
    read = fsla.RoutingTerm((tied(), tied(), tied()), gain=False)
    routing = fsla.Routing(topology=widths, write=write, read=(read,), bias=True)
    logits = torch.cat([torch.linspace(-2, 2, width).roll(3 * i) for i, width in enumerate(widths)])
    assert not _held_to_the_composition(routing, route_bias=logits)


def test_an_entmax_row_whose_support_changes_at_every_sweep_is_solved_within_the_rules():
    """A 256-wide entmax 1.5 row of plateaus under one top: the logits above each sweep's threshold are a different set
    than the sweep before's, so the threshold is exact only once the set stops changing."""
    import fsla
    from fsla.routing.types import entmax

    row = torch.tensor([0.0] + [-1.125] * 23 + [-1.5625] * 24 + [-1.75] * 88 + [-1.9375] * 120)
    routing = fsla.Routing(topology=(256,), write=fsla.RoutingTerm((entmax(1.5),), gain=False),
                           read=(fsla.RoutingTerm((entmax(1.5),), gain=False),), bias=True)
    assert not _held_to_the_composition(routing, route_bias=torch.cat([row, row]))


def test_a_softmax_row_is_the_same_under_a_large_common_shift():
    """Every logit 53,900: a softmax row is unchanged by a shift of all its logits, so each digit is 255 and the scale a
    sixteenth."""
    import fsla
    from fsla.routing.types import softmax

    routing = fsla.Routing(topology=(16,), write=fsla.RoutingTerm((softmax(),), gain=False),
                           read=(fsla.RoutingTerm((softmax(),), gain=False),), bias=True)
    assert not _held_to_the_composition(routing, route_bias=torch.full((32,), 53900.0))


@pytest.mark.parametrize(("alpha", "width", "shift"), [
    (2.0, 192, 53900.0), (2.0, 256, 131072.0), (1.5, 256, 4194304.0),
    (2.0, 13, 4194304.0), (1.5, 13, -4194304.0),
])
def test_a_sparse_solve_preserves_its_scale_under_a_large_common_shift(alpha, width, shift):
    """A uniform row has scale 1 / width even when an absolute FP32 threshold would lose its low bits.
    Exercise the held and tensor-memory rows in prefill and the same two sides in decode."""
    import fsla
    from fsla.routing.types import entmax

    term = fsla.RoutingTerm((entmax(alpha),), gain=False)
    routing = fsla.Routing(topology=(width,), write=term, read=(term,), bias=True)
    assert not _held_to_the_composition(routing, route_bias=torch.full((2 * width,), shift))


@pytest.mark.parametrize("width, shift", [(16, 0.0), (16, 2.0 ** 22), (193, -(2.0 ** 22))])
def test_a_common_bias_preserves_small_contributions_across_hidden_stages(width, shift):
    """Eight stages contribute 1/8 each to the first logit. The sum gives a one-hot sparsemax
    row even when no individual contribution would survive addition to the common bias."""
    import fsla
    from fsla.routing.types import entmax, tied

    write = fsla.RoutingTerm((entmax(2.0),), gain=False)
    read = fsla.RoutingTerm((tied(),), gain=False)
    routing = fsla.Routing(topology=(width,), write=write, read=(read,), bias=True)
    weight = torch.zeros(1, width, 512)
    weight[0, 0, ::64] = 0.125
    assert not _held_to_the_composition(routing, route_bias=torch.full((width,), shift),
                                        hidden=512, route_weight=weight)


def test_each_packed_row_removes_its_own_bias_and_keeps_the_gains():
    """Opposite shifts on adjacent rows straddle lane and chunk boundaries. Tied levels
    share a projection row but use separate first-level gains."""
    from fsla.ops.produce import launch
    from fsla.routing.types import entmax, tied

    sparse = entmax(2.0)
    layer, routing = _decode_layer((13, 35), (sparse, sparse), ((tied(), sparse), (sparse, tied())),
                                   hidden=64, heads=2, d_v=8, seed=43)
    x = torch.ones(1, 1, 64, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        layer.route_W.zero_()
        layer.route_W[:, [0, 13, 48, 83], 0] = 3 / 65536
        weights = layer._weights(x)
        bias = torch.cat([torch.full((width,), offset, device="cuda") for width, offset in
                          [(13, 4096.0), (35, -2048.0), (35, 1024.0), (13, -4096.0)]])
        shifted = dataclasses.replace(weights, route_bias=torch.stack((bias, -bias)))
        plain = dataclasses.replace(weights, route_bias=torch.zeros_like(shifted.route_bias))
        for decode in (False, True):
            ref = launch(x, routing, plain, lo=not decode, decode=decode)
            got = launch(x, routing, shifted, lo=not decode, decode=decode)
            for side in ("write", "read"):
                for level in range(2):
                    assert torch.equal(got.routes.rows(level, side), ref.routes.rows(level, side))
                    assert torch.equal(got.routes.scales(side)[level], ref.routes.scales(side)[level])
            if not decode:
                assert torch.equal(got.gain, ref.gain)


@pytest.mark.parametrize("shift", [0.0, 1024.0, -2048.0])
def test_small_projection_beside_a_common_bias(shift):
    """A projection smaller than the bias spacing must survive across all three decode passes."""
    import fsla
    from fsla.routing.types import entmax, tied

    write = fsla.RoutingTerm((entmax(2.0),), gain=False)
    read = fsla.RoutingTerm((tied(),), gain=False)
    routing = fsla.Routing(topology=(256,), write=write, read=(read,), bias=True)
    weight = torch.zeros(1, 256, 512)
    weight[0, 0, 0] = 3 / 65536
    misses = _held_to_the_composition(routing, route_bias=torch.full((256,), shift), hidden=512, route_weight=weight)
    assert not misses, "\n".join(misses)


def test_a_gain_far_below_zero_keeps_its_small_value():
    """A gain bias of -18 on zero logits: the gain is softplus(-18), about 1.5e-8, and the first level's scale is the
    row's largest value times it, never zero."""
    import fsla
    from fsla.routing.types import softmax

    routing = fsla.Routing(topology=(16,), write=fsla.RoutingTerm((softmax(),), gain=True),
                           read=(fsla.RoutingTerm((softmax(),), gain=True),), bias=True)
    assert not _held_to_the_composition(routing, route_bias=torch.zeros(32), gain_bias=-18.0)
