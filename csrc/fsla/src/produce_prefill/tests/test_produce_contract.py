# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S CONTRACT AT ITS CALL FACTS (docs/specs/kernels/producer.md), on a card: a context no descriptor allows is
refused by name, a ValueError before the launch; a call of one CTA writes rows, masks and a density that agree with one
another; a CTA's run of several pairs of token blocks writes each pair as a call of that pair alone does; and a head
block's slice of the weights runs as those heads of the whole call do. The launch
against the fp64 composition is its oracle (`csrc/fsla/src/produce_prefill/tests/oracle_pair.py`).

Symbols: ``G`` read terms, ``H_w`` write heads, ``d_v`` value channels."""
from __future__ import annotations

import dataclasses

import pytest
import torch

from fsla.ops.produce import launch_decode, launch_prefill, produce_prefill
from tests.oracle.producer_inputs import biased_layer

pytestmark = [pytest.mark.cuda,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="the producer's launch is on a card")]


def test_producer_schemas_declare_all_writable_operands():
    from fsla.ops._ext import extension

    ops = extension()
    common = {"digits", "scales", "values"}
    for op, outputs in ((ops.produce_decode, common),
                        (ops.produce_prefill, common | {"masks", "density", "counts", "lo", "gains", "maxima"})):
        arguments = op.default._schema.arguments
        assert {a.name for a in arguments if a.alias_info and a.alias_info.is_write} == outputs


@pytest.mark.parametrize("launch", [launch_decode, launch_prefill])
@pytest.mark.parametrize("operand", ["x", "route_W", "route_bias", "gain_bias", "v_W"])
def test_direct_launch_refuses_each_gradient_source(launch, operand):
    from fsla.ops.validation import BackwardNotImplemented
    from fsla.routing.types import softmax

    term = (softmax(),)
    layer, routing = biased_layer((16,), term, (term,), hidden=64, heads=1, d_v=16, seed=14)
    layer.requires_grad_(False)
    x = torch.ones(1, 1, 64, dtype=torch.bfloat16, device="cuda")
    weights = layer._weights(x)
    source = x if operand == "x" else getattr(weights, operand)
    source.requires_grad_()
    with torch.enable_grad(), pytest.raises(BackwardNotImplemented, match="no reverse pass"):
        launch(x, routing, weights)
    with torch.no_grad():
        assert launch(x, routing, weights).values.shape == (1, 1, 1, 16)


@pytest.mark.parametrize("hidden, v_rows, words", [(60, 64, "a multiple of 8"), (64, 62, "even and at most 256")])
def test_the_producer_refuses_a_shape_outside_its_descriptors_by_name(hidden, v_rows, words):
    """The producer's call facts refuse (a ValueError, before the launch) a context no descriptor allows, naming the bound: a
    hidden width that is not a 16-byte row stride, an odd value width. The layer rounds its own ``d_v`` up to 8 (``FSLA``'s
    producer writes ``v`` at that width), so an odd ``d_v`` is stated by the weights: ``v_W`` holds ``H_w * d_v`` rows, 62
    of two heads is a ``d_v`` of 31."""
    import fsla
    from fsla.routing.types import entmax, softmax

    routing = fsla.Routing(widths=(4, 5), write=fsla.RoutingTerm((entmax(1.5), softmax())),
                           read=(fsla.RoutingTerm((entmax(1.5), softmax())),), bias=True)
    layer = fsla.FSLA(routing, hidden_size=hidden, num_heads=2, d_v=32).cuda().eval()
    x = torch.randn(1, 8, hidden, device="cuda").bfloat16()
    weights = layer._weights(x)
    weights = dataclasses.replace(weights, v_W=weights.v_W[:v_rows])
    with torch.no_grad(), pytest.raises(ValueError, match=words):
        launch_prefill(x, routing, weights)


@pytest.mark.parametrize("tokens", [40, 200])
def test_a_call_of_one_cta_writes_unit_max_rows_and_the_masks_and_density_of_those_rows(tokens):
    """One write head of one sequence is one CTA, of one token block (40 tokens) or two (200). Every row's largest digit
    is 255; a level that can make zeros has its mask, covering every nonzero digit, a tied term's
    the write side's own tensor; the density is that of the masks. The routing takes an entmax 1.5, a sparsemax and a
    softmax solve, a tied level, widths that are no multiple of 16, and a gain a term."""
    import fsla
    from fsla.operands.masks import density_of_masks
    from fsla.routing.types import entmax, softmax, tied

    routing = fsla.Routing(widths=(12, 20), write=fsla.RoutingTerm((entmax(1.5), softmax())),
                           read=(fsla.RoutingTerm((softmax(), entmax(2))), fsla.RoutingTerm((tied(), entmax(1.5)))),
                           bias=True)
    torch.manual_seed(11)
    layer = fsla.FSLA(routing, hidden_size=64, num_heads=1, d_v=32).cuda().eval()
    x = torch.randn(1, tokens, 64, device="cuda").bfloat16()
    with torch.no_grad():
        made = launch_prefill(x, routing, layer._weights(x))
    routes, masks, terms = made.routes, made.masks, len(routing.read)
    assert made.values.shape == (1, tokens, 1, 32) and bool(torch.isfinite(made.values.float()).all())
    for row in range(terms + 1):
        side = "write" if row == terms else "read"
        for level in range(2):
            rows = routes.rows(level, side)
            rows = rows[:, :, row:row + 1] if side == "read" else rows
            assert bool((rows.amax(dim=-1) == 255).all()), (row, level)
            if masks.entry(row, level) is not None:
                assert not ((rows != 0) & ~masks.live(routes, row, level)).any(), (row, level)
    assert masks.entry(terms, 0) is not None and masks.entry(terms, 1) is None
    assert masks.entry(1, 0) is masks.entry(terms, 0)
    assert torch.equal(made.density, density_of_masks(routes, masks))


@pytest.mark.parametrize("alpha,gap", [(1.5, 2 - 2 ** -10), (2.0, 1 - 2 ** -19)])
@torch.no_grad()
def test_sparse_support_survives_zero_bytes_and_zero_gains(alpha, gap):
    """The second logit clears the threshold in head zero and ties it in head one."""
    from fsla.routing.types import entmax, tied

    layer, routing = biased_layer((3,), (entmax(alpha),), ((tied(),),), hidden=64, heads=2, d_v=8, seed=8)
    layer.route_W.zero_()
    layer.route_bias.copy_(torch.tensor([[0., -gap, -3.], [0., -1 / (alpha - 1), -3.]], device="cuda"))
    layer.gain_bias.fill_(-1000)
    x = torch.ones(2, 33, 64, device="cuda", dtype=torch.bfloat16)
    weights = layer._weights(x)
    for saved in (False, True):
        made = launch_prefill(x, routing, weights, lo=saved, whole_tiles=True)
        bits = made.masks.bits(1, 0, 64)
        assert bits[:, :33, :, 0].all() and bits[:, :33, 0, 1].all()
        assert not bits[:, :, 1, 1].any() and not bits[..., 2:].any() and not bits[:, 33:].any()
        assert made.masks.entry(0, 0) is made.masks.entry(1, 0)
        assert not made.routes.write[0].data[..., 1].any() and not made.routes.write[0].scale.any()
        assert (made.density[:, 0] == 16).all() and (made.density[:, 1] == 7).all()
        if saved:
            assert not made.lo[1][0][..., 1].any()
            assert not made.gain.any() and (made.maxima[..., :33] > 0).all()
            assert not made.maxima[..., 33:].any()
        else:
            assert made.maxima is None


@pytest.mark.parametrize("gains,sides", [
    ((True, True, True), (0, 2)),
    ((True, False, True), (2,)),
    ((False, True, False), ()),
    ((True, True, False), (0,)),
])
@torch.no_grad()
def test_saved_maxima_are_per_distinct_solve_without_an_ungained_scale(gains, sides):
    import fsla

    write = fsla.RoutingTerm((fsla.softmax(),), gain=gains[0])
    read = (fsla.RoutingTerm((fsla.tied(),), gain=gains[1]), fsla.RoutingTerm((fsla.entmax(2),), gain=gains[2]))
    routing = fsla.Routing(widths=(4,), write=write, read=read, bias=True)
    layer = fsla.FSLA(routing, hidden_size=64, num_heads=2, d_v=8).cuda().eval()
    layer.route_W.zero_()
    layer.route_bias.zero_()
    layer.route_bias[:, 4] = 2
    layer.gain_bias.fill_(-1000)
    x = torch.ones(2, 3, 64, device="cuda", dtype=torch.bfloat16)
    made = launch_prefill(x, routing, layer._weights(x), lo=True)
    assert routing.layout().maximum_sides == sides
    assert made.maxima.shape == (2, 2, len(sides), 3) and made.maxima.is_contiguous()
    for column, side in enumerate(sides):
        expected = 0.25 if side == 0 else 1.0
        torch.testing.assert_close(made.maxima[:, :, column], torch.full_like(made.maxima[:, :, column], expected))


@pytest.mark.parametrize("sides, biased", [(5, False), (5, True), (2, True)])
def test_prefill_reuses_bias_lines_only_after_the_last_stage(sides, biased):
    """Each 129-wide row occupies a tile. Five tiles wrap both buffers and two reuse them
    across pairs. The first run spans two pairs on B200 and the last pair has 17 live tokens.
    Each head and side has its own winning column, changed by the bias when present."""
    import fsla
    from fsla.routing.types import entmax

    heads, width = 4, 129
    term = fsla.RoutingTerm((entmax(2.0),), gain=False)
    routing = fsla.Routing(widths=(width,), write=term, read=(term,) * (sides - 1), bias=biased)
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
        routes = launch_prefill(x, routing, layer._weights(x)).routes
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
    from fsla.routing.types import entmax, softmax, tied

    tokens, pair = 2900, 256
    routing = fsla.Routing(widths=(12, 20), write=fsla.RoutingTerm((entmax(1.5), softmax())),
                           read=(fsla.RoutingTerm((softmax(), entmax(2))), fsla.RoutingTerm((tied(), entmax(1.5)))),
                           bias=True)
    torch.manual_seed(13)
    layer = fsla.FSLA(routing, hidden_size=64, num_heads=16, d_v=32).cuda().eval()
    x = torch.randn(2, tokens, 64, device="cuda").bfloat16()
    with torch.no_grad():
        weights = layer._weights(x)
        whole = launch_prefill(x, routing, weights)
        for first in (0, pair, 2 * pair, 5 * pair, 11 * pair):
            last = min(first + pair, tokens)
            alone = launch_prefill(x[:, first:last].contiguous(), routing, weights)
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
    from fsla.routing.types import entmax, softmax

    depth = len(widths)
    write = tuple(softmax() if kind == _DENSE or level % 2 else entmax(1.5) for level in range(depth))
    read = tuple(softmax() if kind == _DENSE or level % 2 == 0 else entmax(1.5) for level in range(depth))
    routing = fsla.Routing(widths=widths, write=fsla.RoutingTerm(write),
                           read=tuple(fsla.RoutingTerm(read) for _ in range(terms)))
    torch.manual_seed(17)
    layer = fsla.FSLA(routing, hidden_size=hidden, num_heads=heads, d_v=64).cuda().bfloat16().eval()
    x = torch.randn(batch, tokens, hidden, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        made = launch_prefill(x, routing, layer._weights(x))
        torch.cuda.synchronize()
    for block in (*made.routes.write, *made.routes.read):
        assert block.data.shape == (batch, block.planes, tokens, block.width)
        assert block.data.data_ptr() % 128 == 0
        assert bool((block.data[:, :, [0, tokens - 1]].amax(dim=-1) == 255).all())


@pytest.mark.parametrize("decode", [False, True])
def test_a_head_blocks_slice_of_the_weights_runs_as_those_heads_of_the_whole_call(decode):
    """A segmented prefill hands the producer a head block's rows of each weight (`block_weights`). A write head's
    rows are a function of its own weights, so heads 1 and 2 of three write every plane bit for bit as the call of
    their slice does; the slice's biases start off a 16-byte boundary (five gains and 155 routing columns a head)."""
    import fsla
    from fsla.routing.types import entmax, softmax

    first, last = 1, 3
    routing = fsla.Routing(widths=(11, 20), write=fsla.RoutingTerm((entmax(1.5), softmax())),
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
        whole = (launch_decode if decode else launch_prefill)(x, routing, weights)
        part = (launch_decode if decode else launch_prefill)(x, routing, block)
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


@pytest.mark.parametrize("tokens", [1, 31, 32, 40, 64, 65, 129, 200, 19 * 256 + 17, 19 * 256 + 129])
def test_whole_prefill_tiles_extend_all_operands_with_inert_tokens(tokens):
    """The layer's output length may cross a mask word or a tile. Biases and gains cannot revive a tail.
    The standalone call remains at the input length and both calls agree on every real token.
    With two sequences and two heads, twenty pairs put the B200 on the two-block path. The final
    box then holds either 17 tokens and an empty block or one token in the second block."""
    from fsla.operands.masks import density_of_masks
    from fsla.routing.types import entmax, softmax, tied

    layer, routing = biased_layer((13, 35), (entmax(1.5), softmax()),
                                   ((tied(), entmax(2.0)), (softmax(), entmax(1.5))),
                                   hidden=72, heads=2, d_v=13, seed=53)
    physical = (tokens + 63) // 64 * 64
    with torch.no_grad():
        x = torch.randn(2, tokens, 72, device="cuda", dtype=torch.bfloat16)
        weights = layer._weights(x)
        direct = launch_prefill(x, routing, weights)
        routes, values, masks, density = produce_prefill(x, layer.routing, weights, whole_tiles=True)
        training = launch_prefill(x, routing, weights, lo=True, whole_tiles=True)
    assert direct.routes.tokens == tokens and routes.tokens == physical
    assert values.shape == (2, physical, 2, 16)
    assert torch.equal(values[:, :tokens], direct.values) and not values[:, tokens:].any()
    assert torch.equal(values, training.values)
    assert training.gain.shape[-1] == physical and not training.gain[..., tokens:].any()
    assert training.maxima.shape == (2, 2, 2, physical) and not training.maxima[..., tokens:].any()
    assert torch.equal(training.density, density)
    for side, residues in zip(("read", "write"), training.lo, strict=True):
        for level, block in enumerate(routes.side(side)):
            original = direct.routes.side(side)[level]
            assert torch.equal(block.data, original.data)
            assert torch.equal(block.scale[..., :tokens], original.scale)
            assert not block.rows()[:, tokens:].any() and not block.scale[..., tokens:].any()
            assert torch.equal(training.routes.side(side)[level].scale, block.scale)
            assert torch.equal(training.routes.side(side)[level].data, block.data)
            if tokens % 64:
                assert not residues[level][:, :, tokens:].any()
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
    from fsla.operands.masks import WORD_BITS
    from fsla.routing.types import entmax, softmax, tied

    layer, routing = biased_layer((13, 35), (entmax(1.5), softmax()), ((tied(), entmax(2.0)),),
                                   hidden=72, heads=2, d_v=13, seed=73)
    batch, tokens = (17, 1) if decode else (2, 65)
    with torch.no_grad():
        x = torch.randn(batch, tokens, 72, device="cuda", dtype=torch.bfloat16)
        made = (launch_decode if decode else launch_prefill)(x, routing, layer._weights(x))
    assert made.values.shape == (batch, tokens, 2, 16)
    assert not made.values[..., 13:].any()
    for side in ("read", "write"):
        for block, width in zip(made.routes.side(side), (13, 35), strict=True):
            assert not block.rows()[..., width:].any()
            if not decode:
                assert not block.data[:, :, tokens:].any()
    if not decode:
        for words, width in ((made.masks.entry(1, 0), 13), (made.masks.entry(0, 1), 35)):
            assert not words[..., width:].any()
            assert not (words[..., -1, :] >> (tokens % WORD_BITS)).any()


def test_a_level_width_outside_the_contract_is_refused_by_name_before_it_is_rounded():
    """The launch entry itself, handed a level width no routing can declare, refuses it by name: the width is checked
    before anything is derived from it."""
    from fsla.ops._ext import extension

    x = torch.zeros(1, 1, 64, device="cuda", dtype=torch.bfloat16)
    weights = torch.zeros(1, 8, 64, device="cuda", dtype=torch.bfloat16)
    values = torch.zeros(8, 64, device="cuda", dtype=torch.bfloat16)
    empty = torch.empty(0, device="cuda")
    with pytest.raises(RuntimeError, match="level width is 1 to 256, got 2147483647"):
        extension().produce_prefill(x, weights, None, torch.zeros(1, 0, device="cuda"), values, [], [], [],
                                    empty, empty, empty, [], None, None, [2 ** 31 - 1], [0, 0], [-1, -1], [])


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("case", ["same", "offset", "outputs", "adjacent"])
def test_raw_producer_checks_writable_byte_ranges_before_writing(decode, case):
    """Check views at the raw binding. Adjacent views of one allocation are valid.
    The counts sentinel detects a late refusal after the prefill memset."""
    from fsla.ops._ext import extension
    from fsla.ops.produce import decode_descriptor, prefill_descriptor
    from fsla.routing.types import softmax

    layer, routing = biased_layer((16,), (softmax(),), ((softmax(),),),
                                   hidden=64, heads=1, d_v=64, seed=29)
    buffer = torch.ones(128, device="cuda", dtype=torch.bfloat16)
    x = buffer[:64].view(1, 1, 64)
    start = {"same": 0, "offset": 56, "outputs": 64, "adjacent": 64}[case]
    values = buffer[start:start + 64].view(1, 1, 1, 64)
    shape = (1, 1, 1 if decode else 64, 16)
    digits = [torch.empty(shape, device="cuda", dtype=torch.uint8) for _ in range(2)]
    scales = [torch.empty((1, 1, 1), device="cuda") for _ in range(2)]
    if case == "outputs":
        scales[1] = values.view(torch.float32).flatten()[-4:-3].view(1, 1, 1)
    masks = [torch.empty(0, device="cuda", dtype=torch.int32) for _ in range(2)]
    density = torch.empty(0 if decode else (1, 1, 2, 1), device="cuda", dtype=torch.uint8)
    counts = torch.full((0,) if decode else (1, 1, 3), 73, device="cuda", dtype=torch.int64)
    with torch.no_grad():
        weights = layer._weights(x)
        desc = (decode_descriptor if decode else prefill_descriptor)(x, routing, weights)
        run = extension().produce_decode if decode else extension().produce_prefill
        outputs = (values,) if decode else (masks, values, density, counts, [], None, None)
        args = (x, weights.route_W.bfloat16(), weights.route_bias, weights.gain_bias,
                2 * torch.eye(64, device="cuda", dtype=torch.bfloat16),
                digits, scales, *outputs, [16], [0, 0], [0, 1],
                list(desc.words))
        if case == "adjacent":
            other = (prefill_descriptor if decode else decode_descriptor)(x, routing, weights)
            with pytest.raises(RuntimeError, match="descriptor"):
                run(*args[:-1], list(other.words))
            assert bool((counts == 73).all()) and bool((buffer == 1).all())
            digits[1] = digits[1].new_empty((1, 1, 64 if decode else 1, 16))
            with pytest.raises(RuntimeError, match="producer's rows"):
                run(*args)
            digits[1] = torch.empty_like(digits[0])
            run(*args)
            assert bool((values == 2).all()) and bool((x == 1).all())
        else:
            with pytest.raises(RuntimeError, match="overlap"):
                run(*args)
            assert bool((counts == 73).all()) and bool((buffer == 1).all())


@pytest.mark.parametrize("operand", ["route", "gain"])
@pytest.mark.parametrize("decode, first", [(True, 1), (True, 2), (True, 3), (True, 4), (False, 1)])
def test_bias_transfer_prefix_cannot_overlap_a_scale(operand, decode, first):
    """With one head the two untied rows and values have separate decode CTAs.
    The second scale precedes a logical bias slice. Only decode reads the aligned prefix."""
    from fsla.ops._ext import extension
    from fsla.ops.produce import decode_descriptor, prefill_descriptor
    from fsla.routing.types import softmax

    layer, routing = biased_layer((16,), (softmax(),), ((softmax(),),), hidden=64, heads=1, d_v=8, seed=37)
    x = torch.zeros(1, 1, 64, device="cuda", dtype=torch.bfloat16)
    width = 32 if operand == "route" else 2
    shared = torch.zeros(first + width, device="cuda")
    shared[0] = 73
    bias = shared[first:].view(1, width)
    scales = [torch.full((1, 1, 1), 73.0, device="cuda"), shared[:1].view(1, 1, 1)]
    shape = (1, 1, 1 if decode else 64, 16)
    digits = [torch.full(shape, 73, device="cuda", dtype=torch.uint8) for _ in range(2)]
    masks = [torch.empty(0, device="cuda", dtype=torch.int32) for _ in range(2)]
    values = torch.full((1, 1, 1, 8), 73, device="cuda", dtype=torch.bfloat16)
    density = torch.empty(0 if decode else (1, 1, 2, 1), device="cuda", dtype=torch.uint8)
    counts = torch.empty(0 if decode else (1, 1, 3), device="cuda", dtype=torch.int64)
    with torch.no_grad():
        weights = layer._weights(x)
        desc = (decode_descriptor if decode else prefill_descriptor)(x, routing, weights)
        run = extension().produce_decode if decode else extension().produce_prefill
        outputs = (values,) if decode else (masks, values, density, counts, [], None, None)
        args = (x, weights.route_W, bias if operand == "route" else weights.route_bias,
                bias if operand == "gain" else weights.gain_bias, weights.v_W,
                digits, scales, *outputs, [16], [0, 0], [0, 1], list(desc.words))
        if decode and first < 4:
            with pytest.raises(RuntimeError, match="overlap"):
                run(*args)
            assert all(bool((out == 73).all()) for out in (*scales, *digits, values))
        else:
            run(*args)
            assert 0 < shared[0].item() < 1
        assert not bias.any()


@pytest.mark.parametrize("decode, residue", [(True, False), (False, False), (False, True)])
@pytest.mark.parametrize("side", [0, 1])
def test_raw_routing_views_check_the_effective_base_before_any_write(decode, residue, side):
    """Exercise both output planes with views into an aligned allocation, including the lo planes."""
    from fsla.ops._ext import extension
    from fsla.ops.produce import decode_descriptor, prefill_descriptor
    from fsla.routing.types import softmax

    layer, routing = biased_layer((35,), (softmax(),), ((softmax(),),), hidden=64, heads=1, d_v=8, seed=81)
    x = torch.ones(1, 1, 64, device="cuda", dtype=torch.bfloat16)

    def output(shape, dtype):
        return torch.full(shape, 73, device="cuda", dtype=dtype)

    shape = (1, 1, 1 if decode else 64, 64)
    digits = [output(shape, torch.uint8) for _ in range(2)]
    scales = [output((1, 1, 1), torch.float32) for _ in range(2)]
    values = output((1, 1, 1, 8), torch.bfloat16)
    density, counts = output((1, 1, 2, 1), torch.uint8), output((1, 1, 3), torch.int64)
    masks = [output((0,), torch.int32) for _ in range(2)]
    lo = [output(shape, torch.uint8) for _ in range(2)] if residue else []
    gains = output((1, 1, 2, 1), torch.float32) if residue else None
    maxima = output((1, 1, 2, 1), torch.float32) if residue else None
    outputs = (values,) if decode else (masks, values, density, counts, lo, gains, maxima)
    target = lo if residue else digits
    n = digits[0].numel()
    arena = output((n + 256,), torch.uint8)
    with torch.no_grad():
        weights = layer._weights(x)
        desc = decode_descriptor(x, routing, weights) if decode else prefill_descriptor(x, routing, weights, lo=residue)
        run = extension().produce_decode if decode else extension().produce_prefill
        args = (x, weights.route_W, weights.route_bias, weights.gain_bias, weights.v_W,
                digits, scales, *outputs, [35], [0, 0], [0, 1], list(desc.words))
        for offset in (16, 32, 64, 112):
            target[side] = arena[offset:offset + n].view(shape)
            with pytest.raises(RuntimeError, match="128-byte alignment"):
                run(*args)
            for tensor in (arena, *digits, *scales, values, density, counts, *lo, gains, maxima):
                assert tensor is None or bool((tensor == 73).all())
        target[side] = arena[128:128 + n].view(shape)
        run(*args)
        assert bool((arena[:128] == 73).all()) and bool((arena[-128:] == 73).all())
        for plane in (*digits, *lo):
            assert not plane[..., 35:].any() and not plane[:, :, 1:].any()


@pytest.mark.parametrize("saved, planes, gains", [
    (False, 2, True), (False, 2, False), (False, 0, True),
    (True, 0, False), (True, 0, True), (True, 1, True), (True, 3, True), (True, 2, False),
    (True, 2, "wrong_shape"), (True, "wrong_shape", True),
])
def test_raw_producer_refuses_residue_mismatches_before_any_write(saved, planes, gains):
    """Pass a valid descriptor with inconsistent buffers. Even the counts memset must wait
    until the registered operation has checked the residual planes and gains."""
    from fsla.ops._ext import extension
    from fsla.ops.produce import prefill_descriptor
    from fsla.routing.types import softmax

    layer, routing = biased_layer((16,), (softmax(),), ((softmax(),),), hidden=64, heads=1, d_v=8, seed=31)
    x = torch.ones(1, 1, 64, device="cuda", dtype=torch.bfloat16)

    def output(shape, dtype):
        return torch.full(shape, 73, device="cuda", dtype=dtype)

    digits = [output((1, 1, 64, 16), torch.uint8) for _ in range(2)]
    scales = [output((1, 1, 1), torch.float32) for _ in range(2)]
    masks = [torch.empty(0, device="cuda", dtype=torch.int32) for _ in range(2)]
    values = output((1, 1, 1, 8), torch.bfloat16)
    density, counts = output((1, 1, 2, 1), torch.uint8), output((1, 1, 3), torch.int64)
    lo = [output(digits[0].shape, torch.uint8) for _ in range(2 if planes == "wrong_shape" else planes)]
    if planes == "wrong_shape":
        lo[1] = lo[1].flatten()
    gain = output((1, 1, 1 if gains == "wrong_shape" else 2, 1), torch.float32) if gains else None
    maxima = output((1, 1, 2, 1), torch.float32) if saved else None
    with torch.no_grad():
        weights = layer._weights(x)
        desc = prefill_descriptor(x, routing, weights, lo=saved)
        assert desc.kernel == "produce_prefill" and desc["residues"] == int(saved)
        with pytest.raises(RuntimeError, match="residues|lo plane needs|gains needs"):
            extension().produce_prefill(x, weights.route_W.bfloat16(), weights.route_bias, weights.gain_bias,
                                        weights.v_W.bfloat16(), digits, scales, masks, values, density, counts,
                                        lo, gain, maxima, [16], [0, 0], [0, 1], list(desc.words))
    for tensor in (*digits, *scales, values, density, counts, *lo, gain, maxima):
        assert tensor is None or bool((tensor == 73).all())


@torch.no_grad()
def test_raw_saved_maxima_require_their_own_complete_storage(monkeypatch):
    from types import SimpleNamespace

    from fsla.ops import produce
    from fsla.routing.types import softmax

    layer, routing = biased_layer((16,), (softmax(),), ((softmax(),),), hidden=64, heads=1, d_v=8, seed=11)
    x = torch.ones(1, 2, 64, device="cuda", dtype=torch.bfloat16)
    raw = produce.extension().produce_prefill
    args = []
    monkeypatch.setattr(produce, "extension", lambda: SimpleNamespace(produce_prefill=lambda *a: args.extend(a)))
    made = launch_prefill(x, routing, layer._weights(x), lo=True)
    counts = args[10].fill_(73)
    for bad, message in [(None, "residues"), (made.maxima[:, :, :1], "maxima needs"), (made.gain, "overlap")]:
        args[13] = bad
        with pytest.raises(RuntimeError, match=message):
            raw(*args)
        assert (counts == 73).all()


def _held_to_the_composition(routing, *, route_bias, gain_bias=None, hidden=64, route_weight=None, lo=False):
    """Compare one-token prefill and decode with the fp64 composition under the scale and digit
    tolerances. Use zero weights for bias-only cases and all-one inputs for specified weights."""
    import fsla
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
        for form, made in (("prefill", launch_prefill(x, routing, weights, lo=lo)),
                           ("decode", launch_decode(x, routing, weights))):
            for side in ("read", "write"):
                for level in range(ref.topology.D):
                    got, want = made.routes.side(side)[level], ref.side(side)[level]
                    scale = ((got.scale.double() - want.scale.double()).abs() / want.scale.double().abs()).max().item()
                    digit = (got.rows().int() - want.rows().int()).abs().max().item()
                    if not scale <= PRODUCE_SCALE_RTOL or digit > PRODUCE_DIGIT_ATOL:
                        misses.append(f"{form} {side} level {level}: scale off by {scale:.3g} of itself, a digit by {digit}")
    return misses


@pytest.mark.parametrize("lo", [False, True])
@pytest.mark.parametrize("opposite", [False, True])
def test_extreme_route_bias_does_not_poison_the_solve(lo, opposite):
    import fsla
    from fsla.routing.types import softmax

    largest = torch.finfo(torch.float32).max
    logits = torch.tensor([largest, -largest if opposite else 0.0]).repeat(2)
    term = fsla.RoutingTerm((softmax(),), gain=False)
    routing = fsla.Routing(widths=(2,), write=term, read=(term,), bias=True)
    assert not _held_to_the_composition(routing, route_bias=logits, lo=lo)


@pytest.mark.parametrize("widths", [(16, 16, 16), (13, 35, 17), (129, 57, 11)])
def test_prefill_held_rows_keep_their_columns_and_tails(widths):
    """The first chunk is reused in solve order. Exercise whole chunks, partial tails and a
    57-column row left in tensor memory between the held 129- and 11-column rows."""
    import fsla
    from fsla.routing.types import entmax, softmax, tied

    write = fsla.RoutingTerm((entmax(1.5), softmax(), entmax(2.0)), gain=False)
    read = fsla.RoutingTerm((tied(), tied(), tied()), gain=False)
    routing = fsla.Routing(widths=widths, write=write, read=(read,), bias=True)
    logits = torch.cat([torch.linspace(-2, 2, width).roll(3 * i) for i, width in enumerate(widths)])
    assert not _held_to_the_composition(routing, route_bias=logits)


def test_an_entmax_row_whose_support_changes_at_every_sweep_is_solved_within_the_rules():
    """A 256-wide entmax 1.5 row of plateaus under one top: the logits above each sweep's threshold are a different set
    than the sweep before's, so the threshold is exact only once the set stops changing."""
    import fsla
    from fsla.routing.types import entmax

    row = torch.tensor([0.0] + [-1.125] * 23 + [-1.5625] * 24 + [-1.75] * 88 + [-1.9375] * 120)
    routing = fsla.Routing(widths=(256,), write=fsla.RoutingTerm((entmax(1.5),), gain=False),
                           read=(fsla.RoutingTerm((entmax(1.5),), gain=False),), bias=True)
    assert not _held_to_the_composition(routing, route_bias=torch.cat([row, row]))


def test_a_softmax_row_is_the_same_under_a_large_common_shift():
    """Every logit 53,900: a softmax row is unchanged by a shift of all its logits, so each digit is 255 and the scale a
    sixteenth."""
    import fsla
    from fsla.routing.types import softmax

    routing = fsla.Routing(widths=(16,), write=fsla.RoutingTerm((softmax(),), gain=False),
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
    routing = fsla.Routing(widths=(width,), write=term, read=(term,), bias=True)
    assert not _held_to_the_composition(routing, route_bias=torch.full((2 * width,), shift))


@pytest.mark.parametrize("width, shift", [(16, 0.0), (16, 2.0 ** 22), (193, -(2.0 ** 22))])
def test_a_common_bias_preserves_small_contributions_across_hidden_stages(width, shift):
    """Eight stages contribute 1/8 each to the first logit. The sum gives a one-hot sparsemax
    row even when no individual contribution would survive addition to the common bias."""
    import fsla
    from fsla.routing.types import entmax, tied

    write = fsla.RoutingTerm((entmax(2.0),), gain=False)
    read = fsla.RoutingTerm((tied(),), gain=False)
    routing = fsla.Routing(widths=(width,), write=write, read=(read,), bias=True)
    weight = torch.zeros(1, width, 512)
    weight[0, 0, ::64] = 0.125
    assert not _held_to_the_composition(routing, route_bias=torch.full((width,), shift),
                                        hidden=512, route_weight=weight)


def test_each_packed_row_removes_its_own_bias_and_keeps_the_gains():
    """Opposite shifts on adjacent rows straddle lane and chunk boundaries. Tied levels
    share a projection row but use separate first-level gains."""
    from fsla.routing.types import entmax, tied

    sparse = entmax(2.0)
    layer, routing = biased_layer((13, 35), (sparse, sparse), ((tied(), sparse), (sparse, tied())),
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
            ref = launch_decode(x, routing, plain) if decode else launch_prefill(x, routing, plain, lo=True)
            got = launch_decode(x, routing, shifted) if decode else launch_prefill(x, routing, shifted, lo=True)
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
    routing = fsla.Routing(widths=(256,), write=write, read=(read,), bias=True)
    weight = torch.zeros(1, 256, 512)
    weight[0, 0, 0] = 3 / 65536
    misses = _held_to_the_composition(routing, route_bias=torch.full((256,), shift), hidden=512, route_weight=weight)
    assert not misses, "\n".join(misses)


def test_a_gain_far_below_zero_keeps_its_small_value():
    """A gain bias of -18 on zero logits: the gain is softplus(-18), about 1.5e-8, and the first level's scale is the
    row's largest value times it, never zero."""
    import fsla
    from fsla.routing.types import softmax

    routing = fsla.Routing(widths=(16,), write=fsla.RoutingTerm((softmax(),), gain=True),
                           read=(fsla.RoutingTerm((softmax(),), gain=True),), bias=True)
    assert not _held_to_the_composition(routing, route_bias=torch.zeros(32), gain_bias=-18.0)


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("hidden,gap", [(64, 64), (72, 72), (64, 8), (72, 8)])
def test_hidden_slice_keeps_batch_pitch_and_stops_at_the_token_boundary(monkeypatch, decode, hidden, gap):
    """A nonzero batch and token origin, distinct sequences and poison immediately past the slice."""
    from fsla.ops import produce
    from fsla.routing.types import entmax, softmax

    layer, routing = biased_layer((16,), (entmax(1.5),), ((softmax(),),), hidden=hidden, heads=1, d_v=8, seed=38)
    tokens = 1 if decode else 65
    pitch = (tokens + 2) * hidden + gap
    backing = torch.full((4, pitch), torch.nan, device="cuda", dtype=torch.bfloat16)
    x = backing[1:, hidden:(tokens + 1) * hidden].view(3, tokens, hidden).normal_()
    run = launch_decode if decode else launch_prefill
    options = {} if decode else {"whole_tiles": True}
    with torch.no_grad():
        weights = layer._weights(x)
        control = run(x.contiguous(), routing, weights, **options)
        native = produce.extension()
        seen = []

        def record(part, *args):
            seen.append((part.data_ptr(), part.stride(0)))
            return (native.produce_decode if decode else native.produce_prefill)(part, *args)

        from types import SimpleNamespace
        monkeypatch.setattr(produce, "extension", lambda: SimpleNamespace(produce_decode=record, produce_prefill=record))
        actual = run(x, routing, weights, **options)
    assert seen == [(x.data_ptr(), pitch)]
    assert torch.equal(actual.values, control.values)
    for side in ("read", "write"):
        got, want = actual.routes.side(side)[0], control.routes.side(side)[0]
        assert torch.equal(got.data, want.data) and torch.equal(got.scale, want.scale)
    if not decode:
        assert torch.equal(actual.density, control.density)
        assert torch.equal(actual.masks.entry(1, 0), control.masks.entry(1, 0))


@pytest.mark.parametrize("decode", [False, True])
@torch.no_grad()
def test_raw_hidden_refusals_precede_every_write(monkeypatch, decode):
    """The last sequence lies beyond the packed byte span. Reject an output there before clearing counters."""
    from types import SimpleNamespace

    from fsla.ops import produce
    from fsla.routing.types import softmax

    layer, routing = biased_layer((16,), (softmax(),), ((softmax(),),), hidden=64, heads=1, d_v=8, seed=11)
    tokens = 1 if decode else 3
    backing = torch.ones(1024, device="cuda", dtype=torch.bfloat16)
    x = backing.as_strided((2, tokens, 64), (512, 64, 1))
    native = produce.extension()
    raw = native.produce_decode if decode else native.produce_prefill
    args = []
    monkeypatch.setattr(produce, "extension", lambda: SimpleNamespace(
        produce_decode=lambda *a: args.extend(a), produce_prefill=lambda *a: args.extend(a)))
    (launch_decode if decode else launch_prefill)(x, routing, layer._weights(x))
    index = 7 if decode else 8
    values = args[index]
    values.fill_(73)
    if not decode:
        args[10].fill_(73)
    for offset, strides, message in [(1, (512, 64, 1), "16-byte alignment"),
                                     (0, (513, 64, 1), "batch pitch"),
                                     (0, (0, 64, 1), "batch pitch"),
                                     (0, (512, 128, 2), "contiguous hidden")]:
        args[0] = backing.as_strided(x.shape, strides, offset)
        with pytest.raises(RuntimeError, match=message):
            raw(*args)
    args[0] = x
    args[index] = backing[512:512 + values.numel()].view_as(values)
    with pytest.raises(RuntimeError, match="overlap"):
        raw(*args)
    assert bool((backing == 1).all()) and bool((values == 73).all())
    if not decode:
        assert bool((args[10] == 73).all())


@pytest.mark.parametrize("terms", [1, 4, 16])
@pytest.mark.parametrize("whole_tiles", [False, True])
@torch.no_grad()
def test_writer_density_follows_only_its_sequence_and_head(terms, whole_tiles):
    """Four distinct writers with multiple CTA runs, a partial tail and a read tied to each write."""
    import fsla
    from fsla.operands.masks import density_of_masks

    write = fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax(), fsla.entmax(2), fsla.softmax()), gain=False)
    read = fsla.RoutingTerm((fsla.tied(), fsla.entmax(1.5), fsla.tied(), fsla.softmax()), gain=False)
    routing = fsla.Routing(widths=(16, 13, 16, 16), write=write, read=(read,) * terms)
    layer = fsla.FSLA(routing, hidden_size=64, num_heads=2, d_v=8).cuda().eval()
    layer.route_W.zero_()
    layout = routing.layout()
    for h in range(2):
        for level in (0, 2):
            layer.route_W[h, layout.write_columns(level).start, h] = 4
        for g in range(terms):
            layer.route_W[h, layout.read_columns(g, 1).start, h] = 4 if g % 2 == 0 else 0
    x = torch.zeros(2, 513, 64, dtype=torch.bfloat16, device="cuda")
    lengths = ((0, 128), (320, 513))
    for b, row in enumerate(lengths):
        for h, n in enumerate(row):
            x[b, :n, h] = 1

    def run(part):
        made = launch_prefill(part, routing, layer._weights(part), whole_tiles=whole_tiles)
        assert made.density.shape == (len(part), 2, terms + 1, 4) and made.density.is_contiguous()
        assert torch.equal(made.density, density_of_masks(made.routes, made.masks))
        return made.density

    got = run(x)
    total = (576 if whole_tiles else 513) * 16
    live = 513 * 16 - 15 * torch.tensor(lengths, device=x.device)
    expected = (((512 * live + total) // (2 * total)).clamp(1, 256) - 1).byte()
    assert torch.equal(got[:, :, -1, 0], expected)
    assert torch.equal(got[:, :, :-1, 0], expected.unsqueeze(-1).expand(-1, -1, terms))
    assert (got[:, :, -1, 1] == 207).all()
    assert torch.equal(got, run(x.flip(0)).flip(0))
    assert torch.equal(got, torch.cat([run(part) for part in x.split(1)]))


@torch.no_grad()
def test_raw_prefill_accepts_naturally_aligned_density_and_counts(monkeypatch):
    """Shift both outputs by one element. Preserve their neighbors across repeated multi-CTA runs."""
    from types import SimpleNamespace

    from fsla.ops import produce
    from fsla.routing.types import entmax, softmax, tied

    layer, routing = biased_layer((13, 16), (entmax(1.5), softmax()), ((tied(), entmax(2)),),
                                  hidden=64, heads=2, d_v=16, seed=37)
    x = torch.randn(2, 513, 64, device="cuda", dtype=torch.bfloat16)
    raw = produce.extension().produce_prefill
    args = []
    monkeypatch.setattr(produce, "extension", lambda: SimpleNamespace(produce_prefill=lambda *a: args.extend(a)))
    launch_prefill(x, routing, layer._weights(x), whole_tiles=True)
    raw(*args)
    density, counts = args[9:11]

    def shifted(tensor):
        storage = tensor.new_full((tensor.numel() + 2,), 73)
        view = storage[1:-1].view_as(tensor)
        assert view.data_ptr() % 16 == tensor.element_size()
        return storage, view

    density_storage, args[9] = shifted(density)
    count_storage, args[10] = shifted(counts)
    for _ in range(2):
        raw(*args)
        assert torch.equal(args[9], density) and torch.equal(args[10], counts)
        for storage in (density_storage, count_storage):
            assert storage[0].item() == storage[-1].item() == 73

    # An otherwise valid density view inside counts must fail before the counter reset.
    args[10].fill_(73)
    args[9] = args[10].view(torch.uint8).flatten()[1:1 + density.numel()].view_as(density)
    with pytest.raises(RuntimeError, match="overlap"):
        raw(*args)
    assert (count_storage == 73).all()


@pytest.mark.parametrize("pooled", ["density", "counts"])
@torch.no_grad()
def test_pooled_producer_outputs_are_refused_before_writes(monkeypatch, pooled):
    from types import SimpleNamespace

    from fsla.ops import produce
    from fsla.routing.types import softmax

    layer, routing = biased_layer((16,), (softmax(),), ((softmax(),),), hidden=64, heads=2, d_v=8, seed=11)
    x = torch.zeros(2, 65, 64, device="cuda", dtype=torch.bfloat16)
    raw = produce.extension().produce_prefill
    args = []
    monkeypatch.setattr(produce, "extension", lambda: SimpleNamespace(produce_prefill=lambda *a: args.extend(a)))
    launch_prefill(x, routing, layer._weights(x))
    index = 9 if pooled == "density" else 10
    args[index] = args[index][0, 0]
    outputs = (*args[5], *args[6], *args[7], args[8], args[9], args[10])
    for output in outputs:
        output.fill_(73)
    with pytest.raises(RuntimeError, match=pooled):
        raw(*args)
    assert all(bool((output == 73).all()) for output in outputs)
