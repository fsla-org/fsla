# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A missing mask means dense. For each present mask a zero bit guarantees a zero digit.
The tests check the producer's output, the prefill layout and the declaration's mask choices.

Symbols: ``B`` batch, ``T`` tokens, ``H`` heads, ``w`` a level's width, ``r`` a coefficient row, ``m`` its bit.
"""
from __future__ import annotations

import pytest
import torch

from fsla.operands.masks import PREFILL, Masks, mask_digits, pack_tokens, unpack_tokens
from fsla.ops.produce import produce_decode, produce_prefill
from fsla.routing.types import entmax, softmax, tied
from tests.conftest import build_layer

# --------------------------------------------------------------- the layouts, bit by bit


def test_the_prefill_layout_is_token_packed_bit_t_mod_32_of_word_t_div_32():
    """Verified against the definition, not against the packer's inverse: ``[B, H, ceil(T / 32), width]``, token ``t`` at
    bit ``t % 32`` of word ``t // 32``, the digit the last axis."""
    T, H, W = 70, 3, 5
    live = torch.zeros(2, T, H, W, dtype=torch.bool)
    live[1, 33, 2, 4] = True
    live[0, 0, 0, 0] = True
    live[0, 31, 1, 2] = True
    words = pack_tokens(live)
    assert words.dtype is torch.int32 and tuple(words.shape) == (2, H, 3, W)
    assert int(words[1, 2, 1, 4]) == 1 << 1
    assert int(words[0, 0, 0, 0]) == 1
    assert int(words[0, 1, 0, 2]) == -(1 << 31), "bit 31 is the sign bit of the int32 word"
    assert int((words != 0).sum()) == 3
    assert torch.equal(unpack_tokens(words, T), live)


def test_the_solve_stream_view_is_free():
    """The entmax kernels' stream axis is ``B * H`` with ``H`` inner, so their ``[B * H, ceil(T / 32), cols]`` words are
    the public ``[B, H, ceil(T / 32), cols]`` as a view."""
    B, H, T, W = 2, 3, 40, 4
    live = torch.rand(B, T, H, W) < 0.5
    words = pack_tokens(live)
    stream = words.reshape(B * H, words.shape[2], W)
    for b in range(B):
        for h in range(H):
            assert torch.equal(stream[b * H + h], words[b, h])
    assert stream.data_ptr() == words.data_ptr()


# --------------------------------------------------------------- the producer emits the consumer's layout


def _layer_and_x(T, routing=None):
    layer = build_layer(hidden_size=32, num_heads=2, d_v=32, widths=(16, 16), routing=routing)
    return layer, torch.randn(2, T, 32, dtype=torch.float64)


def test_the_prefill_producer_returns_its_masks_in_the_prefill_layout():
    """The softmax layer's prefill masks are absent on every level-side (dense)."""
    layer, x = _layer_and_x(70)
    routes, _values, masks, *_ = produce_prefill(x, layer.routing, layer._weights(x))
    assert masks.consumer == PREFILL
    masks.check(routes)
    assert masks.tensors() == ()
    for row in range(masks.read_terms + 1):
        for level in range(routes.topology.D):
            rows = mask_digits(routes, row, level)
            bits = masks.live(routes, row, level)
            assert bool((bits >= (rows != 0)).all()), "a mask covers every nonzero row digit"


def test_the_producer_covers_each_nonzero_digit_in_sparse_and_tied_levels():
    torch.manual_seed(137)
    layer, x = _layer_and_x(70, routing=[(entmax(1.5), tied()), (entmax(2.0), entmax(1.5))])
    routes, _, masks, _ = produce_prefill(x, layer.routing, layer._weights(x))
    for row in range(routes.read_terms + 1):
        for level in range(routes.topology.D):
            live = masks.live(routes, row, level)
            digits = mask_digits(routes, row, level)
            assert live.any() and (~live).any()
            assert not ((digits != 0) & ~live).any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("alpha,gap", [(1.5, 2 - 2 ** -10), (2.0, 1 - 2 ** -19)])
@torch.no_grad()
def test_producer_uses_the_strict_solve_support_before_gains_and_rounding(dtype, alpha, gap):
    layer = build_layer(hidden_size=32, num_heads=2, d_v=8, widths=(3,), routing=(entmax(alpha), tied()), bias=True)
    layer.route_W.zero_()
    layer.gain_bias.fill_(-1000)
    layer.route_bias.copy_(torch.tensor([[0., -gap, -3.], [0., -1 / (alpha - 1), -3.]]))
    x = torch.ones(2, 33, 32, dtype=dtype)
    routes, _, masks, density = produce_prefill(x, layer.routing, layer._weights(x), whole_tiles=True)
    assert masks.read[0][0] is masks.write[0]
    bits = masks.bits(1, 0, 64)
    assert bits[:, :33, :, 0].all() and bits[:, :33, 0, 1].all()
    assert not bits[:, :, 1, 1].any() and not bits[..., 2:].any() and not bits[:, 33:].any()
    assert not routes.write[0].data[..., 1].any() and not routes.write[0].scale.any()
    assert (density[:, 0] == 16).all() and (density[:, 1] == 7).all()


def test_the_producers_read_their_geometry_off_the_arguments_and_refuse_by_name():
    """`num_heads` is `route_W`'s leading extent, `hidden` is `x`'s last and `route_W`'s middle, `d_v` is `v_W`'s rows over the
    heads."""
    layer, x = _layer_and_x(4)
    weights = layer._weights(x)
    routes, values, *_ = produce_prefill(x, layer.routing, weights)
    assert (routes.term_planes, values.shape[-1]) == (2, 32)
    with pytest.raises(ValueError, match=r"x must be \[B, T, hidden\] with hidden = route_W's 32"):
        produce_prefill(x[..., :16], layer.routing, weights)
    with pytest.raises(ValueError, match=r"v_W must be \[H \* d_v, hidden\]"):
        produce_prefill(
            x, layer.routing, type(weights)(weights.route_W, weights.route_bias, weights.gain_bias, weights.v_W[:3])
        )
    with pytest.raises(ValueError, match=r"route_W must be \[H, columns, hidden\]"):
        produce_decode(
            x[:, :1], layer.routing, type(weights)(weights.route_W[0], weights.route_bias, weights.gain_bias, weights.v_W)
        )


def test_masks_are_validated_for_shape_and_dtype_and_never_for_values():
    layer, x = _layer_and_x(40, routing=(entmax(1.5), tied()))
    routes, _values, masks, _density = produce_prefill(x, layer.routing, layer._weights(x))
    everything_dead = Masks(PREFILL, tuple(tuple(torch.zeros_like(m) for m in head) for head in masks.read), masks.write)
    everything_dead.check(routes)
    short = Masks(PREFILL, ((masks.read[0][0][:, :, :1], *masks.read[0][1:]),), masks.write)
    with pytest.raises(ValueError, match=r"Masks.read\[0\]\[0\] \(prefill layout\)"):
        short.check(routes)
    wrong_dtype = Masks(PREFILL, ((masks.read[0][0].to(torch.int64), *masks.read[0][1:]),), masks.write)
    with pytest.raises(ValueError, match="int32"):
        wrong_dtype.check(routes)


def test_the_walk_rule_reads_the_declaration_alone():

    from fsla import Routing, RoutingTerm

    layer, _x = _layer_and_x(1)
    assert layer.routing.layout().mask_rows == ((False, False), (False, False))
    grouped = Routing((16, 16), RoutingTerm((entmax(1.5), softmax())),
                      (RoutingTerm((softmax(), softmax())), RoutingTerm((tied(), entmax(2.0)))))
    assert grouped.layout().mask_rows == ((False, False), (True, True), (True, False))
