# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Stored producer operands and analytic controls for activation gradients."""
from dataclasses import replace

import pytest
import torch

from fsla.operands.masks import PREFILL, Masks, pack_tokens, unpack_tokens
from fsla.ops.produce import Produced, _bundle
from fsla.routing.producer import Routing, RoutingTerm
from fsla.routing.types import entmax, softmax, tied
from tests.oracle.stored_vjp import saved_vjp
from tests.oracle.tolerances import assert_bf16_publication


def _cases():
    dense, sparse, root = softmax(), entmax(2), entmax(1.5)
    for widths, levels, terms in (
        ((16,) * 4, (dense,) * 4, 4),
        ((16,) * 4, (dense, root) * 2, 4),
        ((16,) * 3, (root, dense, root), 4),
        ((256, 256), (root, dense), 1),
    ):
        yield Routing(widths, RoutingTerm(levels), (RoutingTerm(levels),) * terms, bias=True)
    yield Routing((3, 5, 17, 65), RoutingTerm((sparse, root, dense, root)),
                  (RoutingTerm((tied(), root, tied(), sparse), gain=False),
                   RoutingTerm((sparse, tied(), root, tied()))), bias=True)
    yield Routing((1, 33, 129), RoutingTerm((dense, sparse, dense), gain=False),
                  (RoutingTerm((tied(), tied(), sparse), gain=False),))
    yield Routing((256,), RoutingTerm((sparse,)), (RoutingTerm((tied(),)),) * 16, bias=True)
    yield Routing((16,), RoutingTerm((sparse,)), (RoutingTerm((tied(),)),) * 16, bias=True)
    yield Routing((16,), RoutingTerm((sparse,), gain=False), (RoutingTerm((tied(),), gain=True),))
    for kind in (dense, root):
        yield Routing((15,), RoutingTerm((kind,)), (RoutingTerm((kind,)),), bias=True)
    # Both parities of every column span, including the second vector at 128.
    spans = RoutingTerm((dense, root, dense))
    yield Routing((6, 7, 130), spans, (spans,), bias=True)


def _fixture(routing, logical):
    """Dyadic probabilities and cotangents isolate the ownership and reduction program."""
    layout = routing.layout()
    b, h, t = 2, 2, -(-logical // 64) * 64
    shape = (b, h, t)
    rng = torch.Generator().manual_seed(914)
    token = torch.arange(t)
    live = token < logical
    gains = torch.randint(0, 2, (b, h, layout.gain_columns, t), generator=rng).float() * 64 * live
    maxima = torch.empty(b, h, len(layout.maximum_sides), t)
    digits, scales, gradients = [], [], []
    masks = [[] for _ in range(layout.read_terms + 1)]
    for i, (width, padded) in enumerate(zip(layout.widths, layout.topology.padded_widths, strict=True)):
        planes = []
        for side in range(layout.read_terms + 1):
            activation = layout.write[i] if not side else layout.terms[side - 1][i]
            if side and layout.read_columns(side - 1, i) is None:
                bytes_, maximum, words = planes[0][:3]
            else:
                # A distinct rotation per token catches word selection, bit 31 and row pitch errors.
                d = torch.arange(padded)
                rank = (d - token[:, None] - side - i) % width
                valid = (d < width) & live[:, None]
                count = 4 ** ((width.bit_length() - 1) // 2)
                mass = 1 / count
                high = (rank < count).byte() * 255
                active = rank <= count if activation == entmax(1.5) else rank < count
                if activation == entmax(2):
                    # Keep gains dyadic and include a live bit with a zero byte.
                    mass = 1.0 if width == 1 else 0.5
                    high = (rank < min(2, width)).byte() * 255
                    active = rank < min(4, width)
                maximum = torch.full(shape, mass) * live
                bytes_ = (high * valid).expand(*shape, padded).contiguous()
                words = pack_tokens((active & valid)[None, :, None, :].expand(b, t, h, padded))
                if not i and side in layout.maximum_sides:
                    maxima[:, :, layout.maximum_sides.index(side)] = maximum
            masks[side].append(words if layout.mask_rows[side - 1][i] else None)
            slot = None if i else layout.gain_offsets[side]
            scale = maximum if slot is None else maximum * gains[:, :, slot]
            da = torch.randint(-3, 4, bytes_.shape, generator=rng).float()
            # A three-digit sparsemax divides by three, including tied uses.
            if width == 3:
                da *= 3
            if layout.mask_rows[side - 1][i]:
                da.masked_fill_(~unpack_tokens(words, t).transpose(1, 2), torch.finfo(da.dtype).max)
            actual = layout.read_activation(side - 1, i) if side else layout.write[i]
            if actual != entmax(2):
                da.masked_fill_(bytes_ == 0, torch.finfo(da.dtype).max)
            da[..., width:] = torch.finfo(da.dtype).max
            da[:, :, logical:] = -torch.finfo(da.dtype).max
            planes.append((bytes_, maximum, words, scale, da))
        for group in (planes[:1], planes[1:]):
            for column, arrays in ((0, digits), (3, scales), (4, gradients)):
                arrays.append(torch.stack([v[column] for v in group], 2).flatten(1, 2))
    made = Produced(_bundle(layout, digits, scales), torch.empty(0), Masks(PREFILL, masks[1:], masks[0]),
                    torch.empty(0), gains, maxima)
    return made, gradients


def _wide_boundary_fixture():
    """Distinct exact gradients on both sides of digit 128, including live U8 zeros."""
    term = RoutingTerm((entmax(2),), gain=False)
    routing = Routing((256,), term, (term,), bias=True)
    made, gradients = _fixture(routing, logical=1)
    # An active pair in each half. Only the middle pair has a nonzero digit.
    columns = [0, 127, 128, 255]
    support = torch.zeros(2, 64, 2, 256, dtype=torch.bool)
    support[:, 0, :, columns] = True
    words = pack_tokens(support)
    made = replace(made, masks=Masks(PREFILL, ((words,),), (words,)))
    for side in (made.routes.write, made.routes.read):
        side[0].data.zero_()
        side[0].data[:, :, 0, columns[1:3]] = 255
    expected = torch.zeros(2, 64, 2, 512, dtype=torch.bfloat16)
    for side, values, dz in ((0, [8., 3., -3., 0.], [6., 1., -5., -2.]),
                             (1, [0., 0., -4., 0.], [1., 1., -3., 1.])):
        gradients[side][:, :, 0, columns] = torch.tensor(values)
        expected[:, 0, :, [side * 256 + c for c in columns]] = torch.tensor(dz, dtype=torch.bfloat16)
    return routing, made, gradients, expected


def test_wide_boundary_fixture_has_exact_gradients():
    routing, made, gradients, expected = _wide_boundary_fixture()
    read, write = (tuple(x.transpose(1, 2) for x in gradients[i::2]) for i in (1, 0))
    assert torch.equal(saved_vjp(made, routing, read, write), expected.double())


def test_publication_interval_keeps_exact_zeros_and_unambiguous_roundings():
    expected = torch.tensor([0., 0., 1.], dtype=torch.float64)
    error = torch.tensor([0., 2.0 ** -22, 2.0 ** -22], dtype=torch.float64)
    actual = torch.tensor([0., 2.0 ** -23, 1.], dtype=torch.bfloat16)
    assert_bf16_publication(actual, expected, error, what="planted publication")
    for index, bad in enumerate((2.0 ** -23, 2.0 ** -21, 1. + 2.0 ** -7)):
        wrong = actual.clone()
        wrong[index] = bad
        with pytest.raises(AssertionError, match="1 of 3 slots"):
            assert_bf16_publication(wrong, expected, error, what="planted publication")


def test_softmax_normalizes_surviving_digits_without_changing_gain_derivative():
    term = RoutingTerm((softmax(),))
    routing = Routing((3,), term, (term,))
    made, gradients = _fixture(routing, logical=1)
    made.routes.write[0].data[:, :, 0, :3] = torch.tensor([255, 128, 0], dtype=torch.uint8)
    made.maxima[:, :, 0, 0] = 0.25
    made.gain[:, :, 0, 0] = 2
    gradients[0][:, :, 0, :3] = torch.tensor([3., -2., torch.finfo(torch.float32).max])
    read, write = (tuple(x.transpose(1, 2) for x in gradients[i::2]) for i in (1, 0))
    expected = saved_vjp(made, routing, read, write)
    p = torch.tensor([255., 128., 0.], dtype=torch.float64) / 383
    dp = torch.tensor([6., -4., 0.], dtype=torch.float64)
    dz = p * (dp - p @ dp)
    torch.testing.assert_close(expected[:, 0, :, :3], dz.expand(2, 2, 3))
    gain = 0.25 * (3. - 2. * 128 / 255) * -torch.expm1(torch.tensor(-2., dtype=torch.float64))
    torch.testing.assert_close(expected[:, 0, :, 6], gain.expand(2, 2))
