# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Host checks of the readout arithmetic on joint planes, including the single bf16 store."""
from __future__ import annotations

import pytest
import torch

import fsla
from fsla.ops.carry import output_planes, scale_products
from fsla.ops.constants import READOUT_EPS
from fsla.ops.produce import produce_prefill
from tests.oracle.readout import model

B, T, H, DV = 2, 96, 2, 64
#: one bf16 rounding of the result (half its unit in the last place, 2^-8 of it), over the fp32 operations' few ulps
OUTPUT_ROUNDING = 2.0 ** -8 + 2.0 ** -20


def _routes(depth: int, read_terms: int = 1):
    """A layer's producer's bundle over random tokens on the CPU, ``depth`` levels of 16 digits."""
    torch.manual_seed(depth)
    levels = (fsla.softmax(),) * depth
    routing = fsla.Routing(topology=(16,) * depth, write=fsla.RoutingTerm(levels),
                           read=(fsla.RoutingTerm(levels),) * read_terms)
    layer = fsla.FSLA(routing, hidden_size=32, num_heads=H, d_v=DV)
    x = torch.randn(B, T, 32)
    routes, _values, _masks, _density = produce_prefill(x, layer.routing, layer._weights(x))
    return routes


def _planes(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """``(num, den)``: fp32 joint planes, the den nonnegative and some of it zero (a cold read)."""
    generator = torch.Generator().manual_seed(seed)
    num = torch.randn(B, H, T, DV, generator=generator)
    den = torch.rand(B, H, T, generator=generator) * 4.0
    den[:, :, :8] = 0.0
    return num, den


def test_the_host_model_is_the_readouts_definition_within_its_bf16_rounding():
    num, den = _planes()
    y = model(num, den)
    want = (num.double() / (den.double() + READOUT_EPS).unsqueeze(-1)).transpose(1, 2)
    assert y.dtype is torch.bfloat16 and tuple(y.shape) == (B, T, H, DV)
    assert y.is_contiguous()
    err = (y.double() - want).abs()
    assert bool((err <= OUTPUT_ROUNDING * want.abs()).all()), float((err / want.abs().clamp_min(1e-30)).max())


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_products_are_per_write_head_and_per_term(depth):
    routes = _routes(depth, read_terms=3)
    writer, reader = scale_products(routes)
    for side, product, unit in (("write", writer, 255.0 ** -depth), ("read", reader, 1.0)):
        expected = torch.tensor(unit)
        for scale in routes.scales(side):
            expected = expected * scale
        assert product.is_contiguous() and torch.equal(product, expected)
    num, den = output_planes(routes, torch.empty(B, T, H, DV))
    assert num.shape == (B, H, T, DV) and den.shape == (B, H, T)
    assert num.is_contiguous() and den.is_contiguous()


def test_terms_are_scaled_before_one_division_per_head():
    routes = _routes(2, read_terms=3)
    first, second = routes.scales("read")
    first.copy_(torch.tensor([1., 0.5, 0., 0.5, 0.25, 1.]).view(1, -1, 1))
    second.fill_(0.5)
    second[:, :, 0] = 0
    num = torch.tensor([2., -2., 100., 4., 8., -1.]).view(1, 1, -1, 1).expand(B, T, -1, DV)
    den = torch.tensor([1., 8., 9., 1., 2., 4.]).view(1, 1, -1).expand(B, T, -1)
    _, reader = scale_products(routes)
    weights = reader.transpose(1, 2)
    joint_num = (num * weights.unsqueeze(-1)).unflatten(2, (H, 3)).sum(3)
    joint_den = (den * weights).unflatten(2, (H, 3)).sum(3)
    y = model(joint_num.transpose(1, 2).contiguous(), joint_den.transpose(1, 2).contiguous())
    assert tuple(y.shape) == (B, T, H, DV)
    assert torch.count_nonzero(y[:, 0]) == 0
    expected = torch.tensor([0.5 / (2.5 + READOUT_EPS), 1.5 / (2.5 + READOUT_EPS)], dtype=torch.bfloat16)
    assert torch.equal(y[:, 1:], expected.view(1, 1, H, 1).expand_as(y[:, 1:]))
