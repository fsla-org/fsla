# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Host checks of the readout arithmetic on per-term planes, including the single bf16 store."""
from __future__ import annotations

import pytest
import torch

import fsla
from fsla.ops.constants import READOUT_EPS
from fsla.ops.readout import model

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
    routes, _values, _masks, _density = layer._produce(torch.randn(B, T, 32))
    return routes


def _planes(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """``(num, den)``: fp32 planes over the term factor, the den nonnegative and some of it zero (a cold read)."""
    generator = torch.Generator().manual_seed(seed)
    num = torch.randn(B, T, H, DV, generator=generator)
    den = torch.rand(B, T, H, generator=generator) * 4.0
    den[:, :8] = 0.0
    return num, den


def _definition(num: torch.Tensor, den: torch.Tensor, routes) -> torch.Tensor:
    """``y = num / (den + eps / r)`` in fp64, ``r`` the read scales' product."""
    r = torch.ones(B, H, T, dtype=torch.float64)
    for scale in routes.scales("read"):
        r = r * scale.double()
    r = r.transpose(1, 2)
    return num.double() / (den.double() + READOUT_EPS / r).unsqueeze(-1)


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_the_host_model_is_the_readouts_definition_within_its_bf16_rounding(depth):
    routes = _routes(depth)
    num, den = _planes(depth)
    y = model(num, den, routes)
    want = _definition(num, den, routes)
    assert y.dtype is torch.bfloat16 and tuple(y.shape) == (B, T, H, DV)
    err = (y.double() - want).abs()
    assert bool((err <= OUTPUT_ROUNDING * want.abs()).all()), float((err / want.abs().clamp_min(1e-30)).max())


def test_a_token_that_reads_nothing_reads_zero():
    """A term factor of zero (a level's read scale zero) reads exactly zero, whatever its planes hold."""
    routes = _routes(2)
    num, den = _planes()
    routes.scales("read")[1][:, :, 5] = 0.0
    y = model(num, den, routes)
    assert bool((y[:, 5] == 0).all()) and bool((y[:, 6] != 0).any())


def test_terms_are_scaled_before_one_division_per_head():
    routes = _routes(2, read_terms=3)
    first, second = routes.scales("read")
    first.copy_(torch.tensor([1., 0.5, 0., 0.5, 0.25, 1.]).view(1, -1, 1))
    second.fill_(0.5)
    second[:, :, 0] = 0
    num = torch.tensor([2., -2., 100., 4., 8., -1.]).view(1, 1, -1, 1).expand(B, T, -1, DV)
    den = torch.tensor([1., 8., 9., 1., 2., 4.]).view(1, 1, -1).expand(B, T, -1)
    y = model(num, den, routes)
    assert tuple(y.shape) == (B, T, H, DV)
    assert torch.count_nonzero(y[:, 0]) == 0
    expected = torch.tensor([0.5 / (2.5 + READOUT_EPS), 1.5 / (2.5 + READOUT_EPS)], dtype=torch.bfloat16)
    assert torch.equal(y[:, 1:], expected.view(1, 1, H, 1).expand_as(y[:, 1:]))
