# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Check both weight families, inherited batch pitch and caller-stream accumulation."""
import pytest
import torch

from csrc.fsla.src.produce_prefill_backward.tests.hidden_subject import projection as hidden_projection
from csrc.fsla.src.produce_prefill_backward.tests.test_weight import cases, operands, reference
from csrc.fsla.src.produce_prefill_backward.tests.weight_subject import projection, value_panel

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("case", cases())
@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("edges", [1, 2, 3])
def test_weight(case, width, edges):
    _, length, k, _, _, capacity = case
    inputs = operands(case)
    expected = reference(case, inputs)
    x, z, dv, dr, dw = (t.cuda() for t in inputs)
    call = projection(x[:, :length], z, dv, dr if edges & 1 else None,
                      dw if edges & 2 else None, width, capacity, k)
    call()

    def check(multiplier):
        for i, result in enumerate((dr, dw)):
            target = inputs[3 + i].double()
            if edges & (1 << i):
                target += expected[i] * multiplier
            assert torch.equal(result.cpu().double(), target)

    check(1)
    if edges == 3:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        graph.replay()
        check(2)
        x.neg_()
        graph.replay()
        check(1)


def test_incomplete_physical_rows():
    case = cases()[0]
    x, z, dv, dr, dw = (t.cuda() for t in operands(case))
    with pytest.raises(ValueError, match="invalid projection sources"):
        projection(x[:, :65], z[:, :64].contiguous(), dv[:, :64].contiguous(), dr, dw, 128, 2, 129)


@pytest.mark.parametrize("funded", [0, 1, 4, 8])
@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("capacity", [3, 9])
def test_value_split(funded, width, capacity):
    case = (2, 257, 129, 132, 136, capacity)
    _, length, k, _, _, capacity = case
    inputs = operands(case)
    expected = reference(case, inputs)
    x, z, dv, dr, dw = (t.cuda() for t in inputs)
    call = projection(x[:, :length], z, dv, dr, dw, width, capacity, k, slices=8,
                      allowance=funded * dw.numel() * dw.element_size())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for visit in (1, 2):
        graph.replay()
        assert torch.equal(dr.cpu().double(), inputs[3].double() + visit * expected[0])
        assert torch.equal(dw.cpu().double(), inputs[4].double() + visit * expected[1])


def test_split_rounding_at_stored_operands():
    generator = torch.Generator().manual_seed(732)
    length, tokens, routes, channels, hidden = 1025, 1088, 5, 12, 64
    x = torch.randn(1, length, hidden, generator=generator).bfloat16().cuda()
    z = torch.zeros(1, tokens, 16, dtype=torch.bfloat16, device="cuda")
    dv = torch.randn(1, tokens, channels, generator=generator).cuda()
    prior = torch.randn(channels, hidden, generator=generator).cuda()
    result = prior.clone()
    projection(x, z, dv, None, result, 128, 9, routes, slices=8,
               allowance=7 * result.numel() * result.element_size())()
    hidden_input = x.cpu()[0].double()
    stored_dv = dv.cpu()[0, :length].double()
    rounded_dv = stored_dv.bfloat16().double()
    exact = prior.cpu().double() + rounded_dv.T @ hidden_input
    # Count each possible FP32 contraction add and each partial/panel add.
    # BF16 products are exact in FP32 for these normal-range test operands.
    unit = 2 ** -24
    steps = length + 16
    error = (steps * unit / (1 - steps * unit)) * (
        prior.cpu().double().abs() + rounded_dv.abs().T @ hidden_input.abs())
    assert torch.all((result.cpu().double() - exact).abs() <= error)
    # Price the conversion separately against the original stored FP32 values.
    original = prior.cpu().double() + stored_dv.T @ hidden_input
    conversion = (stored_dv - rounded_dv).abs().T @ hidden_input.abs()
    assert torch.all((result.cpu().double() - original).abs() <= error + conversion)


@pytest.mark.parametrize("case", [cases()[0], cases()[1], cases()[5]])
def test_shared_value_panel(case):
    batch, length, routed, _, hidden, _ = case
    x, z, dv, wr, wv = (t.cuda() for t in operands(case))
    wr, wv = wr.bfloat16(), wv.bfloat16()
    dx = torch.zeros((batch, length, hidden), device="cuda")
    dr = torch.zeros_like(wr, dtype=torch.float32)
    dw = torch.zeros_like(wv, dtype=torch.float32)
    packed, pack = value_panel(dv)
    expected = dx.clone(), dr.clone(), dw.clone()
    for panel, targets in ((None, expected), (packed, (dx, dr, dw))):
        target_x, target_r, target_v = targets
        change_x = hidden_projection(z, dv, wr, wv, target_x, 3, packed=panel)
        change_w = projection(x[:, :length], z, dv, target_r, target_v, 128, 3, routed,
                              slices=3, allowance=2 * target_v.numel() * 4, packed=panel)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            if panel is not None:
                pack()
            change_x()
            change_w()
        graph.replay()
    assert all(torch.equal(a, b) for a, b in zip((dx, dr, dw), expected, strict=True))


@pytest.mark.parametrize("route_slices", [2, 4])
@pytest.mark.parametrize("with_value", [False, True])
def test_route_split_fp64(route_slices, with_value):
    case = (2, 385, 257, 68, 136, 5)
    _, length, routes, _, _, capacity = case
    inputs = operands(case)
    expected = reference(case, inputs)
    x, z, dv, dr, dw = (t.cuda() for t in inputs)
    slices = 3 if with_value else 1
    allowance = 4 * ((route_slices - 1) * dr.numel() + (slices - 1) * dw.numel())
    call = projection(x[:, :length], z, dv, dr, dw if with_value else None, 128, capacity, routes,
                      slices=slices, route_slices=route_slices, allowance=allowance)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for visit in (1, 2):
        graph.replay()
        assert torch.equal(dr.cpu().double(), inputs[3].double() + visit * expected[0])
        assert torch.equal(dw.cpu().double(), inputs[4].double() + (visit if with_value else 0) * expected[1])


@pytest.mark.parametrize("packed_mode", [False, True])
def test_reusable_projection_panel(packed_mode):
    case = (2, 193, 129, 68, 136, 3)
    batch, length, routed, _, hidden, capacity = case
    x, z, dv, wr, wv = (t.cuda() for t in operands(case))
    x = x[:, :length]
    wr, wv = wr.bfloat16(), wv.bfloat16()
    dx = torch.zeros((batch, length, hidden), device="cuda")
    prior = dx.clone()
    dr, dw = torch.zeros_like(wr, dtype=torch.float32), torch.zeros_like(wv, dtype=torch.float32)
    reference_dr, reference_dw = dr.clone(), dw.clone()
    hidden_projection(z, dv, wr, wv, prior, capacity)()
    projection(x, z, dv, reference_dr, reference_dw, 128, capacity, routed)()
    zflat, vflat = z.flatten(0, 1), dv.flatten(0, 1)
    staging = torch.empty_like(zflat[:capacity * 64])
    packed = (torch.zeros((capacity * 64, (vflat.shape[-1] + 15) // 16 * 16),
                          dtype=torch.bfloat16, device="cuda") if packed_mode else None)
    calls = []
    for first in range(0, zflat.shape[0] // 64, capacity):
        count = min(capacity, zflat.shape[0] // 64 - first)
        rows = slice(first * 64, (first + count) * 64)
        panel = (first, count)
        hx = hidden_projection(staging, dv, wr, wv, dx, capacity, panel=panel, packed=packed)
        ww = projection(x, staging, dv, dr, dw, 128, capacity, routed, panel=panel, packed=packed)
        calls.append((rows, hx, ww))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for rows, hx, ww in calls:
            staging[:rows.stop - rows.start].copy_(zflat[rows])
            if packed is not None:
                packed[:rows.stop - rows.start, :vflat.shape[-1]].copy_(vflat[rows])
            hx()
            ww()
    graph.replay()
    for actual, expected in ((dx, prior), (dr, reference_dr), (dw, reference_dw)):
        assert torch.equal(actual, expected)
