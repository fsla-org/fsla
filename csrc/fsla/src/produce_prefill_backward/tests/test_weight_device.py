# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Check both weight families, inherited batch pitch and caller-stream accumulation."""
import pytest
import torch

from csrc.fsla.src.produce_prefill_backward.tests.test_weight import cases, operands, reference
from csrc.fsla.src.produce_prefill_backward.tests.weight_subject import projection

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
