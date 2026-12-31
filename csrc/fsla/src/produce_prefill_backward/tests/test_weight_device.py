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
