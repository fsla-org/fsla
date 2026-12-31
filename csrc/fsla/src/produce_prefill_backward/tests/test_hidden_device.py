# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Exercise both hidden projection arms in isolation and after activation."""
import pytest
import torch

from csrc.fsla.src.produce_prefill_backward.tests.hidden_subject import prepared, projection
from csrc.fsla.src.produce_prefill_backward.tests.test_hidden import _cases, _expected, _operands, _views

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("case", _cases())
def test_hidden(case):
    operands = _operands(case)
    z, source, wr, wv, prior = (v.cuda() for v in operands)
    dv, dx = _views(case, source, prior)
    call = projection(z, dv, wr, wv, dx, case[-2])
    call()
    assert torch.equal(prior.cpu(), _expected(case, operands, 1))
    # The same caller-owned dX receives a second writer block on the same stream.
    call()
    assert torch.equal(prior.cpu(), _expected(case, operands, 2))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for scale in (0, -1):
        z.copy_(operands[0] * scale)
        source.copy_(operands[1] * scale)
        prior.copy_(operands[-1])
        graph.replay()
        changed = (operands[0] * scale, operands[1] * scale, *operands[2:])
        assert torch.equal(prior.cpu(), _expected(case, changed, 1))


@pytest.mark.parametrize("kind", ["dense-softmax", "alt-entmax1.5"])
def test_hidden_after_activation(kind, capsys):
    from measure.cells import by_name

    spec = by_name(f"layer-{kind}-16x16x16x16-T16384-w2048-q4-h4-g4-dec1-s7430")
    activate, project, reset, (z, dv, wr, wv, dx) = prepared(spec)
    reset()
    project()
    result = dx.clone()
    assert result.isfinite().all()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        activate()
        project()
    z.fill_(torch.nan)
    reset()
    graph.replay()
    assert torch.equal(dx, result)
    # Diagnostic against the actual panel. Exact dyadic tests above check
    # every output. No acceptance tolerance is assigned to a sampled row.
    rows = [0, dx.shape[1] // 2, dx.shape[1] - 1]
    route = wr.flatten(0, 1).cpu().double()
    left = z[:, rows, :len(route)].cpu().double()
    values = dv[:, rows].flatten(2).cpu()
    ref = left @ route + values.bfloat16().double() @ wv.cpu().double()
    delta = (result[:, rows].cpu().double() - ref).abs()
    with capsys.disabled():
        print(kind, "maximum absolute error against rounded projection operands", delta.max().item())

    # Route and value columns are disjoint in this basis. Each destination
    # is a single stored coefficient or exactly zero, including gain slots.
    b, t, d = dx.shape
    width = len(route) + len(wv)
    basis = torch.eye(width, d, device=dx.device).bfloat16()
    reset()
    activate()
    projection(z, dv, basis[:len(route)], basis[len(route):], dx, b * t // 64)()
    assert torch.equal(dx[..., :len(route)], z[:, :t, :len(route)].float())
    assert torch.equal(dx[..., len(route):width], dv[:, :t].flatten(2).bfloat16().float())
    assert not dx[..., width:].any()
