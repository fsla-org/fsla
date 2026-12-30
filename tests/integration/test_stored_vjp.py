# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Check analytical pullbacks at unrounded values and at the fused producer's saved operands."""
from __future__ import annotations

import pytest
import torch
from fsla_devtools.compare import assert_slots_close

from fsla.routing.composition import routing_levels
from fsla.routing.types import EntmaxActivation, SoftmaxActivation
from tests.integration.test_production_levels import SHAPES, _routings, _spans, _stress_logits
from tests.oracle.entmax import entmax
from tests.oracle.routing import routing_factor_levels as oracle_factor_levels
from tests.oracle.stored_vjp import activation_vjp, gradient_from_stored, saved_vjp
from tests.oracle.tolerances import ENTMAX_GRADIENTS_FROM_STORED


@pytest.mark.parametrize("activation", (SoftmaxActivation(), EntmaxActivation(1.5), EntmaxActivation(2.0)),
                         ids=("softmax", "entmax-1.5", "entmax-2.0"))
def test_a_closed_form_is_the_oracles_autograd_at_unrounded_values(activation):
    generator = torch.Generator().manual_seed(31)
    z = (3.0 * torch.randn(4, 9, 7, dtype=torch.float64, generator=generator)).requires_grad_()
    dp = torch.randn(4, 9, 7, dtype=torch.float64, generator=generator)
    p = torch.softmax(z, -1) if isinstance(activation, SoftmaxActivation) else entmax(z, activation.alpha, dim=-1)
    (autograd,) = torch.autograd.grad((p * dp).sum(), z)
    torch.testing.assert_close(activation_vjp(p.detach(), dp, activation), autograd)


KINDS = ("random", "near_boundary", "exact_tie", "large_magnitude", "collapsed_support")


@pytest.mark.parametrize("alpha", (1.5, 2.0))
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("kind", KINDS)
def test_a_routings_gradient_from_stored_values_is_the_oracles_autograd_on_every_span(alpha, shape, kind):
    """Every solve at UNROUNDED fp64 values on the fixtures the
    integration test draws."""
    layout = _routings(alpha)[shape]
    logits = _stress_logits(layout, kind, device="cpu", seed=17).double().requires_grad_()
    reads, writes = oracle_factor_levels(logits, layout)
    generator = torch.Generator().manual_seed(3)
    cotangents = [torch.randn(level.shape, dtype=torch.float64, generator=generator) for level in (*reads, *writes)]
    (autograd,) = torch.autograd.grad(sum((level * c).sum() for level, c in zip((*reads, *writes), cotangents)), logits)
    d_logits, covered = gradient_from_stored(
        layout, [x.detach() for x in reads], [x.detach() for x in writes], cotangents[:layout.D],
        cotangents[layout.D:])
    assert sorted(span.start for span in covered) == sorted(span.start for span in _spans(layout)), (
        "the reference states every solve")
    for span in covered:
        torch.testing.assert_close(d_logits[..., span], autograd[..., span], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("alpha", (1.5, 2.0))
@pytest.mark.parametrize("shape", SHAPES)
def test_the_gradient_rule_passes_a_bf16_result(alpha, shape):
    """Measure the host composition's gradient after explicitly rounding it to BF16."""
    layout = _routings(alpha)[shape]
    logits = _stress_logits(layout, "random", device="cpu", seed=17).bfloat16().float().requires_grad_()
    reads, writes = routing_levels(logits, layout)
    generator = torch.Generator().manual_seed(5)
    cotangents = [torch.randn(level.shape, generator=generator).bfloat16().float() for level in (*reads, *writes)]
    (vjp,) = torch.autograd.grad(sum((level * c).sum() for level, c in zip((*reads, *writes), cotangents)), logits)
    d_logits, covered = gradient_from_stored(layout, [r.detach() for r in reads], [w.detach() for w in writes],
                                             cotangents[:layout.D], cotangents[layout.D:])
    actual = torch.cat([vjp[..., span].bfloat16().double().flatten() for span in covered])
    want = torch.cat([d_logits[..., span].flatten() for span in covered])
    assert_slots_close(actual, want, rule=ENTMAX_GRADIENTS_FROM_STORED, what="the bf16 torch gradient")


def test_support_survives_rounding_and_empty_rows_have_zero_pullback():
    p = torch.tensor([[1., 0., 0.], [0., 0., 0.]])
    active = torch.tensor([[True, True, False], [False, False, False]])
    dp = torch.tensor([[0., 2., 9.], [0., 2., 9.]])
    sparse = activation_vjp(p, dp, EntmaxActivation(2.), support=active)
    assert torch.equal(sparse, torch.tensor([[-1., 1., 0.], [0., 0., 0.]], dtype=torch.float64))
    assert not activation_vjp(p, dp, EntmaxActivation(1.5), support=active).any()


@pytest.mark.cuda
@pytest.mark.parametrize("tied_gain", [True, False])
@torch.no_grad()
def test_saved_pullback_preserves_tied_support_and_independent_gain_columns(tied_gain):
    """Two sparsemax rows. One loses a positive digit in both bytes and one has a negative residue."""
    import fsla
    from fsla.ops.produce import launch_prefill

    write = fsla.RoutingTerm((fsla.entmax(2),), gain=True)
    read = fsla.RoutingTerm((fsla.tied(),), gain=tied_gain)
    routing = fsla.Routing(widths=(3,), write=write, read=(read,), bias=True)
    layer = fsla.FSLA(routing, hidden_size=64, num_heads=2, d_v=8).cuda().eval()
    x = torch.zeros(1, 1, 64, dtype=torch.bfloat16, device="cuda")
    layer.route_bias.copy_(x.new_tensor([[1 - 2 ** -19, 0, -2], [0.375, 0, -2]], dtype=torch.float32))
    layer.gain_bias[:, 0] = x.new_tensor([-1000., 0.75])
    if tied_gain:
        layer.gain_bias[:, 1] = -0.75
    made = launch_prefill(x, routing, layer._weights(x), whole_tiles=True, lo=True)
    assert made.maxima.shape == (1, 2, int(tied_gain), 64)
    assert made.gain[0, 0, 0, 0] == 0
    hi = made.routes.write[0].data[0, :, 0, :3]
    lo = made.lo[1][0].view(torch.int8)[0, :, 0, :3]
    assert hi[0, 1] == lo[0, 1] == 0 and lo[1, 1] < 0
    assert made.masks.bits(1, 0, 64)[0, 0, :, 1].all()
    dr = torch.zeros(1, 64, 2, 16, device="cuda")
    dw = torch.zeros_like(dr)
    dr[..., :3] = dr.new_tensor([0., 2., 9.])
    dw[..., :3] = dw.new_tensor([4., 1., 7.])
    result = saved_vjp(made, routing, (dr,), (dw,))
    assert not result[:, 1:].any()

    gains = made.gain[0, :, :, 0].double()
    read_gain = gains[:, 1] if tied_gain else 1.
    slope = (3 * gains[:, 0] - 2 * read_gain) / 2
    expected = torch.stack((slope, -slope, torch.zeros_like(slope)), dim=-1)
    torch.testing.assert_close(result[0, 0, :, :3], expected, atol=1e-12, rtol=1e-12)
    # For a two-element sparsemax support, p_max = (1 + z0 - z1) / 2.
    maximum = (1 + layer.route_bias[:, :1].double()) / 2
    p = (hi.double() + lo.double() / 254) * maximum / 255
    for slot, da in enumerate((dw, dr) if tied_gain else (dw,)):
        dg = (da[0, 0, :, :3] * p).sum(-1)
        torch.testing.assert_close(result[0, 0, :, 3 + slot], dg * (1 - torch.exp(-gains[:, slot])))
