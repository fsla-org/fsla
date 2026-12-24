# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The readout at its boundary, including a single run, short trips and ring reuse."""
from __future__ import annotations

import pytest
import torch

import fsla
from fsla.ops import readout as readout_ops
from fsla.routing.types import Topology
from tests.descriptors import prefill_descriptor
from tests.oracle.readout import model

pytestmark = pytest.mark.cuda


def _call(batch, heads, tokens, width):
    levels = (fsla.softmax(),) * 2
    return prefill_descriptor(Topology((16, 16), levels, (levels,)), d_v=width, decay=False,
                              tokens=tokens, batch_terms=batch * heads, stateful=False, serving="readout")


def test_a_value_width_off_the_step_is_refused_by_name():
    num = torch.empty(1, 1, 64, 12, device="cuda")
    den = torch.empty(1, 1, 64, device="cuda")
    y = torch.empty(1, 64, 1, 12, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="value channels is not built: it takes a multiple of 8"):
        readout_ops.readout(num, den, y, _call(1, 1, 64, 16))


def test_large_joint_mass_preserves_the_quotient():
    """Mix normal and subnormal reciprocals in one warp, up to the largest finite mass."""
    masses = torch.tensor([2.0**125, 2.0**126, 2.0**126 + 2.0**103, 2.0**127,
                           1.5 * 2.0**126, torch.finfo(torch.float32).max, 1.0, 0.0], dtype=torch.float32)
    den = masses.repeat(8).view(1, 1, 64)
    factors = torch.tensor([1.0, -1.0, 0.5, -0.25, 0.0, 0.75, -0.5, 0.25])
    num = den.unsqueeze(-1) * factors
    # At 1.5 * 2^126, rounding the scaled reciprocal twice would push this BF16 tie up.
    num[..., 4::8, 0] *= 257 / 256
    y = torch.full((1, 64, 1, 8), float("nan"), dtype=torch.bfloat16, device="cuda")
    readout_ops.readout(num.cuda(), den.cuda(), y, _call(1, 1, 64, 8))
    expected = model(num, den)
    assert torch.equal(expected[0, :6, 0], factors.bfloat16().expand(6, -1))
    assert torch.equal(y.cpu(), expected)


@pytest.mark.parametrize(("batch", "heads", "tokens", "width"), [
    (1, 1, 64, 8),
    (2, 3, 128, 24),
    (2, 3, 256, 24),
    (1, 1, 131072, 128),
])
def test_token_major_output(batch, heads, tokens, width):
    """Compare every channel to the host model, including a cold row and a row with zero mass."""
    descriptor = _call(batch, heads, tokens, width)
    generator = torch.Generator().manual_seed(1234)
    num = torch.randn(batch, heads, tokens, width, generator=generator)
    den = torch.rand(batch, heads, tokens, generator=generator)
    den[:, :, :2] = 0
    num[:, :, 0] = 0
    y = torch.full((batch, tokens, heads, width), float("nan"), dtype=torch.bfloat16, device="cuda")
    readout_ops.readout(num.cuda(), den.cuda(), y, descriptor)
    assert torch.equal(y.cpu(), model(num, den))
