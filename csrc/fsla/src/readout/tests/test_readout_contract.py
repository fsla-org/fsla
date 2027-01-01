# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The readout at its boundary, including a single run, short trips and ring reuse."""
from __future__ import annotations

import pytest
import torch

from fsla.ops import readout as readout_ops
from fsla.ops._ext import extension
from fsla.topology import Topology
from tests.descriptors import prefill_descriptor
from tests.oracle.readout import model

pytestmark = pytest.mark.cuda


def _call(batch, heads, tokens, width):
    return prefill_descriptor(Topology((16, 16)), d_v=width,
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


@pytest.mark.parametrize(("length", "width"), [
    (1, 128), (63, 8), (64, 40), (65, 64), (102655, 24),
])
def test_destination_view(length, width):
    """Use nonzero origins on every sliced axis. Compare guards as well as the logical output."""
    batch, heads = 2, 3
    physical = (length + 63) // 64 * 64
    descriptor = _call(batch, heads, physical, width)
    num = torch.randn(batch, heads, physical, width, device="cuda")
    den = torch.rand(batch, heads, physical, device="cuda")
    packed = torch.empty(batch, physical, heads, width, dtype=torch.bfloat16, device="cuda")
    readout_ops.readout(num, den, packed, descriptor)
    parent = torch.full((batch + 2, length + 3, heads + 2, width), -9., dtype=torch.bfloat16, device="cuda")
    target = parent[1:-1, 2:-1, 1:-1]
    expected = parent.clone()
    expected[1:-1, 2:-1, 1:-1] = packed[:, :length]
    readout_ops.readout(num, den, target, descriptor)
    assert torch.equal(parent.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize(("batch", "length", "heads", "strides"), [
    (2, 64, 1, (512, 8, 512, 1)),  # head-major singleton transposed into token order
    (1, 64, 2, (0, 16, 8, 1)),
    (2, 1, 2, (24, 0, 8, 1)),
    (1, 1, 1, (0, 0, 0, 1)),
])
def test_unused_destination_strides(batch, length, heads, strides):
    num = torch.randn(batch, heads, 64, 8, device="cuda")
    den = torch.rand(batch, heads, 64, device="cuda")
    storage = torch.full((1040,), -1., dtype=torch.bfloat16, device="cuda")
    view = storage.as_strided((batch, length, heads, 8), strides, 8)
    expected = storage.clone()
    expected.as_strided(view.shape, strides, 8).copy_(model(num.cpu(), den.cpu())[:, :length])
    readout_ops.readout(num, den, view, _call(batch, heads, 64, 8))
    assert torch.equal(storage, expected)


@pytest.mark.parametrize("eps", [
    0., -1., 1e-100, 2. ** -127, 1e100, float("inf"), float("nan"),
    2. ** 103 - 2. ** 78, 2. ** 103, torch.finfo(torch.float32).max,
])
def test_invalid_raw_epsilon_leaves_output_untouched(eps):
    num = torch.zeros(1, 1, 64, 8, device="cuda")
    den = torch.full((1, 1, 64), torch.finfo(torch.float32).max, device="cuda")
    y = torch.full((1, 64, 1, 8), -1., dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="readout eps"):
        extension().readout(num, den, y, eps, list(_call(1, 1, 64, 8).words))
    assert (y == -1).all()


def test_largest_safe_raw_epsilon():
    largest = torch.finfo(torch.float32).max
    num = torch.full((1, 1, 64, 8), largest, device="cuda")
    den = torch.full((1, 1, 64), largest, device="cuda")
    y = torch.empty(1, 64, 1, 8, dtype=torch.bfloat16, device="cuda")
    # The FP32 predecessor of the overflow midpoint increment leaves the mass unchanged.
    extension().readout(num, den, y, 2. ** 103 - 2. ** 79, list(_call(1, 1, 64, 8).words))
    assert (y == 1).all()


def test_destination_replay():
    """Replaying writes the same view with fresh data, including a wholly masked final run."""
    num = torch.ones(2, 3, 128, 128, device="cuda")
    den = torch.ones(2, 3, 128, device="cuda")
    parent = torch.zeros(2, 69, 5, 128, device="cuda", dtype=torch.bfloat16)
    launch = readout_ops.bind_readout(num, den, parent[:, 2:67, 1:4], _call(2, 3, 128, 128))
    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for value in (2, 3):
        num.fill_(value)
        parent.fill_(-1)
        graph.replay()
        expected = torch.full_like(parent, -1)
        expected[:, 2:67, 1:4] = value
        assert torch.equal(parent, expected)


def test_destination_rejects_unsafe_views():
    num = torch.zeros(1, 1, 64, 8, device="cuda")
    den = torch.ones(1, 1, 64, device="cuda")
    desc = _call(1, 1, 64, 8)
    base = torch.empty(256, device="cuda", dtype=torch.bfloat16)
    for bad in (base[:8].view(1, 1, 1, 8).expand(1, 2, 1, 8),
                base.as_strided((1, 2, 1, 8), (18, 9, 8, 1)),
                base.as_strided((1, 2, 1, 8), (32, 16, 8, 2))):
        with pytest.raises(RuntimeError, match="pitches"):
            readout_ops.readout(num, den, bad, desc)
    with pytest.raises(RuntimeError, match="aligned"):
        readout_ops.readout(num, den, base[1:17].view(1, 2, 1, 8), desc)
    with pytest.raises(RuntimeError, match="logical tokens"):
        readout_ops.readout(num, den, base[:0].view(1, 0, 1, 8), desc)
    with pytest.raises(RuntimeError, match="logical tokens"):
        readout_ops.readout(num.repeat(1, 1, 2, 1), den.repeat(1, 1, 2), num.bfloat16().transpose(1, 2).contiguous(),
                            _call(1, 1, 128, 8))
    with pytest.raises(RuntimeError, match="pitches"):
        readout_ops.readout(num.repeat(2, 1, 1, 1), den.repeat(2, 1, 1),
                            base.as_strided((2, 2, 1, 8), (8, 8, 8, 1)), _call(2, 1, 64, 8))
    with pytest.raises(RuntimeError, match="pitches"):
        readout_ops.readout(num.expand(1, 2, 64, 8).contiguous(), den.expand(1, 2, 64).contiguous(),
                            base.as_strided((1, 1, 2, 8), (0, 0, 0, 1)), _call(1, 2, 64, 8))
    # The second row aliases the plane beyond the destination's 32-byte dense payload.
    for source in ("num", "den"):
        storage = torch.ones(16 + num.numel(), device="cuda")
        y = storage.view(torch.bfloat16)[:64].view(1, 2, 4, 8)[:, :, :1]
        n = storage[16:].view_as(num) if source == "num" else num
        m = storage[16:80].view_as(den) if source == "den" else den
        with pytest.raises(RuntimeError, match="overlaps"):
            readout_ops.readout(n, m, y, desc)
