# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE ORACLE COMPUTES ``r * m`` (the masks are data, ruled 2026-11-22): planted nonzero rows under zero bits change
nothing but the bits, a masked coefficient's gradient is zero, and the oracle with no masks is every bit set. No device:
the oracle is fp64 torch. The masks' layout and the producer's output in it are `hardware/kernels/prefill/tests/test_masks.py`.

Symbols: ``B`` batch, ``T`` tokens, ``H`` heads, ``w`` a level's width, ``r`` a coefficient row, ``m`` its bit.
"""
from __future__ import annotations

import pytest
import torch

from fsla.ops.naive import naive_fsla
from fsla.routing.masks import PREFILL, Masks, pack_tokens
from fsla.routing.types import Topology, softmax

_TOPOLOGY = Topology(widths=(4, 6), write=(softmax(), softmax()), read=((softmax(), softmax()),))


def _draw(T):
    """Nonzero rows everywhere (so every bit is a real choice), random bits, the masks in the prefill's layout."""
    gen = torch.Generator().manual_seed(11)
    B, H, d_v = 1, 2, 3
    read = [torch.rand(B, T, H, w, generator=gen, dtype=torch.float64) + 0.1 for w in (4, 6)]
    write = [torch.rand(B, T, H, w, generator=gen, dtype=torch.float64) + 0.1 for w in (4, 6)]
    v = torch.randn(B, T, H, d_v, generator=gen, dtype=torch.float64)
    bits = {"read": [], "write": []}
    for side in ("read", "write"):
        for w in (4, 6):
            live = torch.rand(B, T, H, w, generator=gen) < 0.6
            live[..., 0] = True
            bits[side].append(live)
    masks = Masks(PREFILL, (tuple(pack_tokens(b) for b in bits["read"]),), tuple(pack_tokens(b) for b in bits["write"]))
    return v, read, write, bits, masks


@pytest.mark.parametrize("T", (1, 37))
def test_the_oracle_computes_r_times_m_and_a_masked_coefficients_gradient_is_zero(T):
    """PLANTED: nonzero rows under zero bits. The forward and every gradient equal the oracle run on the rows pre-multiplied
    by their bits (an independent bool expansion, not the masks' own reader); a masked coefficient's gradient is exactly
    zero; and the unmasked oracle differs, so the planting is not vacuous."""
    v, read, write, bits, masks = _draw(T)
    assert any(not b.all() for b in bits["read"] + bits["write"])
    leaves = [[t.clone().requires_grad_() for t in side] for side in (read, write)]
    twin = [[t.clone().requires_grad_() for t in side] for side in (read, write)]
    y, _ = naive_fsla(v, tuple(leaves[0]), tuple(leaves[1]), _TOPOLOGY, None, masks=masks)
    y.sum().backward()
    premasked = [tuple(t * b.double() for t, b in zip(twin[i], bits[side])) for i, side in enumerate(("read", "write"))]
    want, _ = naive_fsla(v, premasked[0], premasked[1], _TOPOLOGY, None)
    want.sum().backward()
    torch.testing.assert_close(y, want, rtol=0, atol=0)
    for i, side in enumerate(("read", "write")):
        for level, live in enumerate(bits[side]):
            torch.testing.assert_close(leaves[i][level].grad, twin[i][level].grad, rtol=0, atol=0)
            assert leaves[i][level].grad[~live].abs().max() == 0, "a masked coefficient has no gradient"
            assert leaves[i][level].grad[live].abs().max() > 0
    unmasked, _ = naive_fsla(v, tuple(read), tuple(write), _TOPOLOGY, None)
    assert (unmasked - y.detach()).abs().max() > 1e-6


def test_the_oracle_without_masks_is_every_bit_set():
    v, read, write, _bits, _masks = _draw(37)
    ones = Masks(PREFILL, (tuple(pack_tokens(torch.ones_like(t, dtype=torch.bool)) for t in read),),
                 tuple(pack_tokens(torch.ones_like(t, dtype=torch.bool)) for t in write))
    a, _ = naive_fsla(v, tuple(read), tuple(write), _TOPOLOGY, None)
    b, _ = naive_fsla(v, tuple(read), tuple(write), _TOPOLOGY, None, masks=ones)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
