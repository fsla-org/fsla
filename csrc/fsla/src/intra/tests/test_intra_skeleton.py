# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE INTRA'S ROLES' HAND-OFFS (docs/guides/blackwell/intra.md#hand-offs), on a card: every CTA's roles reach the end of
their order, so a launch returns, and a role that issues no tensor step adds nothing to the planes."""
from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.cuda]

CELLS = ("carry-alt-k4-16x16-T64-s45259", "carry-alt-k4-256x256-T1024-s26361", "carry-alt-k4-256x256-T65536-s6276")


@pytest.mark.parametrize("cell", CELLS)
def test_a_launch_returns_and_adds_nothing(cell):
    """A cell of one tile pair, one of half a window and one of sixteen windows."""
    from fsla.ops.intra import bind_intra
    from measure.cells import by_name, realize
    from measure.subjects import bundle_of
    from tests.descriptors import call_descriptor

    spec = by_name(cell)
    routes, values, _masks, _density = bundle_of(spec, realize(spec))
    B, T, H = routes.batch, routes.tokens, routes.write_heads
    num = torch.zeros((B, H, T, values.shape[-1]), dtype=torch.float32, device=values.device)
    den = torch.zeros((B, H, T), dtype=torch.float32, device=values.device)
    bind_intra(routes, values, num, den, call_descriptor(routes, values, serving="intra"))()
    torch.cuda.synchronize()
    assert not num.any() and not den.any()
