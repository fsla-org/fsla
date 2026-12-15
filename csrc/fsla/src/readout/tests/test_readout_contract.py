# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE READOUT'S CONTRACT AT ITS BOUNDARY (docs/specs/interface/two-contracts.md), on a card: the kernel takes the stored
width, a multiple of 8 channels, and refuses another by name at the seam, before any launch. The readout against its
host model is its oracle (`csrc/fsla/src/readout/tests/oracle_pair.py`).

Symbols: ``B`` batch, ``T`` tokens, ``H`` term planes."""
from __future__ import annotations

import pytest
import torch

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.requires_kernel("readout"),
]


def test_a_value_width_off_the_step_is_refused_by_name():
    """The kernel takes the stored width, a multiple of 8 channels: another is refused at the seam, before any launch."""
    from fsla.ops import readout as readout_ops
    from fsla.ops._ext import KernelNotBuilt
    from measure.cells import carry_cells, realize
    from measure.subjects import bundle_of
    from tests.descriptors import call_descriptor

    spec = carry_cells(tier="oracle")[0]
    routes, values, _masks, _density = bundle_of(spec, realize(spec))
    generator = torch.Generator(device=routes.device).manual_seed(0)
    B, T, H = routes.batch, routes.tokens, routes.term_planes
    num = torch.randn(B, T, H, 12, generator=generator, device=routes.device)
    den = torch.rand(B, T, H, generator=generator, device=routes.device) * 8.0
    y = torch.empty(B, T, routes.write_heads, num.shape[-1], dtype=torch.bfloat16, device=routes.device)
    #: a kernel that is not built refuses first, by its own name: the marker's owed case, never this test's width one
    try:
        readout_ops.readout(num, den, routes, y, call_descriptor(routes, values, serving="readout"))
    except KernelNotBuilt:
        raise
    except RuntimeError as refusal:
        assert "value channels is not built: it takes a multiple of 8" in str(refusal)
    else:
        pytest.fail("the readout took a value width off its step")
