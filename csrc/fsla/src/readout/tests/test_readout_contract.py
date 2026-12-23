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
    assert torch.equal(y.cpu(), readout_ops.model(num, den))
