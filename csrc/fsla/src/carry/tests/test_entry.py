# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""An unbuilt operation must refuse before touching its input or output state."""
import pytest
import torch

from fsla.ops._ext import KernelNotBuilt
from fsla.ops.carry import carry


def test_unbuilt_carry_preserves_state():
    state = torch.arange(16, dtype=torch.uint8)
    before = state.clone()
    with pytest.raises(KernelNotBuilt, match="carry kernel is not built"):
        carry(None, None, None, None, None, state_in=state, state_out=state)
    assert torch.equal(state, before)
