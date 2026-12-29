# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The public entry binds one call and only a prepared replay may skip the plan."""
from types import SimpleNamespace

import pytest
import torch

from fsla.ops import carry


def test_prepare_carry_keeps_workspace_and_operands(monkeypatch):
    """Exercise binding on CPU without loading the CUDA extension."""
    digits = torch.zeros(1, 1, 64, 16, dtype=torch.uint8)
    level = SimpleNamespace(data=digits)
    routes = SimpleNamespace(read=(level,), write=(level,), aligned_topology=SimpleNamespace(widths=(16,)),
                             read_terms=1, term_planes=1, batch=1, write_heads=1, tokens=64)
    masks = SimpleNamespace(read_terms=1, read=((None,),), write=(None,), entry=lambda *_: None)
    descriptor = SimpleNamespace(words=(12, 34))
    state = torch.arange(16, dtype=torch.uint8)
    workspace = torch.zeros(128, dtype=torch.uint8)
    values = torch.zeros(1, 64, 1, 8, dtype=torch.bfloat16)
    density = torch.full((1, 1, 2, 1), 255, dtype=torch.uint8)
    num, den = carry.output_planes(routes, values)
    assert num.shape == (1, 1, 64, 8) and den.shape == (1, 1, 64)
    products = (torch.ones_like(den), torch.ones_like(den))
    calls = []

    def record(*args, prepared):
        calls.append((args, prepared))

    monkeypatch.setattr(carry, "extension", lambda: SimpleNamespace(carry=record))
    monkeypatch.setattr(carry, "plan_workspace", lambda *args: workspace)
    replay = carry.prepare_carry(routes, values, masks, density, descriptor, num, den,
                                 state_in=state, state_out=state, products=products)
    assert [prepared for _, prepared in calls] == [False]
    replay()
    assert [prepared for _, prepared in calls] == [False, True]
    for args, _ in calls:
        assert args[2] is workspace and args[3] is density
        assert args[4:6] == ([], [])
        assert args[6][0] is digits and args[7][0] is digits
        assert args[8] is products[0] and args[9] is products[1]
        assert args[10] is values and args[11] is args[12] is state
        assert args[13] == list(descriptor.words)

    masks.read_terms = 2
    with pytest.raises(ValueError, match="term count"):
        carry.prepare_carry(routes, values, masks, density, descriptor, num, den)
    assert len(calls) == 2
