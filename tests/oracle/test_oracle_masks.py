# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Only routing rows enter the fp64 recurrence. The producer checks mask guarantees separately."""

from __future__ import annotations

import inspect

import torch

from fsla.ops.constants import READOUT_EPS
from fsla.oracle.naive import naive_fsla
from fsla.routing.types import Topology


def test_the_oracle_has_no_scheduling_inputs():
    assert {"masks", "density", "plan"}.isdisjoint(inspect.signature(naive_fsla).parameters)


def test_a_zero_read_digit_can_have_a_nonzero_gradient():
    """A derivative at a zero digit still sees the value deposited at that leaf."""
    v = torch.tensor([[[[3.0]]]], dtype=torch.float64)
    read = torch.tensor([[[[0.0, 1.0]]]], dtype=torch.float64, requires_grad=True)
    write = torch.tensor([[[[2.0, 0.0]]]], dtype=torch.float64)
    y, _ = naive_fsla(v, (read,), (write,), Topology.opaque((2,)), None)
    assert y.item() == 0.0
    (grad,) = torch.autograd.grad(y.sum(), read)
    torch.testing.assert_close(grad, write * (3.0 / READOUT_EPS))
