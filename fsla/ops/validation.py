# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Autograd checks shared by the producer, prefill and decode."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from fsla.routing.factors import RouteFactors


class BackwardNotImplemented(NotImplementedError):
    """A forward-only operation received differentiable inputs."""


def operands_of(routes: RouteFactors, values: torch.Tensor, decay: Any = None) -> tuple:
    """Every tensor the OPERATION consumes, flat -- the predicate's argument list: the raw values, the bundle's
    tensors (a block's differentiable tensor is its gradient anchor, ``source``, present only when the producer's
    inputs require a gradient) and the decay's dials."""
    return (values, *routes.tensors(), *(() if decay is None else tuple(decay.dials)))


def requires_backward(*tensors: Any) -> bool:
    """Whether a call over these operands must produce a differentiable result.

    Evaluated on the tensors the OPERATION consumes -- the values, the routing factors, the
    side gains, the decay dials -- and never on a module's parameters. A
    frozen-parameter forward under ``torch.no_grad()`` has no graph to sever and
    correctly takes the kernel; a dial-only unfrozen finetune has exactly one
    grad-requiring operand and must not.
    """
    if not torch.is_grad_enabled():
        return False
    return any(_any_requires_grad(t) for t in tensors)


def _any_requires_grad(obj: Any) -> bool:
    if isinstance(obj, torch.Tensor):
        return obj.requires_grad
    if isinstance(obj, (tuple, list)):
        return any(_any_requires_grad(item) for item in obj)
    return False


def refuse_backward(routes, values, decay=None, *, operation: str) -> None:
    """Check every gradient anchor before entering a forward-only operation."""
    if requires_backward(*operands_of(routes, values, decay)):
        raise BackwardNotImplemented(
            f"FSLA {operation} has no reverse pass. Use torch.no_grad() or freeze the operands.")
