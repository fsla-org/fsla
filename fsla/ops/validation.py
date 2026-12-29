# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Autograd checks shared by the producer, prefill and decode."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from fsla.operands.factors import RouteFactors


class BackwardNotImplemented(NotImplementedError):
    """A forward-only operation received differentiable inputs."""


def operands_of(routes: RouteFactors, values: torch.Tensor) -> tuple:
    """Include floating source tensors that anchor gradients through quantization."""
    return (values, *routes.tensors())


def requires_backward(*tensors: torch.Tensor | None) -> bool:
    """The caller supplies the flat operands it consumes, including optional biases."""
    return torch.is_grad_enabled() and any(
        t is not None and t.requires_grad and t.numel() > 0 for t in tensors)


def refuse_backward(routes, values, *, operation: str) -> None:
    """Check every gradient anchor before entering a forward-only operation."""
    if requires_backward(*operands_of(routes, values)):
        raise BackwardNotImplemented(
            f"FSLA {operation} has no reverse pass. Use torch.no_grad() or freeze the operands.")
