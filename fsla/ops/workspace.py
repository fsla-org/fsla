# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Host-only workspace choices. Allocations remain local to the operation that consumes them."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class Workspace:
    """A byte extent and base alignment from the binding's native owner."""

    size: int
    alignment: int

    def __post_init__(self):
        a = self.alignment
        if type(a) is not int or a < 1 or a & (a - 1):
            raise ValueError("workspace alignment must be a positive power of two")
        if type(self.size) is not int or self.size < 0 or self.reserved >= 2**63:
            raise ValueError("invalid workspace allocation size")

    @property
    def reserved(self) -> int:
        return self.size + self.alignment - 1 if self.size else 0

    def allocate(self, device) -> torch.Tensor:
        storage = torch.empty(self.reserved, dtype=torch.uint8, device=device)
        if self.alignment == 1:
            return storage
        offset = -storage.data_ptr() % self.alignment
        return storage.narrow(0, offset, self.size)

    def check(self, tensor, device) -> None:
        if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.uint8 or tensor.device != device
                or tensor.shape != (self.size,) or not tensor.is_contiguous()):
            raise ValueError(f"workspace requires {self.size} contiguous bytes on {device}")
        if tensor.data_ptr() % self.alignment:
            raise ValueError(f"workspace requires {self.alignment}-byte alignment")


@dataclass(frozen=True, slots=True)
class Requirement:
    """A fixed requirement or an op's pure choice under a limit on total backing bytes."""

    minimum: Workspace
    choose: Callable[[int], Workspace] | None = None

    def within(self, allowance: int) -> Workspace:
        if type(allowance) is not int or allowance < self.minimum.reserved:
            raise ValueError("workspace allowance below minimum")
        if self.choose is None or allowance == self.minimum.reserved:
            return self.minimum
        selected = self.choose(min(allowance, 2**63 - 1))
        if not self.minimum.reserved <= selected.reserved <= allowance:
            raise ValueError("selected workspace outside declared bounds")
        return selected


def together(allowance: int, *requests: Requirement) -> tuple[Workspace, ...]:
    """Choose in dependency order. Preserve all later minima and pass unused bytes downstream."""
    if type(allowance) is not int:
        raise TypeError("workspace allowance must be an integer byte count")
    spare = allowance - sum(r.minimum.reserved for r in requests)
    if spare < 0:
        raise ValueError("simultaneous workspace requirements exceed allowance")
    selected = []
    for request in requests:
        available = request.minimum.reserved + spare
        plan = request.within(available)
        spare = available - plan.reserved
        selected.append(plan)
    return tuple(selected)
