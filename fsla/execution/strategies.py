# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Immutable forward traversal and training scan choices."""
from __future__ import annotations

from dataclasses import dataclass, field


def _positive(name: str, value) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} is a positive exact int, got {value!r}")
    return value


class InfeasibleStrategy(RuntimeError):
    """Planning rejected a shape or bound before this call updated the supplied state."""


@dataclass(frozen=True, slots=True)
class HeadFirst:
    """Finish each head block before the next. With both limits unset, process the whole prompt at once."""

    max_heads: int | None = None
    max_tokens: int | None = None

    def __post_init__(self):
        if self.max_tokens is not None:
            _positive("max_tokens", self.max_tokens)
        if self.max_heads is not None:
            _positive("max_heads", self.max_heads)


@dataclass(frozen=True, slots=True)
class TokenFirst:
    """Complete all head blocks of each token range before moving to the next range."""

    max_tokens: int
    max_heads: int | None = None

    def __post_init__(self):
        _positive("max_tokens", self.max_tokens)
        if self.max_heads is not None:
            _positive("max_heads", self.max_heads)


@dataclass(frozen=True, slots=True)
class ReadFirst:
    """Replay in ascending order first and retain the read gradients."""


@dataclass(frozen=True, slots=True)
class WriteFirst:
    """Scan in descending order first and retain the write and value gradients."""


ForwardStrategy = HeadFirst | TokenFirst
BackwardStrategy = ReadFirst | WriteFirst


@dataclass(frozen=True, slots=True)
class TrainingStrategy:
    """One segmentation and two traversal orders. An omitted budget uses this geometry's minimum peak."""

    forward: ForwardStrategy
    backward: BackwardStrategy
    memory_budget_bytes: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.memory_budget_bytes is not None:
            _positive("memory_budget_bytes", self.memory_budget_bytes)
        if type(self.forward) not in (HeadFirst, TokenFirst):
            raise TypeError("forward must be HeadFirst or TokenFirst")
        if type(self.backward) not in (ReadFirst, WriteFirst):
            raise TypeError("backward must be ReadFirst or WriteFirst")


ExecutionStrategy = ForwardStrategy | TrainingStrategy
