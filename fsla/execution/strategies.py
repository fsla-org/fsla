# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Layer execution and its shared block and token planner.

    layer = fsla.FSLA(routing, hidden_size=2048, num_heads=4, execution=fsla.max_memory(512 * 2**20))
    layer = fsla.FSLA(routing, hidden_size=2048, num_heads=4, execution=lambda c: fsla.TokenFirst(65_536))

A selector sees one metadata-only ExecutionContext per prefill and returns a binding execution order
and limits. Each physical step is one producer and public prefill over whole write heads. The native
planner preserves whole windows at every split. See docs/specs/interface/segments.md.
"""
from __future__ import annotations

from dataclasses import dataclass

from fsla.execution.context import ExecutionContext


def _positive(name: str, value) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} is a positive exact int, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class HeadBlock:
    """ONE HEAD BLOCK of a call: the sequences ``batch`` and, of each, the write heads ``heads``, each ``(start, end)``.
    A block is whole sequences or a range of one sequence's write heads, so its rows of the batch-major state are one
    contiguous run."""

    batch: tuple[int, int]
    heads: tuple[int, int]


@dataclass(frozen=True, slots=True)
class _StepShape:
    """The native planner's four integers. Call dimensions belong to the context."""

    steps: int
    tokens: int
    block_sequences: int
    block_heads: int

    def last(self, length: int) -> int:
        return length - (self.steps - 1) * self.tokens

    def bounds(self, length: int) -> list[tuple[int, int]]:
        return [(start, min(start + self.tokens, length)) for start in range(0, length, self.tokens)]

    def blocks(self, batch: int, heads: int) -> list[HeadBlock]:
        return [
            HeadBlock(batch=(b, min(b + self.block_sequences, batch)), heads=(h, min(h + self.block_heads, heads)))
            for b in range(0, batch, self.block_sequences)
            for h in range(0, heads, self.block_heads)
        ]


def _plan(length, strategy: ExecutionStrategy, batch, heads, window):
    whole_tokens = strategy.max_tokens is None or length <= strategy.max_tokens
    whole_heads = strategy.max_heads is None or batch * heads <= strategy.max_heads
    if whole_tokens and whole_heads:
        return _StepShape(1, length, batch, heads)
    from fsla.ops._ext import extension

    return _StepShape(*extension().fsla_segment_plan(
        length, 0 if whole_tokens else strategy.max_tokens, 0 if whole_heads else strategy.max_heads,
        batch, heads, window))


@dataclass(frozen=True, slots=True)
class _MaxMemory:
    limit_bytes: int

    def __call__(self, context: ExecutionContext) -> ExecutionStrategy:
        from fsla.execution.memory import _under_budget

        return _under_budget(context, self.limit_bytes)


@dataclass(frozen=True, slots=True)
class _MaxTokens:
    tokens: int

    def __call__(self, context: ExecutionContext) -> HeadFirst:
        return HeadFirst(max_tokens=self.tokens)


def max_tokens(tokens: int) -> _MaxTokens:
    """Select head-first execution with at most ``tokens`` tokens per step."""
    return _MaxTokens(_positive("max_tokens", tokens))


def max_memory(limit_bytes: int) -> _MaxMemory:
    """Select a strategy by the layer's peak working bytes, excluding weights and public inputs and outputs."""
    return _MaxMemory(_positive("limit_bytes", limit_bytes))


class InfeasibleStrategy(RuntimeError):
    """A requested bound, shape or working memory budget cannot be met."""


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


ExecutionStrategy = HeadFirst | TokenFirst


def _shape(context: ExecutionContext, strategy: ExecutionStrategy) -> _StepShape:
    """Resolve the same legal step sizes for traversal and memory estimation."""
    if type(strategy) not in (HeadFirst, TokenFirst):
        raise TypeError("expected a HeadFirst or TokenFirst execution strategy")
    length, batch, heads = context.length, context.batch, context.write_heads
    if min(length, batch, heads) < 1:
        raise InfeasibleStrategy("prefill requires positive length, batch and write heads")
    try:
        shape = _plan(length, strategy, batch, heads, context.window)
    except (ValueError, RuntimeError, OverflowError, ImportError) as exc:
        raise InfeasibleStrategy(str(exc)) from exc
    if _physical(shape.tokens) >= 2 ** 31:
        raise InfeasibleStrategy("one prefill step's tiled token count must fit a signed int32")
    return shape


def default_execution(context: ExecutionContext) -> ExecutionStrategy:
    """The established head-first traversal with a logical maximum of 65,536 tokens per range."""
    return HeadFirst(max_tokens=65_536)


def _physical(tokens: int) -> int:
    from fsla.routing.quant import TILE_TOKENS

    return -(-tokens // TILE_TOKENS) * TILE_TOKENS
