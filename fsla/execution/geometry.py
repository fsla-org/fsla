# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Physical ranges shared by prefill and working memory estimation."""
from __future__ import annotations

from dataclasses import dataclass, replace

from fsla.execution.context import ExecutionContext
from fsla.execution.strategies import ExecutionStrategy, HeadFirst, InfeasibleStrategy, TokenFirst, TrainingStrategy


@dataclass(frozen=True, slots=True)
class HeadBlock:
    """ONE HEAD BLOCK of a call: the sequences ``batch`` and, of each, the write heads ``heads``, each ``(start, end)``.
    A block is whole sequences or a range of one sequence's write heads, so its rows of the batch-major state are one
    contiguous run."""

    batch: tuple[int, int]
    heads: tuple[int, int]


@dataclass(frozen=True, slots=True)
class _StepShape:
    """The regular step size and number of token ranges."""

    steps: int
    tokens: int
    block_sequences: int
    block_heads: int

    def block_context(self, context: ExecutionContext) -> ExecutionContext:
        return replace(context, batch=self.block_sequences, write_heads=self.block_heads)

    def bounds(self, length: int) -> list[tuple[int, int]]:
        return [(start, min(start + self.tokens, length)) for start in range(0, length, self.tokens)]

    def blocks(self, batch: int, heads: int) -> list[HeadBlock]:
        return [
            HeadBlock(batch=(b, min(b + self.block_sequences, batch)), heads=(h, min(h + self.block_heads, heads)))
            for b in range(0, batch, self.block_sequences)
            for h in range(0, heads, self.block_heads)
        ]


def _plan(length, strategy: ExecutionStrategy, batch, heads, window) -> _StepShape:
    """Round upper bounds down to complete windows and contiguous groups of batch-major writers."""
    if type(strategy) not in (HeadFirst, TokenFirst, TrainingStrategy):
        raise TypeError("expected a prefill execution strategy")
    writers = min(strategy.max_heads or batch * heads, batch * heads)
    sequences, block_heads = (writers // heads, heads) if writers >= heads else (1, writers)
    span = length
    if strategy.max_tokens is not None and length > strategy.max_tokens:
        if window < 1:
            raise InfeasibleStrategy("splitting tokens requires the device's prefill window")
        span = strategy.max_tokens // window * window
        if not span:
            raise InfeasibleStrategy(f"the window is {window} tokens, above the maximum of {strategy.max_tokens}")
    if _physical(span) >= 2 ** 31:
        raise InfeasibleStrategy("one prefill step's tiled token count must fit a signed int32")
    return _StepShape((length + span - 1) // span, span, sequences, block_heads)


def _shape(context: ExecutionContext, strategy: ExecutionStrategy) -> _StepShape:
    return _plan(context.length, strategy, context.batch, context.write_heads, context.window)


def _block_floor(context: ExecutionContext, minimum: int) -> int:
    """Round up to a head range in one sequence or a whole number of sequences."""
    heads = context.write_heads
    return minimum if minimum <= heads else min(context.batch, -(-minimum // heads)) * heads


def _blocks(context: ExecutionContext, minimum: int):
    """Legal regular writer counts, largest first. A short final block can have fewer."""
    heads = context.write_heads
    yield from range(context.batch * heads, max(minimum - 1, heads - 1), -heads)
    yield from range(heads - 1, minimum - 1, -1)


def _physical(tokens: int) -> int:
    from fsla.operands.quant import TILE_TOKENS

    return -(-tokens // TILE_TOKENS) * TILE_TOKENS
