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

from contextlib import contextmanager
from contextvars import ContextVar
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
class SegmentPlan:
    """THE PLAN OF A CALL of ``length`` tokens of ``batch`` sequences of ``heads`` write heads: head blocks of
    ``block_sequences`` whole sequences, or of ``block_heads`` write heads of one sequence; in each, ``steps`` calls of the
    op of ``tokens`` tokens but the last, which holds the rest. Blocks are independent; a block's steps run in order,
    carrying its state."""

    length: int
    batch: int
    heads: int
    steps: int
    tokens: int
    block_sequences: int
    block_heads: int

    @classmethod
    def whole(cls, length: int, batch: int, heads: int) -> SegmentPlan:
        """The plan of one op call: one block of every head, one step of every token."""
        return cls(length=length, batch=batch, heads=heads, steps=1, tokens=length, block_sequences=batch, block_heads=heads)

    @property
    def last(self) -> int:
        """The last step's tokens."""
        return self.length - (self.steps - 1) * self.tokens

    def bounds(self) -> list[tuple[int, int]]:
        """Each step's ``(start, end)`` in the sequence."""
        return [(s * self.tokens, min((s + 1) * self.tokens, self.length)) for s in range(self.steps)]

    def blocks(self) -> list[HeadBlock]:
        """Each head block, batch-major: the sequences first, then a sequence's write heads."""
        return [
            HeadBlock(batch=(b, min(b + self.block_sequences, self.batch)), heads=(h, min(h + self.block_heads, self.heads)))
            for b in range(0, self.batch, self.block_sequences)
            for h in range(0, self.heads, self.block_heads)
        ]


def _plan(length, strategy: HeadFirst | TokenFirst, batch, heads, window):
    whole_tokens = strategy.max_tokens is None or length <= strategy.max_tokens
    whole_heads = strategy.max_heads is None or batch * heads <= strategy.max_heads
    if whole_tokens and whole_heads:
        return SegmentPlan.whole(length, batch, heads)
    from fsla.ops._ext import extension

    steps, tokens, sequences, block_heads = extension().fsla_segment_plan(
        length, 0 if whole_tokens else strategy.max_tokens, 0 if whole_heads else strategy.max_heads,
        batch, heads, window)
    return SegmentPlan(length=length, batch=batch, heads=heads, steps=int(steps), tokens=int(tokens),
                       block_sequences=int(sequences), block_heads=int(block_heads))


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
class ExecutionStrategy:
    """A library traversal. Custom selection belongs in the function passed to `FSLA(execution=...)`."""

    def working_memory_bytes(self, context: ExecutionContext) -> int:
        """Peak modeled simultaneous internal tensor storage at the requested boundary."""
        return _resolve(context, self).working_memory_bytes


@dataclass(frozen=True, slots=True)
class Unsegmented(ExecutionStrategy):
    """One projection of the entire input and one prefill call."""


@dataclass(frozen=True, slots=True)
class HeadFirst(ExecutionStrategy):
    """Finish one block's token ranges before starting the next block."""

    max_heads: int | None = None
    max_tokens: int | None = None

    def __post_init__(self):
        if self.max_tokens is not None:
            _positive("max_tokens", self.max_tokens)
        if self.max_heads is not None:
            _positive("max_heads", self.max_heads)


@dataclass(frozen=True, slots=True)
class TokenFirst(ExecutionStrategy):
    """Complete all head blocks of each token range before moving to the next range."""

    max_tokens: int
    max_heads: int | None = None

    def __post_init__(self):
        _positive("max_tokens", self.max_tokens)
        if self.max_heads is not None:
            _positive("max_heads", self.max_heads)


def default_execution(context: ExecutionContext) -> ExecutionStrategy:
    """The established head-first traversal with a logical maximum of 65,536 tokens per range."""
    return HeadFirst(max_tokens=65_536)


@dataclass(frozen=True, slots=True)
class _Execution:
    context: ExecutionContext
    strategy: ExecutionStrategy
    plan: SegmentPlan

    @property
    def working_memory_bytes(self) -> int:
        from fsla.execution.memory import _peak

        return _peak(self)[0]


_observer: ContextVar[list[_Execution] | None] = ContextVar("fsla_execution", default=None)


@contextmanager
def _observe_execution():
    """Collect the actual choices of calls in this scope without invoking their selectors again."""
    records = []
    token = _observer.set(records)
    try:
        yield records
    finally:
        _observer.reset(token)


def _resolve(context: ExecutionContext, strategy: ExecutionStrategy) -> _Execution:
    if context.length < 1 or context.batch < 1 or context.write_heads < 1:
        raise InfeasibleStrategy("prefill requires positive length, batch and write heads")
    try:
        if type(strategy) is Unsegmented:
            plan = SegmentPlan.whole(context.length, context.batch, context.write_heads)
        elif type(strategy) in (HeadFirst, TokenFirst):
            plan = _plan(context.length, strategy, context.batch, context.write_heads, context.window)
        else:
            raise TypeError("execution must return a library ExecutionStrategy (Unsegmented, HeadFirst or TokenFirst)")
    except (ValueError, RuntimeError, OverflowError, ImportError) as exc:
        raise InfeasibleStrategy(str(exc)) from exc
    if _physical(plan.tokens) >= 2 ** 31:
        raise InfeasibleStrategy("one prefill step's tiled token count must fit a signed int32")
    return _Execution(context, strategy, plan)


def _select(context: ExecutionContext, selector) -> _Execution:
    selected = _resolve(context, selector(context))
    observer = _observer.get()
    if observer is not None:
        observer.append(selected)
    return selected


def _physical(tokens: int) -> int:
    from fsla.routing.quant import TILE_TOKENS

    return -(-tokens // TILE_TOKENS) * TILE_TOKENS
