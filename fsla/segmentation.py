# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Layer execution, including the compatibility policy and the shared block and token planner.

    layer = fsla.FSLA(routing, hidden_size=2048, num_heads=4, execution=fsla.max_memory(512 * 2**20))
    layer = fsla.FSLA(routing, hidden_size=2048, num_heads=4, execution=lambda c: fsla.TokenFirst(65_536))

A selector sees one metadata-only ExecutionContext per prefill and returns a binding execution order
and limits. Each physical step is one producer and public prefill over whole write heads. The native
planner preserves whole windows at every split. See docs/specs/interface/segments.md.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, replace
from typing import Literal

import torch

__all__ = [
    "ExecutionContext",
    "ExecutionStrategy",
    "HeadBlock",
    "HeadFirst",
    "InfeasibleStrategy",
    "SegmentContext",
    "SegmentHandle",
    "SegmentPlan",
    "SegmentPolicy",
    "TokenFirst",
    "Unsegmented",
    "default_execution",
    "max_memory",
    "max_tokens",
    "segment_plan",
    "step_bytes",
]


def _positive(name: str, value) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} is a positive exact int, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class SegmentPolicy:
    """THE MOST A STEP MAY HOLD: ``max_tokens`` tokens and ``max_heads`` WRITE heads (the state's owners; a step takes
    all terms of each read), each a positive exact int or ``None``,
    no limit on that axis."""

    max_tokens: int | None = None
    max_heads: int | None = None

    def __call__(self, context: ExecutionContext) -> ExecutionStrategy:
        return HeadFirst(max_heads=self.max_heads, max_tokens=self.max_tokens)

    def __post_init__(self) -> None:
        for name in ("max_tokens", "max_heads"):
            value = getattr(self, name)
            if value is not None:
                _positive(name, value)


#: THE LAYER'S POLICY when it is given none: 64 windows a step of every head, revisited when the prefill is first timed
DEFAULT_SEGMENTS = SegmentPolicy(max_tokens=65_536)


@dataclass(frozen=True, slots=True)
class SegmentContext:
    """WHAT A HANDLE IS TOLD of a call, none of it data: the digits of each level (its ALIGNED width, the data format a step
    holds: docs/specs/state/format.md#two-topologies), which levels each side can hold a
    mask on (a bit a level, the read side first: a level-side whose activation cannot make exact zeros has none), the
    batch, the write heads per sequence and terms per read, the values' channels a head, the device and the sequence's
    length in tokens."""

    widths: tuple[int, ...]
    masked: tuple[int, int]
    batch: int
    write_heads: int
    read_terms: int
    value_width: int
    device: torch.device
    length: int


#: A SEGMENT HANDLE: the call's context in, the policy of its steps out (``None``: no limit, one op call)
SegmentHandle = Callable[[SegmentContext], "SegmentPolicy | None"]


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


def segment_plan(length: int, policy: SegmentPolicy, *, batch: int, heads: int) -> SegmentPlan:
    """THE PLAN, made once a call: ``length`` tokens of ``batch`` sequences of ``heads`` write heads under ``policy``.

    The planner's answer (``fsla_segment_plan``, ``csrc/fsla/src/common/plan/segments.h``) on the current device's window
    (:func:`fsla.ops.window.window_of`). Heads: where the head maximum holds one sequence's write heads a block is the most
    whole sequences under it, else the most of one sequence's write heads, the last block of a sequence holding the rest.
    Tokens: a sequence no longer than the token maximum is one step; a longer one is cut into steps of the largest whole
    number of the card's windows under it, the last step shorter; where the maximum is below one window no cut exists, and
    the planner refuses the plan, naming the window. A call no maximum cuts is one op call and asks no card."""
    for name, value in (("length", length), ("batch", batch), ("heads", heads)):
        _positive(name, value)
    if type(policy) is not SegmentPolicy:
        raise TypeError(f"a segment plan is made under a fsla.SegmentPolicy, got {type(policy).__name__}")
    return _plan(length, policy, batch, heads, None)


def _plan(length, policy, batch, heads, window):
    whole_tokens = policy.max_tokens is None or length <= policy.max_tokens
    whole_heads = policy.max_heads is None or batch * heads <= policy.max_heads
    if whole_tokens and whole_heads:
        return SegmentPlan.whole(length, batch, heads)
    from fsla.ops._ext import extension
    from fsla.ops.window import window_of

    steps, tokens, sequences, block_heads = extension().fsla_segment_plan(
        length, 0 if whole_tokens else policy.max_tokens, 0 if whole_heads else policy.max_heads,
        batch, heads, window or window_of())
    return SegmentPlan(length=length, batch=batch, heads=heads, steps=int(steps), tokens=int(tokens),
                       block_sequences=int(sequences), block_heads=int(block_heads))


def _step_shape(context: SegmentContext):
    """The step's aligned level widths, mask unions and batch-head counts at the planner boundary."""
    from fsla.ops._ext import device_index

    batch = _positive("batch", context.batch)
    writers = batch * _positive("write_heads", context.write_heads)
    batch_terms = writers * _positive("read_terms", context.read_terms)
    return (device_index(context.device), list(context.widths), list(context.masked), batch_terms, writers,
            context.value_width)


@dataclass(frozen=True, slots=True)
class _MaxMemory:
    limit_bytes: int

    def __call__(self, context: SegmentContext) -> SegmentPolicy | ExecutionStrategy:
        """The layer uses its complete memory model. A SegmentContext alone exposes only step sizing."""
        from fsla.ops._ext import extension

        if isinstance(context, ExecutionContext):
            return _under_budget(context, self.limit_bytes)
        tokens, heads = extension().fsla_step_policy(
            *_step_shape(context), context.batch, _positive("length", context.length), self.limit_bytes)
        return SegmentPolicy(max_tokens=tokens or None, max_heads=heads or None)


def step_bytes(context: SegmentContext, tokens: int) -> tuple[int, int]:
    """Worst-case workspace and projected inputs including scale products for a step of all heads, including a partial
    last window. The planner prices the complete 64-token tiles the layer requests for ``tokens`` logical tokens."""
    from fsla.ops._ext import extension

    _positive("tokens", tokens)
    workspace, inputs = extension().fsla_step_bytes(*_step_shape(context), tokens)[:2]
    return workspace, inputs


def max_tokens(tokens: int) -> SegmentPolicy:
    """The policy of at most ``tokens`` tokens a step, every head."""
    return SegmentPolicy(max_tokens=tokens)


def max_memory(limit_bytes: int) -> _MaxMemory:
    """Select a strategy by the layer's peak working bytes, excluding weights and public inputs and outputs."""
    return _MaxMemory(_positive("limit_bytes", limit_bytes))


class InfeasibleStrategy(RuntimeError):
    """A requested bound, shape or working memory budget cannot be met."""


@dataclass(frozen=True, slots=True)
class ExecutionContext(SegmentContext):
    """Immutable prefill facts. Widths are aligned in `widths` and unpadded in `logical_widths`.

    `value_width` is the op's channel count, between the layer's logical count and the state's stored width.
    `output` is `full` or `projected`. No field retains an operand or requires a tensor value.
    """

    logical_widths: tuple[int, ...]
    hidden_width: int
    logical_value_width: int
    stored_value_width: int
    state_bytes_per_head: int
    stateful: bool
    output: Literal["full", "projected"]
    input_dtype: torch.dtype
    output_dtype: torch.dtype
    input_strides: tuple[int, int, int]
    capability: tuple[int, int]
    multiprocessors: int
    window: int
    producer_rows: int
    aliased_mask_digits: int
    projection_dtype: torch.dtype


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
        SegmentPolicy(self.max_tokens, self.max_heads)


@dataclass(frozen=True, slots=True)
class TokenFirst(ExecutionStrategy):
    """Complete all head blocks of each token range before moving to the next range."""

    max_tokens: int
    max_heads: int | None = None

    def __post_init__(self):
        _positive("max_tokens", self.max_tokens)
        SegmentPolicy(self.max_tokens, self.max_heads)


def default_execution(context: ExecutionContext) -> ExecutionStrategy:
    """The established head-first traversal with a logical maximum of 65,536 tokens per range."""
    return DEFAULT_SEGMENTS(context)


@dataclass(frozen=True, slots=True)
class _Execution:
    context: ExecutionContext
    strategy: ExecutionStrategy
    plan: SegmentPlan

    @property
    def working_memory_bytes(self) -> int:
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
    if type(strategy) is Unsegmented:
        policy = SegmentPolicy()
    elif type(strategy) in (HeadFirst, TokenFirst):
        policy = SegmentPolicy(strategy.max_tokens, strategy.max_heads)
    else:
        raise TypeError("execution must return a library ExecutionStrategy (Unsegmented, HeadFirst or TokenFirst)")
    try:
        plan = _plan(context.length, policy, context.batch, context.write_heads, context.window)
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


def _peak(execution: _Execution) -> tuple[int, str]:
    """Peak over producer, op and output map. Each stage releases its temporaries before the next.

    At fixed geometry, the largest block and range dominate the smaller tails. A partial final tile can
    require a contiguous projection input even when earlier ranges do not, so check the tail separately.
    """
    c, p = execution.context, execution.plan
    if c.input_dtype == torch.float64:
        raise InfeasibleStrategy("the working memory model covers fused inference, not the FP64 reference")
    token_first = isinstance(execution.strategy, TokenFirst)
    writers = p.block_sequences * p.block_heads
    total = c.batch * c.write_heads
    blocked = writers != total
    split = p.steps > 1
    full = c.output == "full"
    assembled = blocked or (split and not token_first)
    op_public = not full and not blocked and not split
    state = 0 if c.stateful or not split else (total if token_first else writers) * c.state_bytes_per_head
    block = replace(c, batch=p.block_sequences, write_heads=p.block_heads)
    density = (1 + c.read_terms) * len(c.widths)
    counts = (1 + c.producer_rows) * 8
    peaks = []
    for length in {p.tokens, p.last}:
        try:
            workspace, inputs = step_bytes(block, length)
        except (ValueError, RuntimeError, OverflowError, ImportError) as exc:
            raise InfeasibleStrategy(str(exc)) from exc
        tiled = _physical(length)
        rows = tiled * writers
        # C++ prices the workspace's mask union on both sides. The producer shares a tied read mask with its write.
        inputs -= c.aliased_mask_digits * rows // 8
        factors = 4 * rows * (1 + c.read_terms * (len(c.widths) > 1))
        step_output = rows * c.value_width * 2
        joint = rows * (c.value_width + 1) * 4
        sb, st, sd = c.input_strides
        contiguous = (sd == 1 and (length == 1 or st == c.hidden_width)
                      and (p.block_sequences == 1 or sb == length * c.hidden_width))
        cast = 0 if contiguous and c.input_dtype == torch.bfloat16 else p.block_sequences * length * c.hidden_width * 2
        span = length if token_first else c.length
        assembly = total * span * c.value_width * 2 if full and assembled else 0
        fixed = state + assembly + density + inputs
        common = f"state {state}, assembly {assembly}"
        peaks.append((fixed - factors + counts + cast, f"producer ({common}, cast {cast}, counts {counts})"))
        peaks.append((fixed + workspace + joint + (0 if op_public else step_output),
                      f"prefill ({common}, workspace {workspace}, joint {joint}, operands {inputs + density})"))
        if full:
            # At the output map the block loop has released its state. Token-first still owns all live heads.
            projection = assembly if assembled else step_output
            if token_first:
                projection += state
            tokens = c.batch * span
            if not assembled and tiled != length and c.batch > 1:
                projection += total * length * c.value_width * 2
            if c.projection_dtype != torch.bfloat16:
                projection += c.hidden_width * c.write_heads * c.value_width * 2
            if token_first and split:
                projection += tokens * c.hidden_width * c.output_dtype.itemsize
            if c.output_dtype != torch.bfloat16:
                projection += tokens * c.hidden_width * 2
            peaks.append((projection, "output projection"))
    return max(peaks)


def _fill_heads(context: ExecutionContext) -> int:
    from fsla.ops._ext import extension

    # Ask StepShape for the same fill bound used by the native step policy.
    try:
        return int(extension().fsla_step_bytes(*_step_shape(context), 1)[2])
    except (ValueError, RuntimeError, OverflowError, ImportError) as exc:
        raise InfeasibleStrategy(str(exc)) from exc


def _under_budget(context: ExecutionContext, limit: int) -> ExecutionStrategy:
    """Prefer filling blocks, then full spans. Compare token splits only with other splits.

    A full span can drop a state and an assembly allocation, so crossing that boundary is not monotone.
    For a fixed block and order among cuts that do split, the peak grows with the whole-window span.
    """
    total = context.batch * context.write_heads
    if context.input_dtype == torch.float64:
        raise InfeasibleStrategy("max_memory requires fused inference, not the FP64 reference")
    minimum = None

    def fits(choice):
        nonlocal minimum
        try:
            peak = _peak(_resolve(context, choice))
        except InfeasibleStrategy:
            return False
        if minimum is None or peak < minimum:
            minimum = peak
        return peak[0] <= limit

    whole = Unsegmented()
    if fits(whole):
        return whole
    if context.window < 1:
        raise InfeasibleStrategy("max_memory requires the device's prefill window")
    fill = min(total, _fill_heads(context))
    counts = [*(b * context.write_heads for b in range(context.batch, 0, -1)),
              *range(context.write_heads - 1, 0, -1)]
    for filling in (True, False):
        blocks = [n for n in counts if (n >= fill) == filling]
        for n in blocks:
            if n < total and fits(HeadFirst(n)):
                return HeadFirst(n)
        best = None
        best_windows = 0
        for n in blocks:
            for order in (HeadFirst, TokenFirst):
                lo, hi = best_windows, (context.length - 1) // context.window
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    choice = order(max_heads=n, max_tokens=mid * context.window)
                    if fits(choice):
                        lo = mid
                        best, best_windows = choice, mid
                    else:
                        hi = mid - 1
        if best is not None:
            return best
    if minimum is None:
        raise InfeasibleStrategy(f"no supported plan for a working memory budget of {limit} bytes")
    size, stage = minimum
    raise InfeasibleStrategy(f"max_memory limit of {limit} bytes cannot hold the smallest plan, requiring {size} bytes "
                             f"at {stage}")


def _legacy_choice(policy, context: ExecutionContext) -> ExecutionStrategy:
    if policy is None:
        return Unsegmented()
    if isinstance(policy, (SegmentPolicy, _MaxMemory)):
        return policy(context)
    bound = policy(SegmentContext(**{f.name: getattr(context, f.name) for f in fields(SegmentContext)}))
    if bound is None:
        return Unsegmented()
    if type(bound) is not SegmentPolicy:
        raise TypeError(f"a segment handle returns a fsla.SegmentPolicy or None, got {type(bound).__name__}")
    return bound(context)
