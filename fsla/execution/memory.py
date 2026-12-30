# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Peak live storage at the selected prefill boundary."""
from __future__ import annotations

from fsla.execution.context import ExecutionContext
from fsla.execution.geometry import _block_floor, _physical, _shape, _StepShape
from fsla.execution.strategies import ExecutionStrategy, HeadFirst, InfeasibleStrategy, TokenFirst, _positive
from fsla.ops.produce import hidden_copy_bytes


class _StepTooLarge(InfeasibleStrategy):
    """This candidate exceeds a native limit. A smaller block or token span may fit."""


def _step_shape(context: ExecutionContext):
    """The step's aligned level widths, mask unions and batch-head counts at the planner boundary."""
    from fsla.ops._ext import device_index

    batch = _positive("batch", context.batch)
    writers = batch * _positive("write_heads", context.write_heads)
    batch_terms = writers * _positive("read_terms", context.read_terms)
    return (device_index(context.device), list(context.widths), list(context.masked), batch_terms, writers,
            context.value_width, context.hidden_width, context.gain_columns)


def step_bytes(context: ExecutionContext, tokens: int) -> tuple[int, int]:
    """Worst-case workspace and projected inputs including scale products for a step of all heads, including a partial
    last window. The planner prices the complete 64-token tiles the layer requests for ``tokens`` logical tokens."""
    from fsla.ops._ext import extension

    _positive("tokens", tokens)
    workspace, inputs = extension().fsla_step_bytes(*_step_shape(context), tokens)[:2]
    if not workspace:
        raise _StepTooLarge(f"prefill step exceeds native limits for {context.batch * context.write_heads} writers "
                            f"and {tokens} tokens")
    return workspace, inputs


def working_memory_bytes(context: ExecutionContext, strategy: ExecutionStrategy) -> int:
    """Peak live tensor bytes allocated by this call, including its result and excluding caller storage."""
    return _peak(context, strategy, _shape(context, strategy))


def _input_bytes(c: ExecutionContext, sequences: int, length: int) -> int:
    """Largest preparation over the blocks of a range. Whole windows preserve alignment at every token origin."""
    def cost(offset):
        return hidden_copy_bytes(c.input_strides, c.input_base_mod_16 + offset,
                                 sequences, length, c.hidden_width)

    first = cost(0)
    # A direct multi-sequence block already requires aligned pitch, including the start of a short last block.
    # For singleton blocks the pitch is unused. If the first two origins are aligned, every origin is.
    if not first and sequences == 1 and c.batch > 1:
        return cost(2 * c.input_strides[0])
    return first


def _step_storage(context, shape, sizes):
    """Share the native answer across orders within one search, including rejected geometries."""
    if sizes is None:
        return step_bytes(shape.block_context(context), shape.tokens)
    if shape not in sizes:
        try:
            sizes[shape] = step_bytes(shape.block_context(context), shape.tokens)
        except _StepTooLarge:
            sizes[shape] = None
            raise
    if sizes[shape] is None:
        raise _StepTooLarge("step exceeds native limits")
    return sizes[shape]


def _peak(c: ExecutionContext, strategy: ExecutionStrategy, p: _StepShape, sizes=None) -> int:
    return max(_phase_bytes(c, strategy, p, sizes))


def _phase_bytes(c: ExecutionContext, strategy: ExecutionStrategy, p: _StepShape, sizes=None) -> tuple[int, int, int]:
    """Bytes live at producer, attention and output projection, in order.

    A single token range takes the head-first path in either order. The regular step bounds
    all remainders because a whole window preserves input alignment.
    """
    split = p.steps > 1
    token_first = split and isinstance(strategy, TokenFirst)
    writers = p.block_sequences * p.block_heads
    total = c.batch * c.write_heads
    blocked = writers != total
    full = c.output == "full"
    state = 0 if c.stateful or not split else (total if token_first else writers) * c.state_bytes_per_head
    density = writers * (1 + c.read_terms) * len(c.widths)
    counts = writers * (1 + c.producer_rows) * 8
    length = p.tokens
    workspace, inputs = _step_storage(c, p, sizes)
    tiled = _physical(length)
    rows = tiled * writers
    # C++ prices the workspace's mask union on both sides. The producer shares a tied read mask with its write.
    inputs -= c.aliased_mask_digits * rows // 8
    factors = 4 * rows * (1 + c.read_terms * (len(c.widths) > 1))
    joint = rows * (c.value_width + 1) * 4
    copy = _input_bytes(c, p.block_sequences, length)
    # Only split token-first projection streams the vectors into an already allocated result.
    span = length if full and token_first else c.length
    vectors = total * span * c.value_width * 2
    result = c.batch * c.length * c.hidden_width * 2 if full else 0
    assembled = blocked or (split and not (full and token_first))
    fixed = state + density + inputs + (result if token_first else 0)
    producer = fixed - factors + counts + copy + (vectors if assembled else 0)
    attention = fixed + vectors + workspace + joint
    projection = result + vectors + (state if token_first else 0) if full else 0
    return producer, attention, projection


def _grid_limits(context: ExecutionContext) -> tuple[int, int]:
    """Return a legal carry block and enough whole windows for one grid of intra work."""
    from fsla.ops._ext import extension

    if context.window < 1 or context.multiprocessors < 1:
        raise InfeasibleStrategy("grid sizing requires a device prefill window and SM count")
    required, pair = extension().fsla_step_bytes(*_step_shape(context), 1)[2:]
    writers = _block_floor(context, required)
    tokens = -(-context.multiprocessors // writers) * pair
    return writers, min(context.length, -(-tokens // context.window) * context.window)


def heads_for_full_grid(context: ExecutionContext) -> int:
    """Smallest legal block covering one carry CTA per SM, capped at the available writers."""
    return _grid_limits(context)[0]


def minimum_efficient_tokens(context: ExecutionContext) -> int:
    """Structural intra grid target at heads_for_full_grid, capped by the input. No timing estimate."""
    return _grid_limits(context)[1]


def _candidate(context, order, heads, tokens):
    """Represent an unrestricted axis without an artificial upper bound."""
    if heads == context.batch * context.write_heads:
        heads = None
    if order is HeadFirst and tokens == context.length:
        tokens = None
    return order(max_heads=heads, max_tokens=tokens)


def _split_windows(context):
    if context.window < 1:
        raise InfeasibleStrategy("token search requires the device's prefill window")
    # Every physical window is already tile aligned.
    return min(context.length - 1, 2 ** 31 - 1) // context.window


def largest_fitting_tokens(context: ExecutionContext, memory_budget_bytes: int, *,
                           order: type[HeadFirst] | type[TokenFirst], max_heads: int | None = None) -> int | None:
    """Largest legal span fitting the call peak, including returned storage, or None."""
    budget = _positive("memory_budget_bytes", memory_budget_bytes)
    if order not in (HeadFirst, TokenFirst):
        raise TypeError("order must be HeadFirst or TokenFirst")
    if max_heads is not None:
        _positive("max_heads", max_heads)

    return _largest_fitting_tokens(context, budget, order, max_heads, None)


def _largest_fitting_tokens(context, budget, order, max_heads, sizes, minimum=1):
    def fits(tokens):
        choice = _candidate(context, order, max_heads, tokens)
        try:
            return _peak(context, choice, _shape(context, choice), sizes) <= budget
        except _StepTooLarge:
            return False

    # Removing the split can release state and assembly storage at once.
    if _physical(context.length) < 2 ** 31 and fits(context.length):
        return context.length
    if minimum >= context.length:
        return None
    hi = _split_windows(context)
    # Growing the span past the batch pitch adds a copy that every larger regular span also needs.
    lo = (minimum - 1) // context.window
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid * context.window):
            lo = mid
        else:
            hi = mid - 1
    return lo * context.window if lo * context.window >= minimum else None
