# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Peak live storage at the selected prefill boundary."""
from __future__ import annotations

from math import prod

from fsla.execution.context import ExecutionContext
from fsla.execution.geometry import _block_floor, _physical, _shape, _StepShape
from fsla.execution.strategies import (
    ExecutionStrategy,
    ForwardStrategy,
    HeadFirst,
    InfeasibleStrategy,
    ReadFirst,
    TokenFirst,
    TrainingStrategy,
    WriteFirst,
    _positive,
)
from fsla.ops import backward
from fsla.ops.produce import hidden_copy_bytes
from fsla.ops.workspace import together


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
    if context.training is not None:
        if not isinstance(strategy, TrainingStrategy):
            raise TypeError("training requires a TrainingStrategy")
        shape = _shape(context, strategy)
        return training_schedule(context, strategy, shape)[0]
    if isinstance(strategy, TrainingStrategy):
        raise TypeError("inference requires a forward strategy")
    return max(_phase_bytes(context, strategy, _shape(context, strategy)))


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


def _workspace(c, sequences, heads, logical, segmented):
    from fsla.ops._ext import device_index

    try:
        return backward.workspace_for(c.training.layout, c.masked, sequences, heads, c.hidden_width,
                                      c.value_width, logical, segmented, c.training.edges, device_index(c.device))
    except backward.GeometryTooLarge as error:
        raise _StepTooLarge(str(error)) from error


def _scan_peak(c, p, read_first, *, token_first=False, budget=None, visits=None):
    """Repeated block shapes share the allowance of their most constrained occurrence on each pass."""
    if token_first and p.steps > 1:
        positions = {}
        for block in p.blocks(c.batch, c.write_heads):
            b, h = block.batch, block.heads
            shape = b[1] - b[0], h[1] - h[0]
            start = b[0] * c.write_heads + h[0]
            first, _ = positions.get(shape, (start, start))
            positions[shape] = first, start
        return max(_block_peak(c, p, read_first, b, h, budget, visits, offsets)
                   for (b, h), offsets in positions.items())
    return max(_block_peak(c, p, read_first, b, h, budget, visits, None)
               for b in {p.block_sequences, c.batch % p.block_sequences or p.block_sequences}
               for h in {p.block_heads, c.write_heads % p.block_heads or p.block_heads})


def _block_peak(c, p, read_first, sequences, heads, budget, visits, offsets):
    """Price one block at the last opening and first closing visit of each regular run and the tail."""
    writers = sequences * heads
    active = writers if offsets is None else c.batch * c.write_heads
    earliest, latest = offsets or (0, 0)
    width, channels = sum(c.widths), c.value_width
    per_read = 4 * writers * c.read_terms * width
    per_write = 4 * writers * (width + channels)
    replay = active * c.state_bytes_per_head if p.steps > 1 else 0
    reverse = 4 * active * prod(c.widths) * (channels + 1) if p.steps > 1 else 0
    if visits is None:
        # Only the maximum of each equal-length run matters during the geometry search.
        groups = [(0, p.tokens, p.steps - 1)] if p.steps > 1 else []
        start = (p.steps - 1) * p.tokens
        groups.append((start, c.length - start, 1))
    else:
        # A different number of pending gradients is live at each actual visit.
        groups = [(start, stop - start, 1) for start, stop in p.bounds(c.length)]
    retained = peak = 0

    def charge(live_bytes, *requirements):
        nonlocal peak
        if visits is None:
            peak = max(peak, live_bytes + sum(r.minimum.reserved for r in requirements))
            return ()
        selected = together(budget - live_bytes, *requirements)
        peak = max(peak, live_bytes + sum(w.reserved for w in selected))
        return selected

    for first, ascending in ((True, read_first), (False, not read_first)):
        state = replay if ascending else reverse
        for start, length, count in (groups if ascending else reversed(groups)):
            scratch = _workspace(c, sequences, heads, length, p.steps > 1)
            physical = _physical(length)
            own = physical * (per_read if ascending else per_write)
            other = physical * (per_write if ascending else per_read)
            seeds = 4 * writers * physical * (channels + 1)
            cotangent = 2 * writers * physical * channels
            finish = not first or p.steps == 1
            reciprocal = 4 * writers * physical if finish else 0

            if first:
                retained += own // writers * active * (count - 1)
                live = state + retained + own // writers * latest
            else:
                live = state + retained - other // writers * earliest
                if offsets is not None and c.training.edges & 1:
                    live += c.batch * c.hidden_width * (2 * c.length + 4 * length)
            readout = intra = producer = ()
            if first or p.steps > 1:
                readout = charge(live + seeds + cotangent + reciprocal, scratch.readout)
            local = cotangent + reciprocal if finish else 0
            scan = charge(live + own + seeds + local, *(scratch.read if ascending else scratch.write))
            if first:
                retained += own // writers * active
            else:
                intra = charge(live + own + local + 4 * writers * physical, scratch.intra)
                producer = charge(live + own + _input_bytes(c, sequences, length), scratch.producer)
                retained -= count * active * (other // writers)
            if visits is not None:
                visits[sequences, heads, start, first] = backward.Visit(
                    readout[0] if readout else None, scan, intra[0] if intra else None, producer[0] if producer else None)
    return peak


def _training_base(c, p, sizes):
    """Forward peak and fixed backward bytes, including retained graph saves."""
    training = c.training
    if training is None:
        raise ValueError("expected a training context")
    writers = p.block_sequences * p.block_heads
    total = c.batch * c.write_heads
    rows = writers * _physical(p.tokens)
    full_rows = total * _physical(c.length)
    width, levels, terms = sum(c.widths), len(c.widths), c.read_terms
    workspace, inputs = _step_storage(c, p, sizes)
    factors = 4 * rows * (1 + terms * (levels > 1))
    operands = inputs - factors - c.aliased_mask_digits * rows // 8
    joint = 4 * rows * (c.value_width + 1)
    density = (1 + terms) * levels
    counts = 8 * writers * (1 + c.producer_rows)
    copy = _input_bytes(c, p.block_sequences, p.tokens)
    vectors = 2 * total * c.length * c.value_width
    result = c.batch * c.length * c.hidden_width * 2 if c.output == "full" else 0
    state = c.state_bytes_per_head if p.steps > 1 else 0
    if training.edges:
        extra = (terms + 1) * width + 4 * (c.gain_columns + len(training.layout.maximum_sides))
        retained = full_rows * ((operands + joint) // rows + extra) + total * p.steps * density
        live = retained
    else:
        retained = 0
        live = operands + joint + writers * density

    def forward(active):
        return vectors + max(live + active * state + max(counts + copy, workspace + factors), retained + result)

    # Linear backward can pack a strided output cotangent. This copy dies before the attention pullback.
    projected = retained + vectors + result + training.output_weight + (vectors if training.edges else 0)
    return {HeadFirst: forward(writers), TokenFirst: forward(total)}, projected + result, projected


def _backward_bytes(c, p, base, order, read_first, *, budget=None, visits=None):
    """The input gradient is either a full FP32 destination or a BF16 result plus a closing range."""
    _, projection, projected = base
    training = c.training
    if not training.edges:
        return projection
    token_first = order is TokenFirst and p.steps > 1
    elements = c.batch * c.length * c.hidden_width if training.edges & 1 else 0
    fixed = projected + training.parameter_accumulation + (0 if token_first else 4 * elements)
    available = None if budget is None else budget - fixed
    scan = _scan_peak(c, p, read_first, token_first=token_first, budget=available, visits=visits)
    return max(projection, fixed + max(scan, training.parameter_casts + 2 * elements))


def training_bytes(c: ExecutionContext, strategy: TrainingStrategy, p: _StepShape) -> tuple[int, int, int]:
    """Minimum forward and both scan peaks for the specified traversals."""
    base = _training_base(c, p, None)
    return (base[0][strategy.forward], _backward_bytes(c, p, base, strategy.backward, True),
            _backward_bytes(c, p, base, strategy.backward, False))


def training_schedule(c: ExecutionContext, strategy: TrainingStrategy, p: _StepShape) -> tuple[int, dict]:
    """Freeze per-visit workspace choices before production. Keep tensor allocation in the ops."""
    base = _training_base(c, p, None)
    read_first = strategy.scan is ReadFirst
    forward = base[0][strategy.forward]
    minimum = max(forward, _backward_bytes(c, p, base, strategy.backward, read_first))
    budget = strategy.memory_budget_bytes if strategy.memory_budget_bytes is not None else minimum
    if budget < minimum:
        raise InfeasibleStrategy(f"training requires at least {minimum} working bytes, budget is {budget}")
    visits = {}
    peak = _backward_bytes(c, p, base, strategy.backward, read_first, budget=budget, visits=visits)
    return max(forward, peak), visits


def _priced(c: ExecutionContext, strategy: ForwardStrategy, sizes) -> tuple[int, ExecutionStrategy]:
    """Factor the independent training choices once per geometry. Head-first and read-first win ties."""
    p = _shape(c, strategy)
    if c.training is None:
        return max(_phase_bytes(c, strategy, p, sizes)), strategy
    key = (TrainingStrategy, p)
    if sizes is None or key not in sizes:
        base = _training_base(c, p, sizes)
        costs = [(order, scan, _backward_bytes(c, p, base, order, scan is ReadFirst))
                 for order in (HeadFirst, TokenFirst) for scan in (ReadFirst, WriteFirst)]
        if sizes is not None:
            sizes[key] = base[0], costs
        forwards = base[0]
    else:
        forwards, costs = sizes[key]
    forward = type(strategy)
    order, scan, size = min(costs, key=lambda option: max(forwards[forward], option[2]))
    return max(forwards[forward], size), TrainingStrategy(
        forward, order, scan, max_heads=strategy.max_heads, max_tokens=strategy.max_tokens)


def _phase_bytes(c: ExecutionContext, strategy: ForwardStrategy, p: _StepShape, sizes=None) -> tuple[int, int, int]:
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
            return _priced(context, choice, sizes)[0] <= budget
        except _StepTooLarge:
            return False

    # Removing the split can release state and assembly storage at once.
    if _physical(context.length) < 2 ** 31 and fits(context.length):
        return context.length
    if minimum >= context.length:
        return None
    hi = _split_windows(context)
    if context.training is not None:
        # A short last range changes retention at the second traversal's first visit.
        return next((span for span in range(hi * context.window, minimum - 1, -context.window)
                     if fits(span)), None)
    # Growing the span past the batch pitch adds a copy that every larger regular span also needs.
    lo = (minimum - 1) // context.window
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid * context.window):
            lo = mid
        else:
            hi = mid - 1
    return lo * context.window if lo * context.window >= minimum else None
