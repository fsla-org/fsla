# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Peak live storage at the selected prefill boundary."""
from __future__ import annotations

from dataclasses import replace

import torch

from fsla.execution.context import ExecutionContext
from fsla.execution.strategies import (
    ExecutionStrategy,
    HeadFirst,
    InfeasibleStrategy,
    TokenFirst,
    _physical,
    _positive,
    _shape,
    _StepShape,
)


def _step_shape(context: ExecutionContext):
    """The step's aligned level widths, mask unions and batch-head counts at the planner boundary."""
    from fsla.ops._ext import device_index

    batch = _positive("batch", context.batch)
    writers = batch * _positive("write_heads", context.write_heads)
    batch_terms = writers * _positive("read_terms", context.read_terms)
    return (device_index(context.device), list(context.widths), list(context.masked), batch_terms, writers,
            context.value_width)


def step_bytes(context: ExecutionContext, tokens: int) -> tuple[int, int]:
    """Worst-case workspace and projected inputs including scale products for a step of all heads, including a partial
    last window. The planner prices the complete 64-token tiles the layer requests for ``tokens`` logical tokens."""
    from fsla.ops._ext import extension

    _positive("tokens", tokens)
    workspace, inputs = extension().fsla_step_bytes(*_step_shape(context), tokens)[:2]
    return workspace, inputs


def working_memory_bytes(context: ExecutionContext, strategy: ExecutionStrategy) -> int:
    """Peak live working tensor bytes for a candidate, excluding parameters and public inputs and outputs."""
    return _peak(context, strategy, _shape(context, strategy))[0]


def _peak(c: ExecutionContext, strategy: ExecutionStrategy, p: _StepShape) -> tuple[int, str]:
    """Peak over producer, op and output map. Each stage releases its temporaries before the next.

    At fixed geometry, the largest block and range dominate the smaller tails. A partial final tile can
    require a contiguous projection input even when earlier ranges do not, so check the tail separately.
    """
    if c.input_dtype == torch.float64:
        raise InfeasibleStrategy("the working memory model covers fused inference, not the FP64 reference")
    token_first = isinstance(strategy, TokenFirst)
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
    for length in {p.tokens, p.last(c.length)}:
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
            peak = _peak(context, choice, _shape(context, choice))
        except InfeasibleStrategy:
            return False
        if minimum is None or peak < minimum:
            minimum = peak
        return peak[0] <= limit

    whole = HeadFirst()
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
