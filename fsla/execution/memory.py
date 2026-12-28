# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Peak live storage at the selected prefill boundary."""
from __future__ import annotations

from dataclasses import replace

import torch

from fsla.execution.context import ExecutionContext
from fsla.execution.geometry import _blocks, _physical, _shape, _StepShape
from fsla.execution.strategies import ExecutionStrategy, HeadFirst, InfeasibleStrategy, TokenFirst, _positive
from fsla.ops.produce import hidden_copy_bytes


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


def _input_bytes(c: ExecutionContext, sequences: int, length: int) -> int:
    """Largest preparation over the blocks of a range. Whole windows preserve alignment at every token origin."""
    def cost(offset):
        return hidden_copy_bytes(c.input_dtype, c.input_strides, c.input_base_mod_16 + offset,
                                 sequences, length, c.hidden_width)

    first = cost(0)
    # A direct multi-sequence block already requires aligned pitch, including the start of a short last block.
    # For singleton blocks the pitch is unused. If the first two origins are aligned, every origin is.
    if not first and sequences == 1 and c.batch > 1:
        return cost(c.input_strides[0] * c.input_dtype.itemsize)
    return first


def _peak(c: ExecutionContext, strategy: ExecutionStrategy, p: _StepShape, *, regular_only=False) -> tuple[int, str]:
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
    lengths = (p.tokens,) if regular_only or p.steps == 1 else (p.tokens, p.last(c.length))
    for length in dict.fromkeys(lengths):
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
        cast = _input_bytes(c, p.block_sequences, length)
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


def _grid_limits(context: ExecutionContext) -> tuple[int, int]:
    """Return a legal carry block and enough whole windows for one grid of intra work."""
    from fsla.ops._ext import extension

    if context.window < 1 or context.multiprocessors < 1:
        raise InfeasibleStrategy("grid sizing requires a device prefill window and SM count")
    try:
        required, pair = extension().fsla_step_bytes(*_step_shape(context), 1)[2:]
    except (ValueError, RuntimeError, OverflowError, ImportError) as exc:
        raise InfeasibleStrategy(str(exc)) from exc
    total = context.batch * context.write_heads
    writers = min(_blocks(context, min(total, required)))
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
    """Largest legal logical token span in the budget for one order and head bound, or None."""
    budget = _positive("memory_budget_bytes", memory_budget_bytes)
    if order not in (HeadFirst, TokenFirst):
        raise TypeError("order must be HeadFirst or TokenFirst")
    if max_heads is not None:
        _positive("max_heads", max_heads)

    def fits(tokens, *, regular_only=False):
        choice = _candidate(context, order, max_heads, tokens)
        shape = _shape(context, choice)
        return _peak(context, choice, shape, regular_only=regular_only)[0] <= budget

    # Removing the split can release state, assembly and projection storage at once.
    if _physical(context.length) < 2 ** 31 and fits(context.length):
        return context.length
    hi = _split_windows(context)
    # For a fixed batch pitch, growing the regular span can require packing once it crosses
    # that pitch. Further growth cannot remove the copy. Check the clipped output separately.
    lo = 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid * context.window, regular_only=True):
            lo = mid
        else:
            hi = mid - 1
    for windows in range(hi, 0, -1):
        if fits(windows * context.window):
            return windows * context.window
    return None
