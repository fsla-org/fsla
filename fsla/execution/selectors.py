# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Picklable prefill selectors with explicit objectives and constraints."""
from __future__ import annotations

from functools import partial

import torch

from fsla.execution.context import ExecutionContext
from fsla.execution.geometry import _blocks, _physical, _shape
from fsla.execution.memory import (
    _candidate,
    _grid_limits,
    _overlap,
    _peak,
    _split_windows,
    largest_fitting_tokens,
    working_memory_bytes,
)
from fsla.execution.strategies import ExecutionStrategy, HeadFirst, InfeasibleStrategy, TokenFirst, _positive


def _orders(order):
    if order is None:
        return (HeadFirst, TokenFirst)
    if order not in (HeadFirst, TokenFirst):
        raise TypeError("order must be HeadFirst or TokenFirst")
    return (order,)


def _minimum(context, *, min_tokens, min_heads, orders):
    total = context.batch * context.write_heads
    minimum = min(min_tokens, context.length)
    first = -(-minimum // context.window) if minimum < context.length and context.window else 0
    last = _split_windows(context) if minimum < context.length else 0
    best = None
    for heads in _blocks(context, min(total, min_heads)):
        # The full span has the same costs and visits in both orders.
        if _physical(context.length) < 2 ** 31:
            choice = _candidate(context, orders[0], heads, context.length)
            size = working_memory_bytes(context, choice)
            key = (size, 0, -heads, 0)
            if best is None or key < best[0]:
                best = key, choice
        if not last:
            continue
        for rank, order in enumerate(orders):
            for windows in range(first, last + 1):
                choice = _candidate(context, order, heads, windows * context.window)
                size = working_memory_bytes(context, choice)
                key = (size, 1, -heads, rank)
                if best is None or key < best[0]:
                    best = key, choice
                # The regular step grows with span. Only a clipped, unassembled projection can
                # increase the tail's peak, or overlapping batch rows remove a later input copy.
                if not _overlap(context):
                    if order is HeadFirst or heads < total or context.batch == 1 or context.output != "full":
                        break
                    shape = _shape(context, choice)
                    if _peak(context, choice, shape, regular_only=True)[0] >= best[0][0]:
                        break
    if best is None:
        raise InfeasibleStrategy("no legal prefill satisfies the requested minimums")
    return best[1]


def minimize_working_memory(*, min_tokens: int = 1, min_heads: int = 1, order=None):
    """Minimize peak bytes subject to regular block minimums. Short inputs and final tails may be smaller."""
    return partial(_minimum, min_tokens=_positive("min_tokens", min_tokens),
                   min_heads=_positive("min_heads", min_heads), orders=_orders(order))


def _maximize(context, *, budget, min_tokens, min_heads, orders):
    total = context.batch * context.write_heads
    longest, best = 0, None
    for heads in _blocks(context, min(total, min_heads)):
        for order in orders:
            tokens = largest_fitting_tokens(context, budget, order=order, max_heads=heads)
            if tokens is not None and tokens >= min(min_tokens, context.length) and tokens > longest:
                longest, best = tokens, _candidate(context, order, heads, tokens)
                if tokens == context.length:
                    return best
    if best is None:
        raise InfeasibleStrategy(f"no legal prefill satisfying the minimums fits {budget} working bytes")
    return best


def maximize_tokens_within_budget(memory_budget_bytes: int, *, min_tokens: int = 1, min_heads: int = 1, order=None):
    """Maximize tokens within a working memory budget, then prefer more writers and head-first order."""
    return partial(_maximize, budget=_positive("memory_budget_bytes", memory_budget_bytes),
                   min_tokens=_positive("min_tokens", min_tokens), min_heads=_positive("min_heads", min_heads),
                   orders=_orders(order))


def default_execution(context: ExecutionContext) -> ExecutionStrategy:
    """Minimize working bytes at the carry and intra grid targets for this device."""
    if context.window < 1 or context.input_dtype == torch.float64:
        return HeadFirst()
    heads, tokens = _grid_limits(context)
    return minimize_working_memory(min_tokens=tokens, min_heads=heads)(context)
