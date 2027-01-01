# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Picklable prefill selectors with explicit objectives and constraints."""
from __future__ import annotations

from dataclasses import replace
from functools import partial

from fsla.execution.context import ExecutionContext
from fsla.execution.geometry import _blocks, _physical
from fsla.execution.memory import (
    _candidate,
    _grid_limits,
    _largest_fitting_tokens,
    _priced,
    _split_windows,
    _StepTooLarge,
)
from fsla.execution.strategies import (
    ExecutionStrategy,
    HeadFirst,
    InfeasibleStrategy,
    ReadFirst,
    TokenFirst,
    TrainingStrategy,
    _positive,
)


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
    # A full span releases private state. For splits, the first legal window count attains
    # the lowest peak, but a later span can tie it while projection dominates.
    sizes = {}
    best = None
    for heads in _blocks(context, min(total, min_heads)):
        candidates = []
        if _physical(context.length) < 2 ** 31:
            candidates.append(_candidate(context, orders[0], heads, context.length))
        if last and first <= last:
            windows = range(first, last + 1) if context.training is not None else (first,)
            candidates.extend(_candidate(context, order, heads, n * context.window)
                              for n in windows for order in orders)
        for choice in candidates:
            try:
                size, _ = _priced(context, choice, sizes)
            except _StepTooLarge:
                continue
            if best is None or size < best:
                best = size
    if best is None:
        raise InfeasibleStrategy("no legal prefill satisfies the requested minimums")
    return _maximize(context, budget=best, min_tokens=min_tokens, min_heads=min_heads, orders=orders, sizes=sizes)


def minimize_working_memory(*, min_tokens: int = 1, min_heads: int = 1, order=None):
    """Minimize call peak including the result, then prefer longer spans, more writers and head-first order."""
    return partial(_minimum, min_tokens=_positive("min_tokens", min_tokens),
                   min_heads=_positive("min_heads", min_heads), orders=_orders(order))


def _maximize(context, *, budget, min_tokens, min_heads, orders, sizes=None):
    total = context.batch * context.write_heads
    if sizes is None:
        sizes = {}
    longest, best = 0, None
    for heads in _blocks(context, min(total, min_heads)):
        for order in orders:
            tokens = _largest_fitting_tokens(context, budget, order, heads, sizes, min_tokens)
            if tokens is not None and tokens > longest:
                longest = tokens
                _, best = _priced(context, _candidate(context, order, heads, tokens), sizes)
                if isinstance(best, TrainingStrategy):
                    best = replace(best, memory_budget_bytes=budget)
                if tokens == context.length:
                    return best
    if best is None:
        raise InfeasibleStrategy(f"no legal prefill satisfying the minimums fits {budget} working bytes")
    return best


def maximize_tokens_within_budget(memory_budget_bytes: int, *, min_tokens: int = 1, min_heads: int = 1, order=None):
    """Maximize tokens within a peak budget including the result, then prefer more writers and head-first order."""
    return partial(_maximize, budget=_positive("memory_budget_bytes", memory_budget_bytes),
                   min_tokens=_positive("min_tokens", min_tokens), min_heads=_positive("min_heads", min_heads),
                   orders=_orders(order))


def default_execution(context: ExecutionContext) -> ExecutionStrategy:
    """Minimize working bytes at the carry and intra grid targets for this device."""
    if context.window < 1:
        return HeadFirst() if context.training is None else TrainingStrategy(HeadFirst, HeadFirst, ReadFirst)
    heads, tokens = _grid_limits(context)
    return minimize_working_memory(min_tokens=tokens, min_heads=heads)(context)
