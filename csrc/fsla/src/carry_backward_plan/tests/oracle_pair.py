# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Check each writer's published token ranges against structural masks, without fixing the box scoring policy."""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from fsla.operands.masks import WORD_BITS, pack_tokens
from tests.oracle.backward_inputs import pair


@dataclass(frozen=True)
class Span:
    """A decoded projection in logical order. Row G is the writer. Digits span [start, stop)."""

    writer: int
    row: int
    level: int
    action: str
    start: int
    stop: int
    words: torch.Tensor


def decode_plan(workspace, made, consumer: str) -> tuple[Span, ...]:
    """Read an actual plan, resolving aliases, implicit dense rows and singletons to projected words."""
    raise NotImplementedError("carry_backward_plan owes its record decoder with the first published layout")


def projected_words(made, tokens: int, consumer: str, spans: tuple[Span, ...]) -> torch.Tensor:
    """Require a partition of every writer and level in each role and OR its original support words."""
    routes, masks = made.routes, made.masks
    terms = routes.read_terms
    widths = routes.topology.padded_widths
    assert consumer in ("read", "write")
    assert 0 < tokens <= routes.tokens and routes.tokens % WORD_BITS == 0
    sources = {}
    for row in range(terms + 1):
        for level, width in enumerate(widths):
            # Normalize implicit dense support to the logical extent. No high-byte test is valid here.
            bits = torch.zeros((routes.batch, routes.tokens, routes.write_heads, width), dtype=torch.bool)
            live = masks.live(routes, row, level)
            bits[:, :tokens, :, :live.shape[-1]] = live[:, :tokens].cpu()
            sources[row, level] = pack_tokens(bits).flatten(0, 1)

    writers = routes.batch * routes.write_heads
    next_digit = {(writer, row, level): 0 for writer in range(writers) for row, level in sources}
    projected = []
    for span in spans:
        key = span.writer, span.row, span.level
        assert key in next_digit and next_digit[key] == span.start, (key, span.start)
        assert span.start < span.stop <= widths[span.level]
        assert span.words.dtype == torch.int32 and span.words.shape == (routes.tokens // WORD_BITS,)
        deposit = (span.row == terms) == (consumer == "read")
        assert span.action == ("deposit" if deposit else "contract"), (key, consumer)
        selected = sources[span.row, span.level][span.writer, :, span.start:span.stop]
        word = selected[:, 0].clone()
        for column in selected[:, 1:].unbind(1):
            word.bitwise_or_(column)
        projected.append(word)
        next_digit[key] = span.stop
    assert all(end == widths[level] for (_, _, level), end in next_digit.items())
    return torch.stack(projected)


@dataclass
class Plan:
    call: object
    spans: tuple[Span, ...] = ()


def _subject(plan):
    call = plan.call
    call.launch().call()
    plan.spans = decode_plan(call.outputs["workspace"].cpu(), call.made, call.inputs["consumer"])
    return {"words": torch.stack([span.words for span in plan.spans])}


def _reference(plan):
    call = plan.call
    return {"words": projected_words(call.made, call.tokens, call.inputs["consumer"], plan.spans)}, {}


def _pair(name):
    entry = pair(name, _reference, ("words",))
    return replace(entry, prepare=lambda cell, params: Plan(entry.prepare(cell, params)), subject=_subject)


carry_backward_plan = _pair("carry_backward_plan")
carry_backward_plan_write = _pair("carry_backward_plan_write")
