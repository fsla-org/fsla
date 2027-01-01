# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Check each writer's published token ranges against structural masks, without fixing the box scoring policy."""
from __future__ import annotations

import math
import struct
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


def _record(buf, widths, share, terms, reverse, tokens):
    """Check the physical partitions independently of the planner's scores."""
    d = len(widths)
    boxes = [struct.unpack_from("<4H", buf, pos)[:d] for pos in (0, 8)]
    tiles, orders = [], []
    for pos, box in zip((16, 28), boxes, strict=True):
        fields = struct.unpack_from("<4H4B", buf, pos)
        tile, order = fields[:d], fields[4:4 + d]
        assert sorted(order) == list(range(d)) and tile[order[0]] >= 16
        assert all(0 < t <= b <= w and b % t == w % b == 0
                   for t, b, w in zip(tile, box, widths, strict=True))
        tiles.append(tile)
        orders.append(order)
    group, = struct.unpack_from("<I", buf, 40)
    assert group in (1, 2, 4, 8, 16)
    volume = min(math.prod(widths), 32768 // share)
    assert all(math.prod(box) == volume for box in boxes)
    assert math.prod(map(max, *boxes)) == volume * group
    f, r = map(math.prod, tiles)
    if group > 1:
        assert 16 <= f <= 128 and 16 <= r <= 256
        assert f * r == volume * group and all(v == 1 for v in map(min, *tiles))
    n, banks = min(f, 2 * share), 128 // share
    destinations = -(-volume // (banks * n))
    workers = 4 if destinations >= 4 else 2
    shards = min(banks, workers)
    first = orders[1][0]
    second = orders[1][1] if d > 1 else d
    height = min(16, tiles[1][second]) if d > 1 else 1
    span = max(8, n * banks // 4)
    panel = 32 * banks * n if n == 128 else 128 * n
    pitch = 64 * (32 * (d - 1) + max(32, min(tiles[0][orders[0][0]], span)))
    landing = 128 * 32 * d
    route = struct.unpack_from("<12I", buf, 48)
    assert route[:-1] == (volume, f, r, n, workers, max(8, span // 2), 16 * height, banks, panel, pitch, landing)

    scan = struct.unpack_from("<32I", buf, 128)
    assert scan[:6] == (reverse, terms if reverse else 1, 1 if reverse else terms,
                        1 + (tokens - 1) % 4096, destinations, shards)
    assert scan[7:12] == (r // (16 * height), first, second, height, tiles[1][first] // 16)
    image = 16384
    mass = image + 65536
    routes = mass + 4 * (32768 // share)
    controls = routes + 12 * (32768 // share)
    scratch = controls + 4096
    arena = scratch + 4 * 1536
    deposit = 2 * panel + pitch
    seeds = arena + workers * (landing + (deposit if workers == 2 else 0))
    selectors = max(arena + workers * deposit, seeds + shards * 256 * share)
    backup = selectors + (1024 * workers if reverse else 0)
    end = backup + (8 * volume if reverse and workers == 4 else 0)
    assert route[-1] == end <= 224 * 1024
    assert scan[12:24] == (image, mass, routes, controls, scratch, arena, deposit, landing,
                           selectors, backup, seeds, 256 * share)
    port_end = 264 + workers * 16
    result = 264 if workers == 4 else port_end + (destinations * 8 if reverse else 0)
    columns = (32 if result + shards * (share + 40) <= 512 else 16) if reverse else 128 // workers
    stride = columns + (share + 8 if reverse else 0)
    high = max(port_end + 8 * destinations, result + stride * shards) if reverse else 512
    assert scan[6] == columns and high <= 512
    assert reverse or result + stride * workers <= 480
    assert scan[24:] == (264, port_end if reverse else 480, result, stride, high, end,
                         -(-tokens // 4096), tokens)
    return tiles


def _support(exact, source):
    """Recover both 16-token halves of every original mask word."""
    lanes = torch.arange(16, dtype=torch.int32)
    rows = exact.reshape(-1, 16, 1)
    original = ((rows >> lanes) & 0x10001) << lanes[:, None]
    restored = original.sum(dim=1, dtype=torch.int32).reshape_as(source)
    assert torch.equal(restored, source)


def decode_plan(workspace, made, consumer: str, tokens: int) -> tuple[Span, ...]:
    """Decode only initialized words. An unused reservation may contain arbitrary bytes."""
    routes, masks = made.routes, made.masks
    terms, widths = routes.read_terms, routes.topology.padded_widths
    words, writers = routes.tokens // WORD_BITS, routes.batch * routes.write_heads
    assert consumer in ("read", "write") and 0 < tokens <= routes.tokens
    reverse = consumer == "write"
    share = 64 if made.values.shape[-1] >= 64 else 32
    data = bytes(workspace[:256 * writers].tolist())
    records = [_record(data[start:start + 256], widths, share, terms, reverse, tokens)
               for start in range(0, len(data), 256)]
    planes = workspace[256 * writers:].view(torch.int32)
    entries = {(row, level): mask.cpu().reshape(writers, words, width)
               for row in range(terms + 1) for level, width in enumerate(widths)
               if (mask := masks.entry(row, level)) is not None}
    pos, support = 0, sum(mask.numel() for mask in entries.values())
    dense = pack_tokens((torch.arange(routes.tokens) < tokens).view(1, -1, 1, 1)).flatten()
    empty = torch.zeros_like(dense)
    spans = []
    for row in range(terms + 1):
        deposit = (row == terms) != reverse
        for level, width in enumerate(widths):
            source = entries.get((row, level))
            if source is not None:
                size = source.numel()
                packed = planes[pos:pos + size].view(writers, -1)
                pos += size
                if not deposit:
                    _support(planes[support:support + size], source)
                    support += size
            for writer, tiles in enumerate(records):
                step = tiles[0 if deposit else 1][level]
                if source is not None:
                    view = (source[writer] if step == 1 else
                            packed[writer, :words * (width // step)].view(words, -1))
                for digit in range(0, width, step):
                    bits = dense if digit < routes.topology.widths[level] else empty
                    if source is not None:
                        bits = view[:, digit // step]
                    spans.append(Span(writer, row, level, "deposit" if deposit else "contract",
                                      digit, digit + step, bits))
    return tuple(spans)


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
    plan.spans = decode_plan(call.outputs["workspace"].cpu(), call.made, call.inputs["consumer"], call.tokens)
    return {"words": torch.stack([span.words for span in plan.spans])}


def _reference(plan):
    call = plan.call
    return {"words": projected_words(call.made, call.tokens, call.inputs["consumer"], plan.spans)}, {}


def _pair(name):
    entry = pair(name, _reference, ("words",))
    return replace(entry, prepare=lambda cell, params: Plan(entry.prepare(cell, params)), subject=_subject)


carry_backward_plan = _pair("carry_backward_plan")
carry_backward_plan_write = _pair("carry_backward_plan_write")
