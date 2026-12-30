# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Fused routing and value production for prefill and decode."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import torch
import torch.nn.functional as F

from fsla.operands import quant
from fsla.operands.factors import RouteFactors
from fsla.operands.masks import PREFILL, Masks, aligned_words, density_of_masks, pack_tokens
from fsla.ops._ext import device_index, extension
from fsla.ops.descriptor import Descriptor, descriptor
from fsla.ops.validation import BackwardNotImplemented, requires_backward
from fsla.routing.composition import compose
from fsla.routing.producer import Routing
from fsla.routing.projection import ProducerWeights, RouterLayout, geometry
from fsla.routing.types import Tied

__all__ = [
    "Decoded", "Produced", "decode_descriptor", "launch_decode", "launch_prefill", "prefill_descriptor",
    "produce_decode", "produce_prefill",
]


def _tile_tokens(data: torch.Tensor) -> int:
    """The capacity of the bundle's allocated routing tiles, shared by all of the layer's prefill operands."""
    return data.shape[2]


def produce_prefill(
    x: torch.Tensor, routing: Routing, weights: ProducerWeights, *, whole_tiles: bool = False,
) -> tuple[RouteFactors, torch.Tensor, Masks, torch.Tensor]:
    """``x [B, T, hidden]`` -> ``(RouteFactors, v, Masks, density)``, the operands the prefill takes: the values RAW,
    ``v_proj``'s output as it is (bf16 ``[B, T, H_w, d_v]``; fp64 on the fp64 reference), the masks one a (head, level),
    token-packed (:data:`fsla.operands.masks.PREFILL`), and the density ``[B, H_w, 1 + G, D]`` of those masks
    (:func:`fsla.operands.masks.density_of_masks`, after the solve; a (head, level) whose activation cannot make exact
    zeros is its logical over its aligned width): one fused launch on BF16 CUDA inputs with no gradient
    (:func:`launch_prefill`), the torch composition on CPU or for FP64. For direct prefill, pass ``whole_tiles=True`` to extend
    every plane through the last 64-token tile with zero rows. Otherwise values and scales keep the input length."""
    layout = _admitted(x, routing, weights)
    if _fused(x):
        made = launch_prefill(x, routing, weights, whole_tiles=whole_tiles)
        return made.routes, made.values, made.masks, made.density
    support = {}
    routes, v, _read, _write = compose(x, routing, layout, weights, support=support)
    if whole_tiles:
        # The reference already has zero digit lines. Extend the remaining planes and pack the resulting masks.
        rest = _tile_tokens(routes.write[0].data) - x.shape[1]
        if rest:
            def extend(block):
                source = None if block.source is None else F.pad(block.source, (0, 0, 0, 0, 0, rest))
                return replace(block, scale=F.pad(block.scale, (0, rest)), source=source)

            routes = replace(routes, read=tuple(map(extend, routes.read)), write=tuple(map(extend, routes.write)))
            v = F.pad(v, (0, 0, 0, 0, 0, rest))

    def mask(side, level):
        if not layout.mask_rows[side - 1][level]:
            return None
        live = support[side, level]
        bits = live.reshape(routes.batch, routes.write_heads, x.shape[1], -1).transpose(1, 2)
        if routes.tokens > x.shape[1]:
            bits = F.pad(bits, (0, 0, 0, 0, 0, routes.tokens - x.shape[1]))
        return aligned_words(pack_tokens(bits), layout.topology.padded_widths[level])

    write = tuple(mask(0, i) for i in range(layout.D))
    read = tuple(tuple(write[i] if type(entry) is Tied else mask(g + 1, i)
                       for i, entry in enumerate(term)) for g, term in enumerate(layout.terms))
    masks = Masks(PREFILL, read, write)
    return routes, v, masks, density_of_masks(routes, masks)


def produce_decode(x: torch.Tensor, routing: Routing, weights: ProducerWeights) -> tuple[RouteFactors, torch.Tensor]:
    """``x [B, 1, hidden]`` -> ``(RouteFactors, v)``, the operands the decode step takes: the bundle and the values RAW,
    ``v_proj``'s output as it is (bf16 ``[B, 1, H_w, d_v]``; fp64 on the fp64 reference), no scale and no mask
    (docs/specs/precision/formats.md; the step ballots its own digits); the fused
    kernel's one launch on BF16 CUDA inputs with no gradient (:func:`launch_decode`), the torch composition on CPU
    or for FP64."""
    layout = _admitted(x, routing, weights)
    if _fused(x):
        made = launch_decode(x, routing, weights)
        return made.routes, made.values
    routes, v, _read, _write = compose(x, routing, layout, weights, decode=True)
    return routes, v


def _admitted(x: torch.Tensor, routing: Routing, weights: ProducerWeights) -> RouterLayout:
    """The call's layout, after the shapes are checked."""
    layout = routing.layout()
    heads, _ = geometry(x, weights)
    if tuple(weights.gain_bias.shape) != (heads, routing.gain_columns):
        raise ValueError(f"gain_bias must have shape {(heads, routing.gain_columns)}, got {tuple(weights.gain_bias.shape)}")
    return layout


def _fused(x: torch.Tensor) -> bool:
    """CUDA inference uses the fused producer. CPU and FP64 use the torch composition."""
    return x.is_cuda and x.dtype != torch.float64


def _require_forward(x: torch.Tensor, weights: ProducerWeights) -> None:
    if requires_backward(x, weights.route_W, weights.route_bias, weights.gain_bias, weights.v_W):
        raise BackwardNotImplemented("The fused CUDA producer has no reverse pass. Run under torch.no_grad().")


#: THE SOLVE'S CODES, a registry tag each -- the tag lowered to the kernel's solve, a dispatch: softmax, entmax 1.5, entmax 2;
#: a tied read entry -1. The registry's call facts name the solves by them (`producer_call_facts`)
_CODES = {("softmax", None): 0, ("entmax", 1.5): 1, ("entmax", 2.0): 2}
_TIED = -1
#: THE PLAN'S BOUND: levels at most (a mask slot's stride)
_MAX_LEVELS = 4


def _code(entry) -> int:
    """A routing entry's solve code, or a refusal naming it: the kernel solves softmax and entmax at 1.5 and 2."""
    if type(entry) is Tied:
        return _TIED
    tag = entry.tag
    code = _CODES.get((tag[0], None if tag[1] is None else float(tag[1])))
    if code is None:
        raise ValueError(f"the producer kernel solves softmax and entmax at alpha 1.5 and 2; the routing declares {entry!r}")
    return code


@dataclass(frozen=True)
class Produced:
    """Prefill outputs, including optional residuals, gains and ungained level-zero maxima."""

    routes: RouteFactors
    values: torch.Tensor
    masks: Masks
    density: torch.Tensor
    lo: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None
    gain: torch.Tensor | None
    maxima: torch.Tensor | None


@dataclass(frozen=True)
class Decoded:
    """Single-token operands for the dependent decode step."""

    routes: RouteFactors
    values: torch.Tensor


def producer_call_facts(widths: tuple[int, ...], read_terms: int, write_heads: int, hidden: int, d_v: int,
                        batch_terms: int, write: list[int], read: list[int]) -> dict[str, int]:
    """The projection geometry and solves common to both producers."""
    levels = len(widths)
    if not 1 <= levels <= _MAX_LEVELS:
        raise ValueError(f"the producer takes 1 to {_MAX_LEVELS} levels, got {levels}")
    for level, width in enumerate(widths):
        if not 1 <= width <= 256:
            raise ValueError(f"the producer's level {level + 1} is {width} wide: a level's logical width is 1 to 256")
    if not 1 <= read_terms <= 16:
        raise ValueError(f"the producer takes 1 to 16 read terms per write head, got {read_terms}")
    if hidden < 8 or hidden % 8:
        raise ValueError(f"the producer's hidden width is a multiple of 8 (a row's 16-byte stride), at least 8, got {hidden}")
    if d_v < 2 or d_v % 2 or d_v > 256:
        raise ValueError(f"the producer's value channels are even and at most 256, got {d_v}")
    if write_heads < 1 or batch_terms < 1:
        raise ValueError("the producer requires positive write heads and batch terms")
    codes = [*write, *read]
    facts = {"levels": levels, "read_terms": read_terms,
             "write_heads": write_heads, "hidden": hidden, "d_v": d_v,
             "batch_terms": batch_terms, "solve_softmax": int(0 in codes),
             "solve_entmax_15": int(1 in codes),
             "solve_entmax_2": int(2 in codes), "copy_tied": int(_TIED in read)}
    for level in range(_MAX_LEVELS):
        facts[f"width_{level + 1}"] = widths[level] if level < levels else 0
    return facts


def require_bf16_hidden(x: torch.Tensor) -> None:
    if x.dtype != torch.bfloat16:
        raise TypeError(f"FSLA inference requires torch.bfloat16 hidden states, got {x.dtype}")


def _facts(x: torch.Tensor, routing: Routing, weights: ProducerWeights) -> dict[str, int]:
    require_bf16_hidden(x)
    layout = routing.layout()
    H_w, d_v = geometry(x, weights)
    write = [_code(a) for a in layout.write]
    read = [_code(entry) for term in layout.terms for entry in term]
    return producer_call_facts(tuple(layout.topology.widths), layout.read_terms, H_w, x.shape[-1], d_v,
                               x.shape[0] * H_w * layout.read_terms, write, read)


@lru_cache
def _cached_produce_prefill(device: int, call: tuple[tuple[str, int], ...]) -> Descriptor:
    return descriptor(kernel="produce_prefill", device=device, **dict(call))


@lru_cache
def _cached_produce_decode(device: int, call: tuple[tuple[str, int], ...]) -> Descriptor:
    return descriptor(kernel="produce_decode", device=device, **dict(call))


def prefill_descriptor(x: torch.Tensor, routing: Routing, weights: ProducerWeights, *, lo: bool = False) -> Descriptor:
    facts = _facts(x, routing, weights)
    if x.shape[1] < 1:
        raise ValueError("the prefill producer requires at least one token")
    facts.update(tokens=x.shape[1], residues=int(lo))
    return _cached_produce_prefill(device_index(x.device), tuple(sorted(facts.items())))


def decode_descriptor(x: torch.Tensor, routing: Routing, weights: ProducerWeights, *, stamp: int = 0) -> Descriptor:
    facts = _facts(x, routing, weights)
    if x.shape[1] != 1:
        raise ValueError(f"a decode call of the producer is one token a sequence, got {x.shape[1]}")
    facts.update(stamp=stamp)
    return _cached_produce_decode(device_index(x.device), tuple(sorted(facts.items())))


def _bundle(layout: RouterLayout, digits: list[torch.Tensor], scales: list[torch.Tensor]) -> RouteFactors:
    topology = layout.topology

    def blocks(read: bool) -> tuple[quant.ScaledBlock, ...]:
        return tuple(quant.ScaledBlock(digits[2 * level + read], scales[2 * level + read], quant.ROWS, width)
                     for level, width in enumerate(topology.padded_widths))

    return RouteFactors(topology, blocks(True), blocks(False))


# BF16 tensor maps require a 16-byte effective base and byte strides below 2**40.
HIDDEN_ALIGNMENT = 16


def hidden_copy_bytes(strides: tuple[int, ...], address: int,
                      batch: int, tokens: int, hidden: int, *, decode: bool = False) -> int:
    """Bytes to prepare one hidden slice. Only the low address bits matter, including the slice offset."""
    sb, st, sd = strides
    size = 2 * batch * tokens * hidden
    if address % HIDDEN_ALIGNMENT or sd != 1 or (tokens > 1 and st != hidden):
        return size
    if batch > 1:
        pitch = 2 * sb
        if sb < tokens * hidden or pitch % HIDDEN_ALIGNMENT or pitch * (batch if decode else 1) >= 2 ** 40:
            return size
    return 0


def _inputs(x: torch.Tensor, weights: ProducerWeights, *, decode: bool = False) -> tuple:
    """Keep representable slices, otherwise pack directly into one aligned allocation."""
    if hidden_copy_bytes(x.stride(), x.data_ptr(), *x.shape, decode=decode):
        x = x.clone(memory_format=torch.contiguous_format)
    return x, weights.route_W, weights.route_bias, weights.gain_bias, weights.v_W


def _routing(layout: RouterLayout) -> tuple:
    codes = [_code(a) for a in layout.write] + [_code(entry) for term in layout.terms for entry in term]
    return list(layout.topology.widths), codes, [-1 if slot is None else slot for slot in layout.gain_offsets]


def launch_decode(x: torch.Tensor, routing: Routing, weights: ProducerWeights, *, stamp: int = 0) -> Decoded:
    """Write one compact token and raw values directly into the step's input buffers."""
    made = decode_descriptor(x, routing, weights, stamp=stamp)
    _require_forward(x, weights)
    layout = routing.layout()
    heads, channels = geometry(x, weights)
    batch, device = x.shape[0], x.device
    digits, scales = [], []
    for width in layout.topology.padded_widths:
        for planes in (heads, heads * layout.read_terms):
            shape = quant.tile_shape(batch, planes, 1, width, decode=True)
            digits.append(torch.empty(shape, dtype=quant.ROWS.dtype, device=device))
            scales.append(torch.empty((batch, planes, 1), dtype=torch.float32, device=device))
    values = torch.empty((batch, 1, heads, channels), dtype=torch.bfloat16, device=device)
    extension().produce_decode(*_inputs(x, weights, decode=True), digits, scales, values, *_routing(layout),
                               list(made.words))
    return Decoded(_bundle(layout, digits, scales), values)


def launch_prefill(
    x: torch.Tensor, routing: Routing, weights: ProducerWeights, *, lo: bool = False, whole_tiles: bool = False,
) -> Produced:
    """Write routing tiles, masks, density and values. Training can also save residuals, gains and maxima."""
    made = prefill_descriptor(x, routing, weights, lo=lo)
    _require_forward(x, weights)
    layout = routing.layout()
    topology = layout.topology
    B, input_tokens, _ = x.shape
    H_w, d_v = geometry(x, weights)
    G, D = layout.read_terms, topology.D
    aligned, device = topology.padded_widths, x.device
    widths, codes, slots = _routing(layout)
    tied = tuple(tuple(type(entry) is Tied for entry in term) for term in layout.terms)

    def sides(make):
        """A level's write plane and then its read plane, level by level."""
        return [make(level, read) for level in range(D) for read in (False, True)]

    def rows_of(dtype):
        return sides(lambda level, read: torch.empty(
            quant.tile_shape(B, H_w * (G if read else 1), input_tokens, aligned[level]),
            dtype=dtype, device=device))

    digits = rows_of(quant.ROWS.dtype)
    residues = rows_of(quant.ROWS.dtype) if lo else []
    T = _tile_tokens(digits[0]) if whole_tiles else input_tokens
    zeros, words = layout.mask_rows, -(-T // 32)

    def mask_of(level: int, read: bool) -> torch.Tensor:
        """The level's write mask, or its read terms' masks as one tensor; no element where none of them has one."""
        if read:
            held = layout.has_read_mask_storage(level)
            shape = (G, B, H_w, words, aligned[level]) if held else (0,)
        else:
            shape = (B, H_w, words, aligned[level]) if zeros[G][level] else (0,)
        return torch.empty(shape, dtype=torch.int32, device=device)

    scales = sides(lambda level, read: torch.empty((B, H_w * (G if read else 1), T), dtype=torch.float32, device=device))
    masks = sides(mask_of)
    values = torch.empty((B, T, H_w, d_v), dtype=torch.bfloat16, device=device)
    #: a count a projected row (the write's levels and each read term's untied ones), then the writer's join
    counted = 1 + sum(code != _TIED for code in codes)
    density = torch.empty((B, H_w, 1 + G, D), dtype=torch.uint8, device=device)
    counts = torch.empty((B, H_w, counted), dtype=torch.int64, device=device)
    gain = torch.empty((B, H_w, layout.gain_columns, T), dtype=torch.float32, device=device) if lo else None
    maxima = torch.empty((B, H_w, len(layout.maximum_sides), T), dtype=torch.float32, device=device) if lo else None
    extension().produce_prefill(*_inputs(x, weights), digits, scales, masks, values, density, counts, residues, gain,
                                 maxima, widths, codes, slots, list(made.words))

    write_masks = tuple(masks[2 * level] if zeros[G][level] else None for level in range(D))
    read_masks = tuple(tuple(write_masks[level] if tied[g][level] else masks[2 * level + 1][g] if zeros[g][level] else None
                             for level in range(D)) for g in range(G))
    lo_planes = (tuple(residues[1::2]), tuple(residues[0::2])) if lo else None
    return Produced(_bundle(layout, digits, scales), values, Masks(PREFILL, read_masks, write_masks),
                    density, lo_planes, gain, maxima)
