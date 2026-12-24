# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Fused routing and value production for prefill and decode."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache

import torch
import torch.nn.functional as F

from fsla.ops._ext import device_index, extension
from fsla.ops.descriptor import Descriptor, descriptor
from fsla.ops.validation import BackwardNotImplemented, requires_backward
from fsla.routing import quant
from fsla.routing.composition import compose
from fsla.routing.factors import RouteFactors
from fsla.routing.masks import PREFILL, Masks, masks_and_density
from fsla.routing.producer import Routing
from fsla.routing.projection import ProducerWeights, RouterLayout, geometry
from fsla.routing.types import Tied, mask_rows

__all__ = ["Produced", "launch", "produce_decode", "produce_prefill", "producer_call_facts", "producer_descriptor"]


def _tile_tokens(data: torch.Tensor) -> int:
    """The capacity of the bundle's allocated routing tiles, shared by all of the layer's prefill operands."""
    return data.shape[2] * quant.TILE_TOKENS


def produce_prefill(
    x: torch.Tensor, routing: Routing, weights: ProducerWeights, *, whole_tiles: bool = False,
) -> tuple[RouteFactors, torch.Tensor, Masks, torch.Tensor]:
    """``x [B, T, hidden]`` -> ``(RouteFactors, v, Masks, density)``, the operands the prefill takes: the values RAW,
    ``v_proj``'s output as it is (bf16 ``[B, T, H_w, d_v]``; fp64 on the fp64 reference), the masks one a (head, level),
    token-packed (:data:`fsla.routing.masks.PREFILL`), and the density ``[1 + G, D]`` of those masks
    (:func:`fsla.routing.masks.density_of_masks`, after the solve; a (head, level) whose activation cannot make exact
    zeros is its logical over its aligned width): the fused kernel's one launch on CUDA with no gradient
    (:func:`launch`), the torch composition on CPU or for FP64. With ``whole_tiles`` the layer requests every plane through the
    last routing tile, with zero rows after the input tokens."""
    layout = _admitted(x, routing, weights)
    if _fused(x, weights):
        made = launch(x, routing, weights, whole_tiles=whole_tiles)
        return made.routes, made.values, made.masks, made.density
    routes, v, _read, _write = compose(x, routing, layout, weights)
    if whole_tiles:
        # The reference already has zero digit lines. Extend the remaining planes and pack the resulting masks.
        rest = _tile_tokens(routes.write[0].data) - x.shape[1]
        if rest:
            def extend(block):
                source = None if block.source is None else F.pad(block.source, (0, 0, 0, 0, 0, rest))
                return replace(block, scale=F.pad(block.scale, (0, rest)), source=source)

            routes = replace(routes, read=tuple(map(extend, routes.read)), write=tuple(map(extend, routes.write)))
            v = F.pad(v, (0, 0, 0, 0, 0, rest))
    masks, density = masks_and_density(routes)
    return routes, v, masks, density


def produce_decode(x: torch.Tensor, routing: Routing, weights: ProducerWeights) -> tuple[RouteFactors, torch.Tensor]:
    """``x [B, 1, hidden]`` -> ``(RouteFactors, v)``, the operands the decode step takes: the bundle and the values RAW,
    ``v_proj``'s output as it is (bf16 ``[B, 1, H_w, d_v]``; fp64 on the fp64 reference), no scale and no mask
    (docs/specs/precision/formats.md; the step ballots its own digits); the fused
    kernel's one launch on CUDA with no gradient (:func:`launch`), the torch composition on CPU or for FP64."""
    layout = _admitted(x, routing, weights)
    if _fused(x, weights):
        made = launch(x, routing, weights, decode=True)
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


def _fused(x: torch.Tensor, weights: ProducerWeights) -> bool:
    """CUDA inference uses the fused producer. CPU and FP64 use the torch composition."""
    if not x.is_cuda or x.dtype == torch.float64:
        return False
    if requires_backward(x, weights.route_W, weights.route_bias, weights.gain_bias, weights.v_W):
        raise BackwardNotImplemented("The fused CUDA producer has no reverse pass. Run under torch.no_grad().")
    return True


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
    """Every plane one launch writes: the bundle, the raw values, the masks and their density (``None`` of a decode
    call, which makes neither), and with ``lo`` the lo plane a level-side and the gains ``[B, H_w, gain_columns, T]`` the
    backward reads (``None`` without)."""

    routes: RouteFactors
    values: torch.Tensor
    masks: Masks | None
    density: torch.Tensor | None
    lo: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None
    gain: torch.Tensor | None


#: THE CALL'S MODE, a fact of its descriptor (docs/specs/kernels/producer.md#decode-mode): a prefill call, and a decode
#: call, one token a sequence with no mask and no density
PREFILL_MODE, DECODE_MODE = 0, 1


def producer_call_facts(widths: tuple[int, ...], read_terms: int, write_heads: int, hidden: int, d_v: int, tokens: int,
                        batch_terms: int, write: list[int], read: list[int], mode: int = PREFILL_MODE,
                        stamp: int = 0, residues: int = 0) -> dict[str, int]:
    """Validate the producer geometry and state the logical widths, solves and output choices
    for the planner. Absent levels have width zero. Only internal decode descriptors allow stamps."""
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
    if tokens < 1 or write_heads < 1 or batch_terms < 1:
        raise ValueError(f"the producer takes a token, a write head and a batch-head or more, got tokens {tokens}, "
                         f"write heads {write_heads}, batch terms {batch_terms}")
    if residues not in (0, 1):
        raise ValueError(f"the producer's residues must be 0 or 1, got {residues}")
    if mode == DECODE_MODE and residues:
        raise ValueError("a decode call of the producer writes no lo plane")
    if mode == DECODE_MODE and tokens != 1:
        raise ValueError(f"a decode call of the producer is one token a sequence, got {tokens}")
    codes = [*write, *read]
    facts = {"mode": mode, "residues": residues, "stamp": stamp, "levels": levels, "read_terms": read_terms,
             "write_heads": write_heads, "hidden": hidden, "d_v": d_v,
             "tokens": tokens, "batch_terms": batch_terms, "solve_softmax": int(0 in codes),
             "solve_entmax_15": int(1 in codes),
             "solve_entmax_2": int(2 in codes), "copy_tied": int(_TIED in read)}
    for level in range(_MAX_LEVELS):
        facts[f"width_{level + 1}"] = widths[level] if level < levels else 0
    return facts


@cache
def _produce_descriptor(device: int, call: tuple[tuple[str, int], ...]) -> Descriptor:
    return descriptor(kernel="produce", device=device, **dict(call))


def producer_descriptor(x: torch.Tensor, routing: Routing, weights: ProducerWeights, *, lo: bool = False,
                        decode: bool = False, stamp: int = 0) -> Descriptor:
    """Build the producer descriptor for this device and call. A training forward with ``lo=True``
    saves low-order residuals and gains. The cache key includes that choice, mode and stamp level."""
    layout = routing.layout()
    topology = layout.topology
    H_w, d_v = geometry(x, weights)
    B, T, hidden = x.shape
    read_terms = layout.read_terms
    write = [_code(a) for a in topology.write]
    read = [_code(entry) for term in layout.terms for entry in term]
    facts = producer_call_facts(tuple(topology.widths), read_terms, H_w, hidden, d_v, T, B * H_w * read_terms, write, read,
                                mode=DECODE_MODE if decode else PREFILL_MODE, stamp=stamp, residues=int(lo))
    return _produce_descriptor(device_index(x.device), tuple(sorted(facts.items())))


def launch(  #: reserved: ``lo`` is the training forward's variant, the oracle tier's until the backward reads it
    x: torch.Tensor, routing: Routing, weights: ProducerWeights, *, lo: bool = False, decode: bool = False,
    stamp: int = 0, whole_tiles: bool = False) -> Produced:
    """THE FUSED PRODUCER, one launch: ``x [B, T, hidden]`` and the weights in, every plane the call's bundle is a view of
    out, the lo plane and the gain with ``lo`` (the training forward's variant). A routing the kernel does not solve, or a
    shape outside its plan, is refused by name. The operands are handed as the kernel reads them: ``x`` and the weights in
    bf16, the two biases in fp32, each contiguous; a level's write plane and then its read plane of
    rows, scales and masks, a mask of no element where the level-side has none; the counts the density is made from, which
    the launch zeroes (docs/specs/kernels/producer/blackwell.md). A DECODE CALL (``decode``) is one token a sequence and
    makes the bundle and the values alone: its masks and its density are ``None``
    (docs/specs/kernels/producer.md#decode-mode). A prefill with ``whole_tiles`` uses the routing tiles' full
    capacity for every output plane while the input map covers only the original sequence."""
    if decode and whole_tiles:
        raise ValueError("only prefill can request whole output tiles")
    made = producer_descriptor(x, routing, weights, lo=lo, decode=decode, stamp=stamp)
    layout = routing.layout()
    topology = layout.topology
    B, input_tokens, _ = x.shape
    H_w, d_v = geometry(x, weights)
    G, D = layout.read_terms, topology.D
    aligned, device = topology.padded_widths, x.device
    codes = [_code(a) for a in topology.write] + [_code(entry) for term in layout.terms for entry in term]
    tied = tuple(tuple(type(entry) is Tied for entry in term) for term in layout.terms)

    def sides(make):
        """A level's write plane and then its read plane, level by level."""
        return [make(level, read) for level in range(D) for read in (False, True)]

    def rows_of(dtype):
        return sides(lambda level, read: torch.empty(
            quant.tile_shape(B, H_w * (G if read else 1), input_tokens, aligned[level], decode=decode),
            dtype=dtype, device=device))

    digits = rows_of(quant.ROWS.dtype)
    residues = rows_of(quant.ROWS.dtype) if lo else []
    T = _tile_tokens(digits[0]) if whole_tiles else input_tokens
    zeros, words = mask_rows(topology), -(-T // 32)

    def mask_of(level: int, read: bool) -> torch.Tensor:
        """The level's write mask, or its read terms' masks as one tensor; no element where none of them has one."""
        if decode:
            shape = (0,)
        elif read:
            held = layout.has_read_mask_storage(level)
            shape = (G, B, H_w, words, aligned[level]) if held else (0,)
        else:
            shape = (B, H_w, words, aligned[level]) if zeros[G][level] else (0,)
        return torch.empty(shape, dtype=torch.int32, device=device)

    scales = sides(lambda level, read: torch.empty((B, H_w * (G if read else 1), T), dtype=torch.float32, device=device))
    masks = sides(mask_of)
    values = torch.empty((B, T, H_w, d_v), dtype=torch.bfloat16, device=device)
    #: a count a projected row (the write's levels and each read term's untied ones), then the launch's join
    counted = 0 if decode else 1 + sum(code != _TIED for code in codes)
    density = torch.empty((0,) if decode else (1 + G, D), dtype=torch.uint8, device=device)
    counts = torch.empty(counted, dtype=torch.int64, device=device)
    gain = torch.empty((B, H_w, layout.gain_columns, T), dtype=torch.float32, device=device) if lo else None
    extension().produce(
        # Cast a non-contiguous tensor directly into the target layout. A strided BF16 cast followed
        # by a separate compacting copy would keep both allocations alive during the second copy.
        x.to(dtype=torch.bfloat16, memory_format=torch.contiguous_format).contiguous(),
        weights.route_W, weights.route_bias, weights.gain_bias,
        weights.v_W, digits, scales, masks, values, density, counts, residues, gain,
        list(topology.widths), codes, [-1 if column is None else column for column in layout.gain_offsets],
        list(made.words))

    def blocks(read: bool) -> tuple[quant.ScaledBlock, ...]:
        return tuple(quant.ScaledBlock(digits[2 * level + read], scales[2 * level + read], quant.ROWS, aligned[level])
                     for level in range(D))

    if decode:
        return Produced(RouteFactors(topology, blocks(True), blocks(False)), values, None, None, None, None)
    write_masks = tuple(masks[2 * level] if zeros[G][level] else None for level in range(D))
    read_masks = tuple(tuple(write_masks[level] if tied[g][level] else masks[2 * level + 1][g] if zeros[g][level] else None
                             for level in range(D)) for g in range(G))
    lo_planes = (tuple(residues[1::2]), tuple(residues[0::2])) if lo else None
    return Produced(RouteFactors(topology, blocks(True), blocks(False)), values, Masks(PREFILL, read_masks, write_masks),
                    density, lo_planes, gain)
