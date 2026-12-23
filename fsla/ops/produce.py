# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER: one call from a stretch of tokens to the bundle -- the routes and the values, in the internal format.

    routes, values, masks, density = produce_prefill(x, routing, weights)     # or produce_decode: (routes, raw v), no masks

The layer declares WHAT it routes (:class:`fsla.routing.producer.Routing`) and owns the weights; these two are the one
primitive per consumer that computes the bundle from them, and the masks beside it in the layout of that consumer
(:mod:`fsla.routing.masks`). The heads, the hidden width and the value width are read off the arguments, never declared twice.
It is the whole job -- the projection, every level's solve, the gains (folded into each term's first scale), the
quantization into unit-max tile-major rows and the raw bf16 values -- because every step reads the same declaration, and
it is one call so that one fused kernel stands behind it (docs/specs/interface/bundle.md): on CUDA with no gradient, the
producer kernel's one launch (:func:`launch`). The torch composition is the reference --
fp64, the host -- and, until the native backward has the kernel write the levels a gradient reads, the path a gradient
takes. The bundles it returns are the ones the ops take; a caller with its own levels builds them with
:meth:`RouteFactors.from_levels` (the same format utilities) and hands its bf16 values as they are.

TWO TOPOLOGIES (Blake 2026-12-03, docs/specs/state/format.md#two-topologies): the producer takes the declared, LOGICAL
topology (any level width from 1 to 256) and writes its data -- the rows, the masks -- in the ALIGNED one, each width the
next power of two at or above 16 (:meth:`~fsla.routing.types.Topology.padded`, the one shared function), a digit past the
logical width a zero byte and a mask bit 0. The bundle carries both (:class:`~fsla.routing.factors.RouteFactors`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache

import torch
import torch.nn.functional as F
from einops import rearrange

from fsla.engine.facts.operands import requires_backward
from fsla.ops._ext import device_index, extension
from fsla.ops.descriptor import Descriptor, call_facts, descriptor
from fsla.routing import quant
from fsla.routing.entmax.production import production_routing_levels
from fsla.routing.factors import RouteFactors
from fsla.routing.masks import PREFILL, Masks, aligned_words, density_of_masks, pack_tokens
from fsla.routing.producer import Routing
from fsla.routing.projection import RouterLayout, router_logits
from fsla.routing.side_gain import softplus_side_gain
from fsla.routing.types import Tied, mask_rows

__all__ = [
    "Produced",
    "ProducerWeights",
    "launch",
    "level_facts",
    "produce_decode",
    "produce_prefill",
    "producer_call_facts",
    "producer_descriptor",
    "projection_dtype",
    "route_logits",
]


@dataclass(frozen=True)
class ProducerWeights:
    """The tensors a producer call reads, as the call reads them, a slice a WRITE head: ``route_W [H_w, columns,
    hidden]`` in the projection's dtype (``projection_dtype``; its columns the routing's,
    :meth:`~fsla.routing.producer.Routing.columns`), ``route_bias [H_w, routing columns]`` or ``None`` (the routing
    columns' alone), ``gain_bias [H_w, gain columns]`` (the gain columns' one bias), and ``v_W [H_w * d_v, hidden]`` (a
    linear's weight) in bf16. Both weights are a linear's own layout, hidden contiguous: the axis the kernel reads them
    along."""

    route_W: torch.Tensor
    route_bias: torch.Tensor | None
    gain_bias: torch.Tensor
    v_W: torch.Tensor


def projection_dtype(x: torch.Tensor) -> torch.dtype:
    """The routing projection's arithmetic: fp64 in, fp64 out (the oracle-equivalence gate runs there); on CUDA bf16
    operands with fp32 accumulate, the tensor-core class; fp32 on the host, which has no tensor cores to reach."""
    if x.dtype == torch.float64:
        return torch.float64
    return torch.bfloat16 if x.is_cuda else torch.float32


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
    (:func:`launch`), the composition's otherwise. With ``whole_tiles`` the layer requests every plane through the
    last routing tile, with zero rows after the input tokens."""
    layout = _admitted(x, routing, weights)
    if _fused(x, weights):
        made = launch(x, routing, weights, whole_tiles=whole_tiles)
        return made.routes, made.values, made.masks, made.density
    routes, v, _read, _write, support = _composition(x, routing, layout, weights)
    if whole_tiles:
        # The reference already has zero digit lines. Extend the remaining planes and pack the resulting masks.
        rest = _tile_tokens(routes.write[0].data) - x.shape[1]
        if rest:
            def extend(block):
                source = None if block.source is None else F.pad(block.source, (0, 0, 0, 0, 0, rest))
                return replace(block, scale=F.pad(block.scale, (0, rest)), source=source)

            routes = replace(routes, read=tuple(map(extend, routes.read)), write=tuple(map(extend, routes.write)))
            v = F.pad(v, (0, 0, 0, 0, 0, rest))
            support = None
    masks = _masks(layout, routes, support, B=x.shape[0], H_w=routes.write_heads)
    return routes, v, masks, density_of_masks(routes, masks)


def produce_decode(x: torch.Tensor, routing: Routing, weights: ProducerWeights) -> tuple[RouteFactors, torch.Tensor]:
    """``x [B, 1, hidden]`` -> ``(RouteFactors, v)``, the operands the decode step takes: the bundle and the values RAW,
    ``v_proj``'s output as it is (bf16 ``[B, 1, H_w, d_v]``; fp64 on the fp64 reference), no scale and no mask
    (docs/specs/precision/formats.md; the step ballots its own digits); the fused
    kernel's one launch on CUDA with no gradient (:func:`launch`), the composition's otherwise."""
    layout = _admitted(x, routing, weights)
    if _fused(x, weights):
        made = launch(x, routing, weights, decode=True)
        return made.routes, made.values
    routes, v, _read, _write, _support = _composition(x, routing, layout, weights)
    return routes, v


def _admitted(x: torch.Tensor, routing: Routing, weights: ProducerWeights) -> RouterLayout:
    """The call's layout, after the shapes are checked."""
    layout = routing.layout()
    heads, _ = _geometry(x, weights)
    if tuple(weights.gain_bias.shape) != (heads, routing.gain_columns):
        raise ValueError(f"gain_bias must have shape {(heads, routing.gain_columns)}, got {tuple(weights.gain_bias.shape)}")
    return layout


def _fused(x: torch.Tensor, weights: ProducerWeights) -> bool:
    """Whether the call is the fused kernel's: CUDA, not the fp64 reference, and no gradient to carry (a gradient takes the
    composition until the backward kernels land, docs/specs/precision/lo-plane.md)."""
    operands = (x, weights.route_W, weights.route_bias, weights.gain_bias, weights.v_W)
    return x.is_cuda and x.dtype != torch.float64 and not requires_backward(*(t for t in operands if t is not None))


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


#: THE PRODUCER'S PROFILES, each a registry of ``hardware/kernels/``: the forward (no lo plane) and the backward profile
#: (the training forward, which writes the lo plane and the gain a gradient reads)
FORWARD, BACKWARD = "produce", "produce_backward"
#: THE CALL'S MODE, a fact of its descriptor (docs/specs/kernels/producer.md#decode-mode): a prefill call, and a decode
#: call, one token a sequence with no mask and no density
PREFILL_MODE, DECODE_MODE = 0, 1


def producer_call_facts(widths: tuple[int, ...], read_terms: int, write_heads: int, hidden: int, d_v: int, tokens: int,
                        batch_terms: int, write: list[int], read: list[int], mode: int = PREFILL_MODE,
                        stamp: int = 0) -> dict[str, int]:
    """THE PRODUCER'S CALL FACTS (the schema of ``hardware/kernels/produce``) from the call's run-time context: the levels,
    each level's LOGICAL width (1 to 256, any width; 0 beyond the depth), the read terms per write head, the write heads, the
    hidden width, the value width, the tokens, the batch-heads, the solves the routing's codes use, the call's mode and its
    stamp level (docs/specs/measurement/stamps.md: none but in a measurement's stamped session). A
    context no descriptor of the producer allows is refused here, by name (the planner refuses the rest against the
    registry's contract)."""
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
    if mode == DECODE_MODE and tokens != 1:
        raise ValueError(f"a decode call of the producer is one token a sequence, got {tokens}")
    codes = [*write, *read]
    facts = {"mode": mode, "stamp": stamp, "levels": levels, "read_terms": read_terms, "write_heads": write_heads,
             "hidden": hidden, "d_v": d_v,
             "tokens": tokens, "batch_terms": batch_terms, "solve_softmax": int(0 in codes),
             "solve_entmax_15": int(1 in codes),
             "solve_entmax_2": int(2 in codes), "copy_tied": int(_TIED in read)}
    for level in range(_MAX_LEVELS):
        facts[f"width_{level + 1}"] = widths[level] if level < levels else 0
    return facts


@cache
def _produce_descriptor(profile: str, device: int, call: tuple[tuple[str, int], ...]) -> Descriptor:
    return descriptor(kernel=profile, device=device, **dict(call))


def producer_descriptor(  #: reserved: ``lo`` is the backward profile, the oracle tier's until the backward reads it
        x: torch.Tensor, routing: Routing, weights: ProducerWeights, *, lo: bool = False,
        decode: bool = False, stamp: int = 0) -> Descriptor:
    """THE CALL'S DESCRIPTOR: the forward's (``produce``), or the backward profile's (``produce_backward``) with ``lo``, the
    training forward whose gradient is on, built from the call's run-time context (the logical level widths, ``G``, ``H_w``,
    the hidden width, ``d_v``, the tokens, the batch-heads, the routing's solves and the call's mode, ``decode`` a decode
    call's) and refused, by name, when no descriptor of that profile allows it. Memoized by the call and the device."""
    if lo and decode:
        raise ValueError("a decode call of the producer writes no lo plane")
    layout = routing.layout()
    topology = layout.topology
    H_w, d_v = _geometry(x, weights)
    B, T, hidden = x.shape
    read_terms = layout.read_terms
    write = [_code(a) for a in topology.write]
    read = [_code(entry) for term in layout.terms for entry in term]
    facts = producer_call_facts(tuple(topology.widths), read_terms, H_w, hidden, d_v, T, B * H_w * read_terms, write, read,
                                DECODE_MODE if decode else PREFILL_MODE, stamp)
    return _produce_descriptor(BACKWARD if lo else FORWARD, device_index(x.device), tuple(sorted(facts.items())))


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
    H_w, d_v = _geometry(x, weights)
    G, D = layout.read_terms, topology.D
    aligned, device = topology.padded_widths, x.device
    codes = [_code(a) for a in topology.write] + [_code(entry) for term in layout.terms for entry in term]
    tied = tuple(tuple(type(entry) is Tied for entry in term) for term in layout.terms)

    def sides(make):
        """A level's write plane and then its read plane, level by level."""
        return [make(level, read) for level in range(D) for read in (False, True)]

    def rows_of(dtype):
        return sides(lambda level, read: torch.empty(
            quant.tile_shape(B, H_w * (G if read else 1), input_tokens, aligned[level]), dtype=dtype, device=device))

    digits = rows_of(quant.ROWS.dtype)
    residues = rows_of(quant.ROWS.dtype) if lo else []
    T = _tile_tokens(digits[0]) if whole_tiles else input_tokens
    zeros, words = mask_rows(topology), -(-T // 32)

    def mask_of(level: int, read: bool) -> torch.Tensor:
        """The level's write mask, or its read terms' masks as one tensor; no element where none of them has one."""
        if decode:
            shape = (0,)
        elif read:
            held = any(zeros[g][level] and not tied[g][level] for g in range(G))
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
    bias = weights.route_bias
    extension().produce(
        x.to(torch.bfloat16).contiguous(), weights.route_W.to(torch.bfloat16).contiguous(),
        None if bias is None else bias.to(torch.float32).contiguous(), weights.gain_bias.to(torch.float32).contiguous(),
        weights.v_W.to(torch.bfloat16).contiguous(), digits, scales, masks, values, density, counts, residues, gain,
        list(topology.widths), codes, [-1 if column is None else column for column in layout.gain_offsets],
        list(made.words), made.kernel)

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


def _geometry(x: torch.Tensor, weights: ProducerWeights) -> tuple[int, int]:
    """``(write heads, d_v)`` as the arguments state them: the write heads are ``route_W``'s leading extent, ``hidden`` is
    ``x``'s last (and ``route_W``'s middle), ``d_v`` is ``v_W``'s rows over the heads. A shape that does not state them is
    refused naming the shapes."""
    route_W, v_W = weights.route_W, weights.v_W
    if route_W.ndim != 3:
        raise ValueError(f"route_W must be [H, columns, hidden], got {tuple(route_W.shape)}")
    num_heads, hidden = route_W.shape[0], route_W.shape[2]
    if x.ndim != 3 or x.shape[-1] != hidden or hidden < 1:
        raise ValueError(
            f"x must be [B, T, hidden] with hidden = route_W's {hidden} (route_W {tuple(route_W.shape)}), got {tuple(x.shape)}"
        )
    if v_W.ndim != 2 or num_heads < 1 or v_W.shape[0] < num_heads or v_W.shape[0] % num_heads:
        raise ValueError(f"v_W must be [H * d_v, hidden] with H = route_W's {num_heads}, so a whole d_v of at least 1 a head; "
                         f"got v_W {tuple(v_W.shape)} against route_W {tuple(route_W.shape)}")
    return num_heads, v_W.shape[0] // num_heads


def _composition(x: torch.Tensor, routing: Routing, layout: RouterLayout, weights: ProducerWeights):
    """The producer in torch: the fp64 and host reference, and the path a gradient takes. ``(routes, v, read levels, write
    levels, support)``: the bundle, the raw values ``[B, T, H_w, d_v]``, the public levels and the solve's support words."""
    B, T, _ = x.shape
    H_w, d_v = _geometry(x, weights)
    logits, gain_logits = route_logits(x, routing, weights)
    read_bh, write_bh, support = production_routing_levels(logits, layout)

    read_levels = _public(read_bh, B=B, H=H_w * layout.read_terms)
    write_levels = _public(write_bh, B=B, H=H_w)
    routes = RouteFactors.from_levels(routing.topology, read_levels, write_levels)
    if gain_logits is not None:
        gains = softplus_side_gain(gain_logits, weights.gain_bias.to(gain_logits.dtype))
        write_column, *read_columns = layout.gain_offsets
        if write_column is not None:
            write, write_levels = _fold_gain(routes.write, write_levels, gains[..., write_column])
            routes = replace(routes, write=write)
        if any(col is not None for col in read_columns):
            one = gains.new_ones(B, T, H_w)
            factors = torch.stack([one if col is None else gains[..., col] for col in read_columns], dim=-1)
            read, read_levels = _fold_gain(routes.read, read_levels, factors.flatten(2))
            routes = replace(routes, read=read)

    #: `v` FLOWS bf16 into the format (docs/specs/interface/layer.md); the fp64 reference computes it in fp64
    v_dtype = torch.float64 if x.dtype == torch.float64 else torch.bfloat16
    v = F.linear(x.to(v_dtype), weights.v_W.to(v_dtype))
    return routes, rearrange(v, "b l (h d) -> b l h d", d=d_v), read_levels, write_levels, support


def route_logits(x: torch.Tensor, routing: Routing, weights: ProducerWeights):
    """The projection step alone: ``(logits, gain_logits)`` as the solve reads them
    (:func:`fsla.routing.projection.router_logits`).

    TOKEN-MAJOR ``[B, T, H_w, W]`` on the bf16 (CUDA) path -- the GEMM's own output order, so the head axis is free
    (docs/specs/kernels/entmax.md); the fp64 and host paths read the flat plane. Named so a gate that
    needs the logits the producer computes reads this step rather than reconstructing it.
    """
    dtype = projection_dtype(x)
    return router_logits(
        x, weights.route_W, routing.layout(), route_bias=weights.route_bias, projection_dtype=dtype,
        token_major=dtype is torch.bfloat16)


def _fold_gain(blocks, levels, gain):
    """Scale level zero after digit selection. Preserve the weighted floating source for the straight-through gradient."""
    first = blocks[0]
    weighted = levels[0] * gain.unsqueeze(-1)
    source = F.pad(weighted, (0, first.width - weighted.shape[-1])) if weighted.requires_grad else None
    scale = (first.scale * gain.detach().transpose(1, 2)).float().contiguous()
    block = replace(first, scale=scale, source=source)
    return (block, *blocks[1:]), (weighted, *levels[1:])


def _public(levels: tuple[torch.Tensor, ...], *, B: int, H: int) -> tuple[torch.Tensor, ...]:
    """Each level from the solve's ``[BH, T, width]`` to the public ``[B, T, H, width]`` (a permute of it)."""
    return tuple(level.reshape(B, H, -1, level.shape[-1]).permute(0, 2, 1, 3) for level in levels)


def _masks(layout: RouterLayout, routes: RouteFactors, support, *, B: int, H_w: int) -> Masks:
    """THE PREFILL'S MASKS the producer emits, one a (head, level), token-packed: a bit where the STORED u8 digit is nonzero
    (a mask bit says the digit is nonzero; a tiny level that rounds to digit 0 has no bit). A (head, level) the CUDA solve
    wrote support words for takes them as the kernel wrote them (:func:`_solve_words`); the host composition packs the
    bundle's digits. A (head, level) whose declared activation cannot make exact zeros gets no mask (``None``: dense), and a
    tied read term takes the write side's own tensor. The words are at the ALIGNED widths, zero past the logical ones."""
    read_levels = tuple(block.rows() for block in routes.read)
    write_levels = tuple(block.rows() for block in routes.write)
    rows, read_terms = mask_rows(layout.topology), layout.read_terms
    aligned = routes.aligned_topology.widths

    def made(row: int, level: int, digits: torch.Tensor) -> torch.Tensor | None:
        if not rows[row][level]:
            return None
        words = None if support is None else _solve_words(layout, level, row, support, B=B, H_w=H_w)
        return aligned_words(pack_tokens(digits != 0) if words is None else words, aligned[level])

    write = tuple(made(read_terms, level, digits) for level, digits in enumerate(write_levels))
    read = tuple(tuple(write[level] if type(layout.terms[g][level]) is Tied
                       else made(g, level, digits[:, :, g::read_terms]) for level, digits in enumerate(read_levels))
                 for g in range(read_terms))
    return Masks(PREFILL, read, write)


def _solve_words(layout: RouterLayout, index: int, row: int, support, *, B: int, H_w: int) -> torch.Tensor | None:
    """The CUDA solve's own support words of row ``row``'s level ``index`` (read term ``row`` below ``G``, the write side
    at ``G``) as ``[B, H_w, ceil(T / 32), width]``, or ``None`` where no solve wrote words for it. The write side's are a
    free view of its plane, whose stream axis is ``B * H_w``; an untied read term's its heads of the read plane, whose
    stream axis is ``B * H_w * G`` with ``G`` inner (term plane ``w * G + g``)."""
    write_support, read_support = support
    width, read_terms = layout.widths[index], layout.read_terms

    def words(plane: torch.Tensor, heads: int, offset: int) -> torch.Tensor:
        return plane.view(B, heads, plane.shape[1], -1)[..., offset:offset + width]

    if row == read_terms:
        offset = layout.write_support_offsets[index]
        return None if offset < 0 else words(write_support, H_w, offset)
    offset = layout.read_support_offsets[index]
    if offset < 0:
        return None
    return words(read_support, H_w * read_terms, offset)[:, row::read_terms].contiguous()


def level_facts(kernel: str, topology, widths: tuple[int, ...]) -> dict[str, int]:
    """The facts a call of ``kernel`` states per level: each width of the ALIGNED topology as its log2 (a power of two from
    16 to 256: the kernels read no other, docs/specs/state/format.md#two-topologies) and ``levels``; a level beyond the
    call's depth is 0. The kernel's own call facts
    name how many levels its contract holds. No fact states a side's walk or density: the prefill's densities are the
    call's own input, and decode ballots its own digits."""
    for level, width in enumerate(widths):
        if width < 1 or width & (width - 1):
            raise ValueError(
                f"level {level + 1}'s width is {width}: a level's width is a power of two (the contract states it as "
                f"width_bits_{level + 1}, its log2)"
            )
    depth = sum(name.startswith("width_bits_") for name in call_facts(kernel))
    facts = {"levels": len(widths)}
    for level in range(depth):
        facts[f"width_bits_{level + 1}"] = widths[level].bit_length() - 1 if level < len(widths) else 0
    return facts


def order_facts(kernel: str, order: tuple[int, ...]) -> dict[str, int]:
    """The state's level order as a call's facts (docs/specs/state/format.md): ``stored_level_k`` the declared
    level (from 1) the state stores at position ``k`` from the outermost, 0 beyond the call's depth -- the runtime field
    a kernel addresses the state's pages through."""
    depth = sum(name.startswith("stored_level_") for name in call_facts(kernel))
    return {f"stored_level_{k + 1}": order[k] + 1 if k < len(order) else 0 for k in range(depth)}


@cache
def _decode_descriptor(topology, d_v: int, read_terms: int, order: tuple[int, ...],
                       batch_heads: int, device: int, stamp: int = 0) -> Descriptor:
    return descriptor(kernel="decode", device=device, stamp=stamp, d_v=d_v, read_terms=read_terms, batch_heads=batch_heads,
                      **level_facts("decode", topology, tuple(topology.widths)), **order_facts("decode", order))


@cache
def _prefill_descriptor(topology, d_v: int, decay: bool, tokens: int, batch_terms: int, stateful: bool, order,
                        device: int, stamp: int, serving: str = "") -> Descriptor:
    return descriptor(
        kernel="prefill",
        device=device,
        serving=serving,
        d_v=d_v,
        decay=int(decay),
        tokens=tokens,
        batch_terms=batch_terms,
        stateful=int(stateful),
        #: the stamp level of the call's kernels: none on every call but a measurement's (docs/specs/measurement/stamps.md)
        stamp=stamp,
        **level_facts("prefill", topology, tuple(topology.widths)),
        **order_facts("prefill", order),
    )
