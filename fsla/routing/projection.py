"""THE ROUTING PROJECTION: the packed router layout of a topology, and the one GEMM that projects it.

``route_W`` is ``[H_w, columns, hidden]`` (a linear's own layout, hidden contiguous), one slice a WRITE head: its write levels'
columns first, in level order, then each of its ``G`` read terms' untied levels' columns (term 0's levels in order, then term
1's, ...), then enabled gain columns in write and read-term order.
A tied read entry has no columns: that term's level is the write side's rows. Every column is
consumed, so the projection is ONE GEMM over the whole parameter and a side's logits are column spans of its output, never a
gather.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import torch

from fsla.routing.types import ReadEntry, RoutingActivation, Tied, activation_properties
from fsla.topology import Topology

__all__ = ["ProducerWeights", "RouterLayout", "geometry", "projection_dtype", "router_logits"]


def _offsets(widths) -> tuple[int, ...]:
    offsets = [0]
    for width in widths:
        offsets.append(offsets[-1] + width)
    return tuple(offsets)


@dataclass(frozen=True)
class RouterLayout:
    """The packed layout of ``topology``, read by its ``G`` read terms per write head: the projection's columns, a side's
    level offsets in its solve plane, and the solve's support-word columns. Every number is derived from it."""

    topology: Topology
    write: tuple[RoutingActivation, ...]
    terms: tuple[tuple[ReadEntry, ...], ...]
    gain_terms: tuple[int, ...] = ()

    @property
    def gain_columns(self) -> int:
        """The trailing projection width. Term zero is write, term g + 1 is read g."""
        return len(self.gain_terms)

    @cached_property
    def gain_offsets(self) -> tuple[int | None, ...]:
        """Relative columns of the write gain and each read gain. Disabled gains have no column."""
        columns = {term: offset for offset, term in enumerate(self.gain_terms)}
        return tuple(columns.get(i) for i in range(1 + self.read_terms))

    @cached_property
    def maximum_sides(self) -> tuple[int, ...]:
        """Level-zero solves with no ungained scale, in projection order (write 0, read g + 1)."""
        tied = self.tied_terms(0)
        write = (0,) if 0 in self.gain_terms and all(g + 1 in self.gain_terms for g in tied) else ()
        return write + tuple(g + 1 for g in range(self.read_terms) if g not in tied and g + 1 in self.gain_terms)

    @property
    def read_terms(self) -> int:
        return len(self.terms)

    def read_activation(self, g: int, level: int):
        entry = self.terms[g][level]
        return self.write[level] if type(entry) is Tied else entry

    @cached_property
    def mask_rows(self) -> tuple[tuple[bool, ...], ...]:
        """Producer mask presence in density order, with write last."""
        rows = [tuple(activation_properties(self.read_activation(g, i)).exact_zeros for i in range(self.D))
                for g in range(self.read_terms)]
        return (*rows, tuple(activation_properties(a).exact_zeros for a in self.write))

    def can_zero(self, side: str, level: int) -> bool:
        if side == "write":
            return self.mask_rows[-1][level]
        if side == "read":
            return any(row[level] for row in self.mask_rows[:-1])
        raise ValueError(f"side must be 'read' or 'write', got {side!r}")

    @cached_property
    def preferred_order(self) -> tuple[int, ...]:
        """Sparse levels outermost, retaining declaration order for ties."""
        return tuple(sorted(range(self.D), key=lambda i: sum(not row[i] for row in self.mask_rows)))

    @property
    def D(self) -> int:
        return self.topology.D

    @property
    def widths(self) -> tuple[int, ...]:
        return self.topology.widths

    @cached_property
    def level_offsets(self) -> tuple[int, ...]:
        """``D + 1`` cumulative offsets of a side's levels laid end to end: the write region of ``route_W`` and the
        columns of each side's solve plane."""
        return _offsets(self.widths)

    @property
    def side_width(self) -> int:
        """Columns of one side's packed levels: the write region's, and a read term's solve plane."""
        return self.level_offsets[-1]

    @cached_property
    def _read_starts(self) -> dict[tuple[int, int], int]:
        starts, column = {}, self.side_width
        for g, entries in enumerate(self.terms):
            for level, entry in enumerate(entries):
                if type(entry) is not Tied:
                    starts[(g, level)] = column
                    column += self.widths[level]
        return starts

    @cached_property
    def packed_router_width(self) -> int:
        """``route_W``'s routing columns a write head: the write region and every untied read entry's span."""
        return self.side_width + sum(self.widths[level] for _, level in self._read_starts)

    def write_columns(self, level: int) -> slice:
        """The column span of write level ``level`` in ``route_W`` and in the projection's output."""
        return slice(self.level_offsets[level], self.level_offsets[level + 1])

    def read_columns(self, g: int, level: int) -> slice | None:
        """The column span of read term ``g``'s level ``level``, ``None`` where the entry is tied."""
        start = self._read_starts.get((g, level))
        return None if start is None else slice(start, start + self.widths[level])

    def tied_terms(self, level: int) -> tuple[int, ...]:
        """The read terms whose entry on ``level`` is tied: their rows there are the write side's."""
        return tuple(g for g, entries in enumerate(self.terms) if type(entries[level]) is Tied)

    def has_read_mask_storage(self, level: int) -> bool:
        """An untied sparse term allocates masks for every read term at this level."""
        return any(type(term[level]) is not Tied and self.mask_rows[g][level] for g, term in enumerate(self.terms))


def router_logits(
    h: torch.Tensor,
    route_W: torch.Tensor,
    layout: RouterLayout,
    *,
    route_bias: torch.Tensor | None = None,
    projection_dtype: torch.dtype,
    token_major: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(logits, gain_logits)``: the routing columns of ``h @ route_W`` in ``projection_dtype``, biased by
    ``route_bias [H_w, packed_router_width]`` where given, and the gain's columns unbiased: ONE BIAS A COLUMN, the gain's
    one bias the producer's ``gain_bias``, added where the gain is formed.

    ``logits`` is ``[B * H_w, T, layout.packed_router_width]`` (stream ``b * H_w + w``), or with ``token_major`` the
    same numbers as ``[B, T, H_w, packed_router_width]`` WITHOUT the transpose flattening ``(B, H_w)`` needs: the
    sgemm's own output is already that layout, so the flat form costs a pass over the plane that it is the only reason
    for; the solve reads either through its stride tuple. A level's logits are a column span of it
    (:meth:`RouterLayout.write_columns`, :meth:`RouterLayout.read_columns`). BIT-IDENTICAL in either layout: a column
    of the output is a dot product over the full hidden dim, independent of where it is written -- gated by
    ``test_the_two_projection_layouts_are_one_gemm_and_agree_at_the_bit``.

    ``gain_logits`` is ``None`` when ``gain_columns`` is 0 and ``[B, T, H_w, gain_columns]`` otherwise: the gain rides
    the same GEMM as its trailing columns, so it never becomes a launch that would not have happened anyway.
    """
    if type(layout) is not RouterLayout:
        raise TypeError(f"layout must be a RouterLayout, got {type(layout).__name__}")
    gain_columns = layout.gain_columns
    if not isinstance(route_W, torch.Tensor) or route_W.ndim != 3:
        raise ValueError(f"route_W must be [H_w, columns, hidden_size], got {getattr(route_W, 'shape', route_W)!r}")
    routed = layout.packed_router_width
    heads = route_W.shape[0]
    if heads < 1 or route_W.shape[1] != routed + gain_columns:
        raise ValueError(f"route_W must be [H_w >= 1, {routed} routing + {gain_columns} gain columns, hidden_size], "
                         f"got {tuple(route_W.shape)}")
    if route_bias is not None and tuple(route_bias.shape) != (heads, routed):
        raise ValueError(f"route_bias must have shape {(heads, routed)} (the routing columns), got {tuple(route_bias.shape)}")
    if not isinstance(h, torch.Tensor) or h.ndim not in (3, 4) or h.shape[-1] != route_W.shape[2]:
        raise ValueError(f"h must be [B, T, hidden] or [B, T, H_w, hidden] with hidden = route_W's {route_W.shape[2]}, "
                         f"got {getattr(h, 'shape', None)}")
    if h.ndim == 4 and h.shape[2] != heads:
        raise ValueError(f"h's rank-4 head count must match route_W's {heads} write heads, got {h.shape[2]}")

    #: `blhc` is the sgemm's OWN output order, so the einsum returns a view of it and the head axis costs nothing;
    #: `bhlc` is that plus a full-plane transpose, which exists only to let `(B, H_w)` flatten into one stream axis.
    order = "blhc" if token_major else "bhlc"
    equation = f"bld,hcd->{order}" if h.ndim == 3 else f"blhd,hcd->{order}"
    out = torch.einsum(equation, h.to(projection_dtype), route_W.to(projection_dtype))
    gain = None
    if gain_columns:
        gain = out[..., routed:]
        if not token_major:
            gain = gain.permute(0, 2, 1, 3)
    logits = out[..., :routed]
    if route_bias is not None:
        bias = route_bias.to(projection_dtype)
        logits = logits + (bias[None, None, :, :] if token_major else bias[None, :, None, :])
    if token_major:
        return logits, gain
    return logits.reshape(h.shape[0] * heads, h.shape[1], routed), gain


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


def geometry(x: torch.Tensor, weights: ProducerWeights) -> tuple[int, int]:
    """``(write heads, d_v)`` as the arguments state them: the write heads are ``route_W``'s leading extent, ``hidden`` is
    ``x``'s last (and ``route_W``'s last), ``d_v`` is ``v_W``'s rows over the heads. A shape that does not state them is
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
