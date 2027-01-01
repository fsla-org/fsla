# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE FP64 RECURRENCE IN CHUNKS, for a device: `fsla.oracle.naive.naive_fsla`'s recurrence with no tokens-by-slots
tensor over the
whole call. Tokens go through in chunks of ``chunk``; a chunk's reads are the state at its start (``[B, H_w, N, d_v + 1]``)
plus its own causal pairs (a ``[chunk, chunk]`` score a head), its writes fold into the state once, so memory is a chunk's
leaf products and the state, whatever the call's length. The numbers are `naive_fsla`'s up to fp64 reassociation
(`tests/oracle/test_chunked_recurrence.py` holds them to it); this form also returns the denominator BEFORE the epsilon.

Symbols: ``B`` sequences, ``T`` tokens, ``H_w`` write heads, ``G`` read terms a head, ``N`` leaves, ``d_v`` the value
width. Read levels
are ``[B, T, H_w G, width_l]`` (plane ``w G + g``), write levels ``[B, T, H_w, width_l]``, both nonnegative; no decay.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch

from fsla.ops.constants import READOUT_EPS

#: tokens a chunk holds: a chunk's leaf products are ``B * chunk * H_w * (G + 1) * N`` fp64
CHUNK = 64


class Recurrence(NamedTuple):
    """What the recurrence yields: ``num`` ``[B, T, H_w, d_v]``, ``mass`` ``[B, T, H_w]`` (the readout's denominator before the
    epsilon, the ones column) and ``state`` ``[B, H_w, N, d_v + 1]`` after the last token."""

    num: torch.Tensor
    mass: torch.Tensor
    state: torch.Tensor

    def y(self, eps: float = READOUT_EPS) -> torch.Tensor:
        """The normalized readout ``num / (mass + eps)``."""
        return self.num / (self.mass.unsqueeze(-1) + eps)


def leaf_products(levels: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Per-level ``[..., width_l]`` tensors to the leaf products ``[..., N]``, level 0 the most significant digit."""
    out = levels[0]
    for level in levels[1:]:
        out = (out.unsqueeze(-1) * level.unsqueeze(-2)).flatten(-2)
    return out


def recurrence(v, read_levels, write_levels, widths, *, entry=None, chunk: int = CHUNK) -> Recurrence:
    """The gated-free recurrence of ``naive_fsla`` over ``v`` ``[B, T, H_w, d_v]`` in fp64, in chunks, from ``entry``
    (``[B, H_w, N, d_v + 1]``, zeros where none)."""
    v = v.double()
    B, T, H_w, d_v = v.shape
    N = math.prod(widths)
    G = read_levels[0].shape[2] // H_w
    device = v.device
    state = torch.zeros(B, H_w, N, d_v + 1, dtype=torch.float64, device=device) if entry is None else entry.double().clone()
    num = torch.empty(B, T, H_w, d_v, dtype=torch.float64, device=device)
    mass = torch.empty(B, T, H_w, dtype=torch.float64, device=device)
    for start in range(0, T, chunk):
        end = min(start + chunk, T)
        c = end - start
        read = tuple(level[:, start:end].double().unflatten(2, (H_w, G)) for level in read_levels)
        R = leaf_products(read).sum(dim=3)
        W = leaf_products(tuple(level[:, start:end].double() for level in write_levels))
        vt = torch.cat((v[:, start:end], torch.ones(B, c, H_w, 1, dtype=torch.float64, device=device)), dim=-1)
        scores = torch.einsum("bchn,bdhn->bhcd", R, W).tril()
        out = torch.einsum("bchn,bhnv->bchv", R, state) + torch.einsum("bhcd,bdhv->bchv", scores, vt)
        num[:, start:end], mass[:, start:end] = out[..., :d_v], out[..., d_v]
        state = state + torch.einsum("bdhn,bdhv->bhnv", W, vt)
        del R, W, scores, out
    return Recurrence(num, mass, state)


def chunked_prefill_cells(read, write, values, y, state, entry, read_terms, *, layout=None):
    """The prefill cells with their FP64 operand magnitudes streamed in chunks."""
    from tests.oracle.cells import ReadoutCell, prefill_state_from_magnitudes

    widths = tuple(x.shape[-1] for x in write)
    mags = recurrence(values.abs(), read, write, widths, entry=None if entry is None else entry.abs())
    mass = mags.mass.unsqueeze(-1)
    magnitudes = (mags.num + y.double().abs() * mass) / (mass + READOUT_EPS)
    readout = ReadoutCell(read_terms=read_terms, magnitudes=magnitudes, upstream_atol=0.0, layout=layout)
    return {"y": readout, "state": prefill_state_from_magnitudes(state, mags.state)}


__all__ = ["CHUNK", "Recurrence", "leaf_products", "recurrence"]
