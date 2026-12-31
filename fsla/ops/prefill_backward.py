# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Fused-layer attention pullback. Both traversal orders share these segment operations."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from fsla.ops import backward
from fsla.ops._ext import device_index
from fsla.ops.produce import Produced


@dataclass(frozen=True, slots=True)
class SavedAttention:
    made: Produced
    num: torch.Tensor
    den: torch.Tensor
    order: tuple[int, ...]
    logical_channels: int
    logical_tokens: int


def _seeds(saved, dy, segmented, *, finish, allocation=None):
    """A logical vector cotangent can have arbitrary strides. Only this segment is packed."""
    made, c = saved.made, saved.logical_channels
    if dy.shape == made.values.shape and c == dy.shape[-1] and dy.is_contiguous() and dy.data_ptr() % 16 == 0:
        padded = dy
    else:
        padded = torch.zeros_like(made.values)
        padded[:, :dy.shape[1], :, :c].copy_(dy[..., :c])
    dn, dd = torch.empty_like(saved.num), torch.empty_like(saved.den)
    r = torch.empty_like(dd) if finish else None
    backward.bind_readout_backward(saved.num, saved.den, padded, dn, dd, r, made=made, order=saved.order,
                                    logical_tokens=dy.shape[1], segmented=segmented, allocation=allocation)()
    return (dn, dd), (padded, r, dd) if finish else None


def _factor_grads(blocks):
    return tuple(torch.zeros_like(block.data, dtype=torch.float32) for block in blocks)


def _scan(saved, seeds, logical, ascending, boundary, allocation):
    """Each native carry call plans for its own consumer and runs one dependent scan."""
    made = saved.made
    if ascending:
        dr = _factor_grads(made.routes.read)
        backward.bind_carry_backward_read(made, *seeds, dr, boundary, order=saved.order,
                                          logical_tokens=logical, allocation=allocation)()
        return dr
    dw = _factor_grads(made.routes.write)
    dv = torch.zeros_like(made.values, dtype=torch.float32)
    backward.bind_carry_backward_write(made, *seeds, dw, dv, boundary, order=saved.order,
                                       logical_tokens=logical, allocation=allocation)()
    return dw, dv


def _finish(saved, local, logical, dr, write, segmented, allocation):
    """Intra adds to both scan destinations once. Mask value padding before projection."""
    dw, dv = write
    backward.bind_intra_backward(saved.made, *local, dr, dw, dv, order=saved.order, logical_tokens=logical,
                                 segmented=segmented, allocation=allocation)()
    if saved.logical_channels < dv.shape[-1]:
        dv[..., saved.logical_channels:].zero_()
    return dr, dw, dv


def prefill_backward(saved: SavedAttention, d_vectors: torch.Tensor, *, read_first: bool,
                     visits: tuple[backward.Visit, backward.Visit] | None = None) -> tuple:
    """One complete writer block without external state. Split blocks use the same private passes."""
    r = saved.made.routes
    b, _, h, c = saved.made.values.shape
    logical = saved.logical_tokens
    if (not isinstance(d_vectors, torch.Tensor) or d_vectors.shape != (b, logical, h, c)
            or d_vectors.dtype != torch.bfloat16
            or d_vectors.device != r.device or not 0 < saved.logical_channels <= c):
        raise ValueError("attention cotangent must match the logical BF16 vector destination")
    backward.attention_descriptor(r.topology.padded_widths, b, h, r.read_terms, c, logical, False,
                                  saved.order, device_index(r.device))
    opening, closing = visits if visits is not None else (None, None)
    seeds, local = _seeds(saved, d_vectors, False, finish=True, allocation=opening.readout if opening else None)
    first = _scan(saved, seeds, logical, read_first, None, opening.scan if opening else None)
    second = _scan(saved, seeds, logical, not read_first, None, closing.scan if closing else None)
    dr, write = (first, second) if read_first else (second, first)
    del seeds
    return _finish(saved, local, logical, dr, write, False, closing.intra if closing else None)
