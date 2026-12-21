# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE INTRA, as a caller reaches it (docs/specs/kernels/intra.md): every pair of a window
whose write is no later than its read, over the bundle, its sums added into the carry's fp32 output planes -- the intra
term of the prefill's composition (:mod:`fsla.ops.prefill`).

:func:`intra` adds into planes the caller holds (the carry's, or zeroed ones): one extension call checks every operand,
refuses by name each form the kernel does not build (:func:`reads` states the law: one to four levels, each a power of
two from 16 to 256 digits, a value width ``d_v`` a multiple of 8 up to 128 -- read and added at stride ``d_v``, its tile
the stored width (``d_v`` to its 32-channel group) inside the CTA, a ``d_v`` off 8 not built,
docs/specs/interface/two-contracts.md) and launches the arm the intra's matcher picks from the call's descriptor. It reads
no mask, no density and no state. It consumes the same precomputed writer and read factors as carry.

Its Blackwell implementation is docs/specs/kernels/intra/blackwell.md. :func:`arms` names the arms this binary carries.

Symbols, each at first use: ``B`` batch, ``T`` tokens, ``H`` term planes, ``H_w`` write heads, ``d_v`` value channels.
"""
from __future__ import annotations

from functools import partial

import torch

from fsla.ops._ext import call_passes, extension
from fsla.ops.carry import scale_products
from fsla.ops.window import window_of

#: THE KERNEL'S SHAPE LAW (docs/specs/kernels/intra.md#contract): the levels, a level's widths, the value width's granule
#: (its edges' 8-channel piece; its tile the stored width, the state's 32-channel group) and its most.
#: an arm's key, in the order of its row (csrc/fsla/src/intra/blackwell/arms.bzl)
ARM_FIELDS = ("channels", "depth", "gram_steps", "window", "stamp")
MAX_LEVELS = 4
MIN_LEVEL_WIDTH = 16
MAX_LEVEL_WIDTH = 256
VALUE_GRANULE = 8
MAX_VALUE_WIDTH = 128

__all__ = ["ARM_FIELDS", "MAX_LEVELS", "MAX_LEVEL_WIDTH", "MAX_VALUE_WIDTH", "MIN_LEVEL_WIDTH", "VALUE_GRANULE", "arms",
           "bind_intra", "intra", "reads", "window"]


def intra(routes, values: torch.Tensor, num: torch.Tensor, den: torch.Tensor, descriptor, *,
          dependent: bool = False, products=None) -> None:
    """ADD the within-window pairs into ``num`` fp32 ``[B, H_w, T, d_v]`` and ``den`` fp32 ``[B, H_w, T]``,
    weighting each term before addition. ``routes`` is the bundle's :class:`~fsla.routing.factors.RouteFactors` (a level's rows
    tile-major, its scales plane-major), ``values`` v_proj's raw bf16 ``[B, T, H_w, d_v]``, ``descriptor``
    the call's (:class:`fsla.ops.descriptor.Descriptor`, the prefill's), whose arm the intra's matcher picks. ``dependent``
    launches it dependent on the stream's last launch, the prefill's carry (:func:`fsla.ops.prefill.prefill`): it starts
    once every
    carry CTA has, on the SMs the carry leaves (docs/specs/kernels/intra.md#own-kernel); else after it. A dependent launch
    is refused where this binary's intra and its carry are compiled for different windows: a pair inside the intra's
    window and across the carry's would be added by both."""
    if dependent and window() != window_of():
        raise RuntimeError(f"intra: its arms are compiled for a window of {window()} tokens and the carry's for "
                           f"{window_of()}, so a call that launches both would add some pairs twice")
    launch = bind_intra(routes, values, num, den, descriptor, dependent=dependent, products=products)
    for _ in call_passes(descriptor):
        launch()


def bind_intra(routes, values: torch.Tensor, num: torch.Tensor, den: torch.Tensor, descriptor, *,
               dependent: bool = False, products=None):
    """The launch of the intra's arm over the call's operands, bound: the levels' read and write rows, the prepared
    writer and read products (``products``, else made here as the carry's are), the values and the planes."""
    read = [block.data for block in routes.read]
    write = [block.data for block in routes.write]
    writer, reader = scale_products(routes) if products is None else products
    return partial(extension().intra, num, den, read, write, writer, reader, values, list(descriptor.words), dependent)


def reads(widths, d_v: int) -> bool:
    """Whether the kernel builds a call of levels of these widths at ``d_v`` value channels (no device asked)."""
    widths = tuple(int(width) for width in widths)
    return (1 <= len(widths) <= MAX_LEVELS
            and all(MIN_LEVEL_WIDTH <= w <= MAX_LEVEL_WIDTH and w & (w - 1) == 0 for w in widths)
            and d_v % VALUE_GRANULE == 0 and VALUE_GRANULE <= d_v <= MAX_VALUE_WIDTH)


def arms() -> list[list[int]]:
    """The arms this binary carries, the family's rows of :data:`ARM_FIELDS`."""
    return [list(row) for row in extension().fsla_intra_arms()]


def window() -> int:
    """The window, in tokens, this binary's intra arms are compiled for."""
    return arms()[0][ARM_FIELDS.index("window")]
