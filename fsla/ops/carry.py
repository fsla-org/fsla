# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY, as a caller reaches it (docs/specs/kernels/carry.md): every pair whose write
fell in a strictly earlier window than its read, from the state the call enters with -- the inter term of the prefill's
composition (:mod:`fsla.ops.prefill`).

:func:`carry` hands the kernel the caller's values at their own width ``d_v`` (docs/specs/interface/two-contracts.md): the
kernel reads them and adds into ``num`` at stride ``d_v``. Its sums are fp32 (ruled 2026-11-30). A state handed in
(``state_in``) is the box each CTA loads at entry, one handed out (``state_out``, the same plane for an update in place) the
box each stores at exit: planes of the dense state's page format in its leaf order (:mod:`fsla._state`); a call with neither
runs from a zero state and stores none.

THE KERNEL IS NOT BUILT: it has no implementation for the built architectures' family, and :func:`carry` refuses every call
by name (:class:`fsla.ops._ext.KernelNotBuilt`).

Symbols, each at first use: ``B`` batch, ``T`` tokens, ``H`` query heads, ``H_w`` write heads, ``d_v`` value channels.
"""
from __future__ import annotations

import torch

from fsla.ops._ext import extension, not_built

__all__ = ["carry", "sm_clock_ghz"]


def carry(routes, values, masks, density, descriptor, state_in=None, state_out=None,
          workspace=None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(num, den)``: fp32 ``[B, T, H, d_v]`` and ``[B, T, H]``, the inter term's sums over each token's reader factor
    ``r`` (:func:`fsla.ops.readout.readout` applies it), from ``state_in`` or a zero state. ``routes`` is the
    bundle's :class:`~fsla.routing.factors.RouteFactors` (a level's rows tile-major, its scales head-major), ``values``
    v_proj's raw bf16 ``[B, T, H_w, d_v]``, ``masks`` and ``density`` the prefill's (``fsla.masks_and_density``: a mask
    a (head, level), the density ``[1 + G, D]``); ``state_in`` and ``state_out`` the state's planes ``[B H_w, N / 16,
    page bytes]`` uint8 or None. ``workspace`` is the planning launch's, zeroed; None makes one. ``descriptor`` is the
    call's (:class:`fsla.ops.descriptor.Descriptor`, the prefill's), whose arm the carry's matcher picks."""
    not_built("carry")


def sm_clock_ghz() -> float | None:
    """The SM's effective clock under load, read off the device beside a measurement; None from a binary without the
    probe."""
    fn = getattr(extension(), "sm_clock_ghz", None)
    return None if fn is None else float(fn())
