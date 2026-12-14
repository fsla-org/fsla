# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DEVICE'S CARD as the binary selects it (``csrc/fsla/src/common/select.cuh``) -- its compute capability and family --
and its window W, for the readers that need a hardware fact the kernel path cannot serve: the fp64 oracle building its
reference windows, the gates and the measurement tools. No kernel call is shaped by it: every entry reads its own card
(docs/specs/kernels/families.md). The window is the prefill launch function's (docs/specs/kernels/window.md), an
implementation's: with none built, :func:`window_of` refuses by name.
"""
from __future__ import annotations

import dataclasses
import functools

from fsla.ops._ext import device_index, extension, not_built

__all__ = ["Card", "card_of", "window_of"]


@dataclasses.dataclass(frozen=True)
class Card:
    """A device's card: its compute capability (x10) and its family."""

    cc: int
    family: str


@functools.cache
def _card_of(index: int) -> Card:
    cc, family = extension().device_card(index)
    return Card(int(cc), str(family))


def card_of() -> Card:
    """The current device's card; refused by name where the binary carries no build for it."""
    return _card_of(device_index(None))


def window_of() -> int:
    """The current device's window in tokens: the prefill launch function's, which the carry and the intra are built at;
    refused by name, no implementation of them being built."""
    not_built("carry", "intra")
