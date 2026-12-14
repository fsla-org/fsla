# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DEVICE'S CARD as the binary selects it (``csrc/fsla/src/common/select.cuh``) -- its compute capability and family --
and its window W, for the readers that need a hardware fact the kernel path cannot serve: the fp64 oracle building its
reference windows, the gates and the measurement tools. No kernel call is shaped by it: every entry reads its own card
(docs/specs/kernels/families.md). The window is the prefill launch function's (docs/specs/kernels/window.md), shared by
the launch matcher and the layer.
"""
from __future__ import annotations

import dataclasses
import functools

from fsla.ops._ext import device_index, extension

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


@functools.cache
def _window_of(index: int) -> int:
    return int(extension().fsla_prefill_window(index))


def window_of() -> int:
    """The current device's window in tokens, selected by the prefill matcher."""
    return _window_of(device_index(None))
