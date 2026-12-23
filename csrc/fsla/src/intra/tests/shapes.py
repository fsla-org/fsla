# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The calls the intra's device tests launch: a central cell by its name, or the one shape no central cell has."""
from __future__ import annotations

import dataclasses

#: three levels of 256 digits at 128 channels: one term's read slices alone pass tensor memory's room, so some are swapped
#: (docs/specs/kernels/intra/blackwell.md#shared-memory)
_SWAPPED = "three 256-digit levels, two terms, 128 channels"
#: In a 4,096-token window, the CTA that pairs blocks 15 and 16 drains both. Only 64 rows of block 16 are live.
SWAPPED = (_SWAPPED, 2112)


def shaped(cell: str, tokens: int):
    """The spec of ``cell``, at ``tokens`` where they are not the cell's own (0)."""
    from measure.cells import by_name

    if cell != _SWAPPED:
        spec = by_name(cell)
        return dataclasses.replace(spec, tokens=tokens) if tokens else spec
    spec = by_name("carry-alt-k4-256x256-T1024-q4-s63104")
    routing = dataclasses.replace(spec.routing, topology=(256, 256, 256), write=("k4", "dense", "k4"),
                                  read=(("dense", "k4", "dense"),))
    return dataclasses.replace(spec, routing=routing, group=2, dv=128, tokens=tokens)
