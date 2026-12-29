# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Logical mixed-radix geometry shared by routing, state and direct operations."""

from dataclasses import dataclass
from math import prod

MAX_ROUTING_DEPTH = 4
MAX_BRANCH_WIDTH = 256

#: THE ALIGNED WIDTH'S FLOOR (Blake 2026-12-03, docs/specs/state/format.md#two-topologies): a
#: level's logical width is any of 1 to 256; the width the kernels own and the state stores
#: is its ALIGNED width, the next power of two at or above this --
#: ``fsla._state.MIN_LEVEL_WIDTH`` is the same number, asserted equal in
#: ``csrc/fsla/src/produce_prefill/tests/test_topology_padding.py`` so the two never drift apart. It lives here,
#: not imported from ``fsla._state``, because this module has no reason to import the
#: state-format stack for one integer (``fsla._state`` imports this one).
PADDED_LEVEL_FLOOR = 16


def padded_level_width(width: int, *, floor: int = PADDED_LEVEL_FLOOR) -> int:
    """The next power of two at or above ``floor`` that admits ``width`` real digits.

    PADDING AT THE PRODUCER: a caller's level width ``b_l`` (any int >= 1, the
    API contract) is served by the SHIPPED, KERNEL-FACING width ``B_l`` this function
    derives -- never a second input a caller supplies, so a call can never present a
    ``B_l`` that disagrees with its own ``b_l``. ``b_l <= floor`` still pads to
    ``floor`` ("dissolves the D=1/N<32 corner -- a toy state pads to one warp
    with dead slots"); a ``b_l`` already a power of two at or above ``floor`` is its
    own answer, so an already-ideal model pays nothing through this function (though
    the producer still calls it, uniformly -- docs/rules/kernels/no-fuzzy-threshold.md: a structure branch
    is a derived fact, never a data-dependent shortcut).
    """
    if type(width) is not int or width < 1:
        raise ValueError(f"a level width must be a positive exact int, got {width!r}")
    needed = max(width, floor)
    return 1 << (needed - 1).bit_length()


@dataclass(frozen=True, slots=True)
class Topology:
    """Logical level widths, in declaration order from outermost to innermost."""

    widths: tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.widths, (tuple, list)):
            raise TypeError("Topology.widths must be a tuple of ints")
        widths = tuple(self.widths)
        if not widths:
            raise ValueError("Topology must contain at least one routing level")
        if len(widths) > MAX_ROUTING_DEPTH:
            raise ValueError(f"Topology routing depth D must be <= {MAX_ROUTING_DEPTH}, got {len(widths)}")
        for level, width in enumerate(widths):
            if type(width) is not int:
                raise TypeError(f"Topology.widths[{level}] must be an exact int, got {width!r}")
            if not 1 <= width <= MAX_BRANCH_WIDTH:
                raise ValueError(f"Topology.widths[{level}] must be >= 1 and <= {MAX_BRANCH_WIDTH}, got {width}")
        object.__setattr__(self, "widths", widths)

    @property
    def D(self) -> int:
        return len(self.widths)

    @property
    def N(self) -> int:
        return prod(self.widths)

    @property
    def padded_widths(self) -> tuple[int, ...]:
        """Physical level widths used by the kernels and state."""
        return tuple(padded_level_width(width) for width in self.widths)

    @property
    def radix_strides(self) -> tuple[int, ...]:
        return tuple(prod(self.widths[i + 1:]) for i in range(self.D))
