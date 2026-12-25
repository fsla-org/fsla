# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""PADDING AT THE PRODUCER: the descriptor's logical-vs-padded split.

No CUDA/GPU anywhere in this file: `fsla.routing.topology.padded_level_width` and
`Topology.padded_widths`/`.padded()`, the one derivation of the aligned widths the producer writes, are pure
Python/dataclass derivations. `tests/integration/test_padding_seam.py` is the fp64 oracle's half,
`csrc/fsla/src/carry/tests/test_carry_contract.py` the kernel boundary's.

Symbols, each at first use: `b_l` a level's LOGICAL width (any int the caller
authored); `B_l` its ALIGNED, kernel-facing width (the next power of two at or above
16).
"""

from __future__ import annotations

import pytest

from fsla.routing.topology import PADDED_LEVEL_FLOOR, padded_level_width
from fsla.routing.types import Topology, entmax, softmax, tied


def test_the_floor_matches_the_states_own_floor():
    """`fsla._state.MIN_LEVEL_WIDTH` and `padded_level_width`'s floor are ONE number,
    stated in two files -- this pins them equal so the two never drift apart."""
    from fsla._state import MIN_LEVEL_WIDTH

    assert PADDED_LEVEL_FLOOR == MIN_LEVEL_WIDTH == 16


@pytest.mark.parametrize("width,padded", [
    (1, 16), (2, 16), (15, 16), (16, 16), (17, 32), (31, 32), (32, 32),
    (33, 64), (45, 64), (256, 256),
])
def test_padded_level_width_is_the_next_power_of_two_at_or_above_the_floor(width, padded):
    assert padded_level_width(width) == padded


def test_padded_level_width_refuses_a_non_positive_or_inexact_width():
    with pytest.raises(ValueError):
        padded_level_width(0)
    with pytest.raises(ValueError):
        padded_level_width(-3)


def _topology(widths):
    widths = tuple(widths)
    return Topology(widths=widths, write=(softmax(),) * len(widths), read=((softmax(),) * len(widths),))


def test_topology_widths_stays_logical_forever():
    """`Topology.widths` is the API surface (`fsla/tests/test_api_contract.py`'s
    pinned shape/view contract): padding never touches it."""
    topology = _topology((31, 45))
    assert topology.widths == (31, 45)


@pytest.mark.parametrize("widths,padded", [
    ((31, 45), (32, 64)),
    ((17, 16, 33), (32, 16, 64)),
    ((256, 256), (256, 256)),
    ((8, 8, 8, 8), (16, 16, 16, 16)),
])
def test_topology_padded_widths_is_per_level_padded_level_width(widths, padded):
    topology = _topology(widths)
    assert topology.padded_widths == padded


def test_topology_is_padded_predicate():
    assert _topology((256, 256)).is_padded
    assert not _topology((31, 45)).is_padded


def test_topology_padded_returns_an_equivalent_topology_at_the_padded_widths():
    topology = Topology(widths=(31, 45), write=(entmax(1.5), softmax()), read=((tied(), entmax(2.0)), (softmax(), tied())))
    padded = topology.padded()
    assert padded.widths == (32, 64)
    #: every activation and marker is kept, so the padded Topology describes the SAME model, never a different one.
    assert padded.write == topology.write and padded.read == topology.read


def test_topology_padded_is_idempotent_on_an_already_padded_topology():
    topology = _topology((256, 256))
    assert topology.padded().widths == topology.widths
