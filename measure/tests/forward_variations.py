# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Graph replay checks for continuations, grids, batches, gains, read terms and one-term lengths."""
from __future__ import annotations

import pytest

from measure.tests.forward_sizes import run_seeded_graph

# The gain-four centre and the single-term 65,536-token control belong to forward_sizes.
_CENTRE = "layer-alt-entmax1.5-16x16x16x16-T65536-w2048"
_STATELESS = (
    "layer-alt-entmax1.5-256x256-T65536-w2048-q4-h4-g4-s7401",
    "layer-alt-entmax1.5-32x64x32-T65536-w2048-q4-h4-g4-s7401",
    *(f"{_CENTRE}-b{batch}-q4-h4-g4-s7401" for batch in (4, 16)),
    *(f"{_CENTRE}-q{terms}-h4-g4-s7401" for terms in (2, 8)),
    *(f"{_CENTRE}-q4-h4{suffix}-s7401" for suffix in ("", "-g8", "-g16")),
    *(f"layer-alt-entmax1.5-16x16x16x16-T{1 << power}-w2048-h4-g4-s7401"
      for power in range(12, 21) if power != 16),
)
_CONTINUED = tuple(f"layer-alt-entmax1.5-16x16x16x16-T{length}-w2048-q4-h4-g4-ctx1048576-s7431"
                   for length in (128, 256, 1024, 4096))
NUMERICAL_CASES = {f"{name}.{draw}": (name, draw) for name, draws in (
    ("layer_prefill_stateless", _STATELESS),
    ("layer_prefill_continued", _CONTINUED),
) for draw in draws}


@pytest.mark.cuda
@pytest.mark.parametrize("case", sorted(NUMERICAL_CASES))
def test_seeded_graph(case: str) -> None:
    run_seeded_graph(case, NUMERICAL_CASES[case])
