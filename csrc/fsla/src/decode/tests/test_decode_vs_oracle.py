# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DECODE RULE'S TEETH ON THE STATE (docs/guides/testing.md#tolerance-discipline rule 2): on the decode step's own
stored state, through the derived allowance its gate holds it to, the median slot wiped, the smallest allowances and each
clause exceeded by half fail. Decode's oracle is its arms (`csrc/fsla/src/decode/BUILD.bazel`'s `kernel_oracle`, its pair
`csrc/fsla/src/decode/tests/oracle_pair.py`), whose planted errors fall on the pair's first slot, ``y``; the state's are
planted here, on the same cells, through the pair's own call and reference."""
from __future__ import annotations

import pytest
import torch
from fsla_devtools.compare import assert_planted_errors_fail

from csrc.fsla.src.decode.tests.oracle_pair import decode
from measure.cells import by_name
from tests.oracle.tolerances import DECODE_STATE

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.requires_kernel("decode"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="the decode step is a CUDA kernel"),
]

#: the cells whose arms plant on ``y``: the alternation at (256, 256), both sides sparse at (64, 64), four levels
CELLS = (
    "decode-alt-k16-256x256-carried-h2-s7201",
    "decode-w.k3.k5-r.k7.k2-64x64-carried-h2-s7210",
    "decode-w.k2.dense.k3.dense-r.dense.k2.dense.k5-16x16x16x16-carried-h2-s7205",
)


@pytest.mark.parametrize("name", CELLS)
def test_the_rule_fails_planted_errors_on_the_kernels_own_state(name):
    call = decode.prepare(by_name(name), {})
    got = decode.subject(call)
    want, cells = decode.reference(call)
    assert_planted_errors_fail(got["state"], want["state"], rule=DECODE_STATE, what=f"decode state, {name}",
                               cell=cells["state"])
