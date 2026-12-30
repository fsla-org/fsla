# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The compact comparison checks the entire aligned row, even on repeatable errors."""
from __future__ import annotations

import pytest
import torch

from csrc.fsla.src.produce_decode.tests.oracle_pair import decode_planes
from fsla.ops.produce import Decoded, produce_decode
from measure.cells import by_name
from tests.oracle.producer import build


def test_decode_rejects_a_nonzero_padded_digit():
    call = build(by_name("layer-w.entmax1.5.softmax-r.tied.softmax-4x5-T40-w96-b3-dv32-h2-s7"), device="cpu")
    with torch.no_grad():
        x = call.x[:, :1]
        routes, values = produce_decode(x, call.layer.routing, call.layer._weights(x))
    decoded = Decoded(routes, values)
    decode_planes(decoded, decoded, x.shape[0])
    routes.write[0].data[..., 0, routes.topology.widths[0]] = 1
    with pytest.raises(AssertionError, match="padded digit"):
        decode_planes(decoded, decoded, x.shape[0])
