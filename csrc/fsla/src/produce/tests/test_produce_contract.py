# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S CONTRACT AT ITS CALL FACTS (docs/specs/kernels/producer.md), on a card: a context no descriptor allows is
refused by name, a ValueError before the launch. The launch against the fp64 composition is its oracle
(`csrc/fsla/src/produce/tests/oracle_pair.py`).

Symbols: ``H_w`` write heads, ``d_v`` value channels."""
from __future__ import annotations

import dataclasses

import pytest
import torch

pytestmark = [pytest.mark.cuda,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="the producer's launch is on a card")]


@pytest.mark.parametrize("hidden, v_rows, words", [(60, 64, "a multiple of 8"), (64, 62, "even and at most 256")])
def test_the_producer_refuses_a_shape_outside_its_descriptors_by_name(hidden, v_rows, words):
    """The producer's call facts refuse (a ValueError, before the launch) a context no descriptor allows, naming the bound: a
    hidden width that is not a 16-byte row stride, an odd value width. The layer rounds its own ``d_v`` up to 8 (``FSLA``'s
    producer writes ``v`` at that width), so an odd ``d_v`` is stated by the weights: ``v_W`` holds ``H_w * d_v`` rows, 62
    of two heads is a ``d_v`` of 31."""
    import fsla
    from fsla.ops.produce import launch
    from fsla.routing.types import entmax, softmax

    routing = fsla.Routing(topology=(4, 5), write=fsla.RoutingTerm((entmax(1.5), softmax())),
                           read=(fsla.RoutingTerm((entmax(1.5), softmax())),), bias=True)
    layer = fsla.FSLA(routing, hidden_size=hidden, num_heads=2, d_v=32).cuda().eval()
    x = torch.randn(1, 8, hidden, device="cuda").bfloat16()
    weights = layer._weights(x)
    weights = dataclasses.replace(weights, v_W=weights.v_W[:v_rows])
    with torch.no_grad(), pytest.raises(ValueError, match=words):
        launch(x, routing, weights)
