# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""One segment's projection gradients, with optional caller-owned FP32 accumulators."""
from __future__ import annotations

import torch

from fsla.ops import backward
from fsla.routing.projection import ProducerWeights


def produce_prefill_backward(x, routing, weights, made, d_read, d_write, d_values, *,
                             edges: int, accumulators=None, allocation=None) -> tuple:
    """Differentiate completed weighted factors. Each bit requests one floating input in graph order."""
    sources = x, weights.route_W, weights.route_bias, weights.gain_bias, weights.v_W
    if edges & ~backward.edge_mask(*sources):
        raise ValueError("producer gradient requested for an absent input")
    if accumulators is None:
        backward.projection_descriptor(x, routing, weights, edges)
        dx, *parts = (t.new_zeros(t.shape, dtype=torch.float32) if edges & (1 << i) else None
                      for i, t in enumerate(sources))
        gradients = ProducerWeights(*parts)
    else:
        dx, gradients = accumulators
        if edges != backward.edge_mask(dx, gradients.route_W, gradients.route_bias, gradients.gain_bias, gradients.v_W):
            raise ValueError("producer gradient destinations differ from the requested edges")
    backward.bind_produce_prefill_backward(x, routing, weights, made, d_read, d_write, d_values, dx, gradients,
                                           allocation=allocation)()
    return dx, gradients
