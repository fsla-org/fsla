# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Exercise fresh destination allocation through the standalone producer operation."""
from dataclasses import replace

import torch

from csrc.fsla.src.produce_prefill_backward.tests.oracle_pair import produce_prefill_backward as kernel_pair
from fsla.ops.backward import edge_mask
from fsla.ops.produce_prefill_backward import produce_prefill_backward

__all__ = ["composed"]


@torch.no_grad()
def _subject(call):
    inputs = call.inputs
    x, weights = inputs["x"], inputs["weights"]
    dx, grads = produce_prefill_backward(
        x, inputs["routing"], weights, call.made, inputs["read"], inputs["write"], inputs["values"],
        edges=edge_mask(x, weights.route_W, weights.route_bias, weights.gain_bias, weights.v_W))
    result = {"x": dx, "route_W": grads.route_W, "v_W": grads.v_W, "gain_bias": grads.gain_bias}
    if grads.route_bias is not None:
        result["route_bias"] = grads.route_bias
    return result


composed = replace(kernel_pair, name="composed_produce_prefill_backward", subject=_subject)
