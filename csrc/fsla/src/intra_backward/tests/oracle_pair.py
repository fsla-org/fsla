# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Within-window derivatives including the causal diagonal."""

from fsla.topology import MAX_ROUTING_DEPTH
from tests.oracle.backward_inputs import attention_inputs, destinations, pair
from tests.oracle.backward_reference import intra_backward_reference
from tests.oracle.tolerances import INTRA_GRADIENT, IntraGradientCell


def reference(call) -> tuple:
    inputs = attention_inputs(call)
    result, magnitudes, dots = intra_backward_reference(*inputs, with_magnitudes=True)

    def planes(read, write, values=None):
        return destinations(call, read=read, write=write, values=values)

    dot = planes(*dots)
    cells = {
        key: IntraGradientCell(magnitudes=value, dot=dot.get(key), channels=inputs[2].size(-1),
                               depth=len(inputs[3]), terms=call.made.routes.read_terms,
                               tokens=min(call.tokens, inputs[4]), write=key.startswith("write."))
        for key, value in planes(*magnitudes).items()
    }
    return planes(*result), cells


_SLOTS = ["values", *(f"{side}.{i}" for side in ("read", "write") for i in range(MAX_ROUTING_DEPTH))]
intra_backward = pair("intra_backward", reference, tuple(_SLOTS), rules=dict.fromkeys(_SLOTS, INTRA_GRADIENT))
