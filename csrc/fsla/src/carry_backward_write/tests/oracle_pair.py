# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Write and value derivatives and the signed adjoint at segment entry."""

from tests.oracle.backward_inputs import attention_inputs, destinations, pair
from tests.oracle.backward_reference import carry_backward_reference


def reference(call) -> tuple:
    terminal = call.inputs.get("d_state_out")
    _, write, values, entry = carry_backward_reference(*attention_inputs(call), d_state_out=terminal)
    outputs = destinations(call, write=write, values=values)
    if terminal is not None:
        # Include unreachable leaves in the comparison even on a partially padded topology.
        topology = call.made.routes.topology
        b, h, _, cols = entry.shape
        padded = entry.new_zeros((b, h, *topology.padded_widths, cols))
        digits = tuple(slice(width) for width in topology.widths)
        padded[(slice(None), slice(None), *digits)] = entry.reshape(b, h, *topology.widths, cols)
        ordered = padded.permute(0, 1, *(2 + i for i in call.inputs["order"]), padded.ndim - 1)
        outputs["d_state_in"] = ordered.reshape(b, h, -1, cols)
    return outputs, {}


carry_backward_write = pair("carry_backward_write", reference, ("write", "values"))
carry_backward_write_boundary = pair("carry_backward_write", reference, ("write", "values", "d_state_in"),
                                     boundary=True)
