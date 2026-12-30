# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Read-factor derivatives at each window entry and the replay's updated state."""

from tests.oracle.backward_inputs import attention_inputs, destinations, pair
from tests.oracle.backward_reference import carry_backward_reference
from tests.oracle.reference import inter_reference


def reference(call) -> tuple:
    operands = attention_inputs(call)
    entry = call.inputs.get("state_in")
    read, _, _, _ = carry_backward_reference(*operands, state_in=entry)
    outputs = destinations(call, read=read)
    if entry is not None:
        _, _, outputs["state_out"] = inter_reference(*operands[:5], state_in=entry)
    return outputs, {}


carry_backward_read = pair("carry_backward_read", reference, ("read",))
carry_backward_read_boundary = pair("carry_backward_read", reference, ("read", "state_out"), boundary=True)
