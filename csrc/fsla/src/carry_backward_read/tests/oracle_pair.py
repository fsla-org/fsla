# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Read-factor derivatives at each window entry from an empty state."""

from tests.oracle.backward_inputs import attention_inputs, destinations, pair
from tests.oracle.backward_reference import carry_backward_reference


def reference(call) -> tuple:
    read, _, _, _ = carry_backward_reference(*attention_inputs(call))
    return destinations(call, read=read), {}


carry_backward_read = pair("carry_backward_read", reference, ("read",))
