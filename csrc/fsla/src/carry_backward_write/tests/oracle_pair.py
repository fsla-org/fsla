# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Write and value derivatives from a zero terminal state cotangent."""

from tests.oracle.backward_inputs import attention_inputs, destinations, pair
from tests.oracle.backward_reference import carry_backward_reference


def reference(call) -> tuple:
    _, write, values, _ = carry_backward_reference(*attention_inputs(call))
    return destinations(call, write=write, values=values), {}


carry_backward_write = pair("carry_backward_write", reference, ("write", "values"))
