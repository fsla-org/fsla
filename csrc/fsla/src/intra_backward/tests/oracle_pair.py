# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Within-window derivatives including the causal diagonal."""

from tests.oracle.backward_inputs import attention_inputs, destinations, pair
from tests.oracle.backward_reference import intra_backward_reference


def reference(call) -> tuple:
    read, write, values = intra_backward_reference(*attention_inputs(call))
    return destinations(call, read=read, write=write, values=values), {}


intra_backward = pair("intra_backward", reference, ("read", "write", "values"))
