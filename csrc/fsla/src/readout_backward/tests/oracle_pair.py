# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Joint FP32 sums and vector cotangent against the FP64 normalization derivative."""

from fsla.ops.constants import READOUT_EPS
from tests.oracle.backward_inputs import pair
from tests.oracle.backward_reference import readout_seeds


def reference(call) -> tuple:
    args = call.inputs
    dn, dd = readout_seeds(args["num"], args["den"], args["dy"].transpose(1, 2), READOUT_EPS)
    return {"d_num": dn, "d_den": dd}, {}


readout_backward = pair("readout_backward", reference, ("d_num", "d_den"))
