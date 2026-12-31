# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Joint FP32 sums and vector cotangent against the FP64 normalization derivative."""

import torch
from fsla_devtools.compare import Cell

from fsla.ops.constants import READOUT_EPS
from tests.oracle.backward_inputs import pair
from tests.oracle.backward_reference import readout_seeds
from tests.oracle.tolerances import READOUT_RECIPROCAL, READOUT_SEEDS


def reference(call) -> tuple:
    args = call.inputs
    num, den, dy = args["num"], args["den"], args["dy"].transpose(1, 2)
    dn, dd = readout_seeds(num, den, dy, READOUT_EPS)
    m = den.double() + READOUT_EPS
    g = dy.double().abs()
    magnitude = (num.double().abs() * g).sum(-1) / m.square()
    # One half-step on d_num. On d_den propagate possible underflow in the reconstructed
    # quotient, the products, the tree additions and the last multiply. Exact zeros stay exact.
    step = 2.0 ** -149
    extra = step * (1.0 + (g.sum(-1) + 2 * g.shape[-1]) / m)
    cells = {"d_num": Cell(magnitudes=dn.abs(), upstream_atol=(g != 0).double() * (step / 2)),
             "d_den": Cell(magnitudes=magnitude, upstream_atol=torch.where(magnitude == 0, 0.0, extra))}
    r = m.reciprocal()
    r[:, :, call.tokens:] = 0
    return {"d_num": dn, "d_den": dd, "r": r}, cells


_RULES = {"d_num": READOUT_SEEDS, "d_den": READOUT_SEEDS, "r": READOUT_RECIPROCAL}
readout_backward = pair("readout_backward", reference, tuple(_RULES), rules=_RULES)
