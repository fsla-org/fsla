# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Raw discrepancies against an FP64 reference."""
import torch


def errors(actual, expected):
    """Keep the raw components, including exact-zero and nonfinite outcomes."""
    assert actual.shape == expected.shape and expected.dtype == torch.float64
    delta = actual.double() - expected
    nonfinite = int((~delta.isfinite()).sum())
    if nonfinite:
        return dict(nonfinite=nonfinite, max_abs=None, error_sq=None, reference_sq=None)
    error, reference = delta.square().sum().item(), expected.square().sum().item()
    return dict(max_abs=delta.abs().max().item(), error_sq=error, reference_sq=reference, nonfinite=0)
