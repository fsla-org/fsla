# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The fp64 recurrence in chunks (`tests/oracle/chunked.py`) is `naive_fsla`'s, and the magnitudes it streams for the
prefill's rule cells are the oracle reference's."""

from __future__ import annotations

import pytest
import torch

from fsla.ops.constants import READOUT_EPS
from fsla.oracle.naive import naive_fsla
from fsla.routing.types import Topology
from tests.oracle import reference
from tests.oracle.chunked import leaf_products, recurrence

WIDTHS = (4, 3, 2)


def operands(*, B=2, T=150, H_w=2, G=3, d_v=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    levels = lambda planes: tuple(torch.rand(B, T, planes, w, generator=g, dtype=torch.float64) for w in WIDTHS)  # noqa: E731
    #: a sparse side: some digits are exact zeros, as a routed level makes
    read = tuple(x * (torch.rand_like(x) > 0.4) for x in levels(H_w * G))
    return torch.randn(B, T, H_w, d_v, generator=g, dtype=torch.float64), read, levels(H_w)


def entry_of(B=2, H_w=2, d_v=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, H_w, 24, d_v + 1, generator=g, dtype=torch.float64)


@pytest.mark.parametrize("chunk", [1, 7, 64, 150, 512])
@pytest.mark.parametrize("populated", [False, True])
def test_the_chunked_recurrence_is_naive_fsla_for_any_chunk_a_populated_entry_and_a_partial_last_chunk(chunk, populated):
    v, read, write = operands()
    entry = entry_of() if populated else None
    want_y, want_state = naive_fsla(v, read, write, Topology.opaque(WIDTHS, 3), None, initial_state=entry,
                                    output_final_state=True)
    got = recurrence(v, read, write, WIDTHS, entry=entry, chunk=chunk)
    torch.testing.assert_close(got.y(), want_y, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(got.state, want_state, rtol=1e-11, atol=1e-12)
    assert (got.mass >= 0).all()


def test_the_mass_is_the_denominator_before_the_epsilon():
    v, read, write = operands(T=40)
    got = recurrence(v, read, write, WIDTHS, chunk=16)
    torch.testing.assert_close(got.y(), got.num / (got.mass.unsqueeze(-1) + READOUT_EPS))
    torch.testing.assert_close(got.mass, recurrence(torch.zeros_like(v), read, write, WIDTHS, chunk=40).mass)


def test_the_leaf_products_put_level_zero_most_significant():
    a, b = torch.tensor([1.0, 2.0]), torch.tensor([10.0, 20.0, 30.0])
    assert leaf_products((a, b)).tolist() == [10.0, 20.0, 30.0, 20.0, 40.0, 60.0]


@pytest.mark.parametrize("populated", [False, True])
def test_the_magnitudes_the_rule_cells_read_are_the_oracle_references_on_the_absolute_values(populated):
    """`prefill_magnitudes` sums the reference's inter and intra terms on ``|v|`` and ``|entry|``: the chunked recurrence on
    the same operands gives its numerator and denominator, across a partial last window."""
    v, read, write = operands(T=150)
    window = 64
    entry = entry_of() if populated else None
    state_in = None if entry is None else entry.abs()
    inter_num, inter_den, inter_state = reference.inter_reference(read, write, v.abs(), WIDTHS, window, state_in=state_in)
    intra_num, intra_den = reference.intra_reference(read, write, v.abs(), WIDTHS, window)
    G = 3
    plane = lambda t: t.unflatten(2, (2, G)).sum(dim=3)  # noqa: E731
    got = recurrence(v.abs(), read, write, WIDTHS, entry=state_in, chunk=37)
    torch.testing.assert_close(got.num, plane(inter_num + intra_num), rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(got.mass, plane(inter_den + intra_den), rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(got.state, inter_state, rtol=1e-11, atol=1e-12)


def test_raw_fp64_discrepancies_retain_zero_reference_and_nonfinite_counts():
    from tests.oracle.metrics import errors

    actual = torch.tensor([1., 2., 3.])
    ref = torch.zeros_like(actual, dtype=torch.float64)
    assert errors(actual, ref) == {"error_sq": 14., "reference_sq": 0., "max_abs": 3., "nonfinite": 0}
    actual[0] = torch.inf
    ref[2] = torch.nan
    assert errors(actual, ref) == {"error_sq": None, "reference_sq": None, "max_abs": None, "nonfinite": 2}
