# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Device boundary for one normalization pullback, independent of both scans."""
from types import SimpleNamespace

import pytest
import torch
from fsla_devtools.compare import assert_slots_close

from csrc.fsla.src.readout_backward.tests.oracle_pair import readout_backward, reference
from fsla.ops import backward
from fsla.ops._ext import extension
from fsla.ops.constants import READOUT_EPS

pytestmark = pytest.mark.cuda


def _words(batch, heads, length, width, *, segmented=False):
    return list(backward.attention_descriptor((16, 16), batch, heads, 3, width, length, segmented,
                                              (1, 0), torch.cuda.current_device(), "readout_backward").words)


def _launch(num, den, dy, dn, dd, words, r=None, scratch=None):
    if scratch is None:
        scratch = torch.empty(0, device=num.device, dtype=torch.uint8)
    extension().readout_backward(num, den, dy, dn, dd, r, READOUT_EPS, scratch, words)


def _compare(oracle, dn, dd, r):
    expected, cells = oracle
    for name, got in (("d_num", dn), ("d_den", dd), ("r", r)):
        if got is not None:
            assert_slots_close(got, expected[name], rule=readout_backward.slots[name], cell=cells.get(name), what=name)


@pytest.mark.parametrize("length", [1, 63, 64, 65])
def test_seed_views(length):
    batch, heads = 2, 3
    tokens = (length + 63) // 64 * 64
    for width in range(8, 129, 8):
        num = torch.randn(batch, heads, tokens, width, device="cuda")
        den = torch.rand(batch, heads, tokens, device="cuda")
        den[..., 0] = 0
        num[:, :, 0] = 0
        used = width - 3 if length % 2 else width
        dy = torch.zeros(batch, tokens, heads, width, device="cuda", dtype=torch.bfloat16)
        dy[:, :length, :, :used].normal_()
        dy[:, :length, :, 0] = 1
        num[..., used:] = 0
        num[:, :, length:] = 0
        den[:, :, length:] = 0
        oracle = reference(SimpleNamespace(inputs=dict(num=num, den=den, dy=dy), tokens=length))
        # Physical tail rows are never operands. Require every destination to be overwritten.
        num[:, :, length:] = float("nan")
        den[:, :, length:] = float("nan")
        dn, dd, r = (torch.full_like(x, float("nan")) for x in (num, den, den))
        words = _words(batch, heads, length, width, segmented=length > 64)
        _launch(num, den, dy, dn, dd, words, r)
        _compare(oracle, dn, dd, r)
        assert torch.equal(dn[..., 0], r)
        if length > 64:
            first_n, first_d = torch.empty_like(dn), torch.empty_like(dd)
            _launch(num, den, dy, first_n, first_d, words)
            assert torch.equal(first_n, dn) and torch.equal(first_d, dd)


@pytest.mark.parametrize("finish", [False, True])
def test_seed_replay(finish):
    words = _words(1, 2, 65, 72, segmented=True)
    num = torch.ones(1, 2, 128, 72, device="cuda")
    den = torch.ones(1, 2, 128, device="cuda")
    dy = torch.zeros(1, 128, 2, 72, dtype=torch.bfloat16, device="cuda")
    dn, dd = torch.empty_like(num), torch.empty_like(den)
    r = torch.empty_like(den) if finish else None
    scratch = torch.empty(0, device=num.device, dtype=torch.uint8)
    _launch(num, den, dy, dn, dd, words, r, scratch)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch(num, den, dy, dn, dd, words, r, scratch)
    for v in (2., -1., 0.):
        dy[:, :65].fill_(v)
        den.fill_(abs(v) + 1)
        dn.fill_(float("nan"))
        dd.fill_(float("nan"))
        if finish:
            r.fill_(float("nan"))
        graph.replay()
        oracle = reference(SimpleNamespace(inputs=dict(num=num, den=den, dy=dy), tokens=65))
        _compare(oracle, dn, dd, r)


def test_cancellation_and_large_mass():
    words = _words(1, 1, 64, 8)
    num = torch.zeros(1, 1, 64, 8, device="cuda")
    den = torch.ones(1, 1, 64, device="cuda")
    dy = torch.ones(1, 64, 1, 8, device="cuda", dtype=torch.bfloat16)
    den[..., 0] = torch.finfo(torch.float32).max
    num[:, :, 0] = torch.finfo(torch.float32).max
    den[..., 1] = 2. ** 20
    num[:, :, 1, 0] = 2. ** -130
    dy[:, 1, :, 0] = 2. ** 100
    num[:, :, 2, :3] = torch.tensor([1., 1e-8, -1.], device="cuda")
    dn, dd, r = torch.empty_like(num), torch.empty_like(den), torch.empty_like(den)
    _launch(num, den, dy, dn, dd, words, r)
    oracle = reference(SimpleNamespace(inputs=dict(num=num, den=den, dy=dy), tokens=64))
    _compare(oracle, dn, dd, r)


def test_raw_epsilon_at_maximum_mass():
    words = _words(1, 1, 64, 8)
    largest = torch.finfo(torch.float32).max
    num = torch.zeros(1, 1, 64, 8, device="cuda")
    den = torch.full((1, 1, 64), largest, device="cuda")
    dy = torch.ones(1, 64, 1, 8, dtype=torch.bfloat16, device="cuda")
    dn, dd, r = torch.ones_like(num), torch.ones_like(den), torch.ones_like(den)
    scratch = torch.empty(0, device="cuda", dtype=torch.uint8)
    for eps in (2. ** 103 - 2. ** 78, 2. ** 103, largest):
        with pytest.raises(RuntimeError, match="readout backward eps"):
            extension().readout_backward(num, den, dy, dn, dd, r, eps, scratch, words)
    assert all(bool((x == 1).all()) for x in (dn, dd, r))
    extension().readout_backward(num, den, dy, dn, dd, r, 2. ** 103 - 2. ** 79, scratch, words)
    assert (r == 2. ** -128).all() and (dn == 2. ** -128).all() and not dd.any()


def test_seed_grid_rollover():
    # The first 65,535 writers fill grid y. Only one writer is live in the second z slice.
    batch = heads = 256
    words = _words(batch, heads, 1, 8)
    num = torch.zeros(batch, heads, 64, 8, device="cuda")
    den = torch.full((batch, heads, 64), 1024., device="cuda")
    dy = torch.zeros(batch, 64, heads, 8, device="cuda", dtype=torch.bfloat16)
    dy[:, 0, :, 0] = torch.arange(batch, device="cuda")[:, None]
    dy[:, 0, :, 1] = torch.arange(heads, device="cuda")
    dn, dd, r = (torch.full_like(x, float("nan")) for x in (num, den, den))
    _launch(num, den, dy, dn, dd, words, r)
    # Adding the fixed epsilon rounds back to 1024, so all expected results are exact.
    assert torch.equal(dn[:, :, 0], dy[:, 0].float() / 1024)
    assert (r[:, :, 0] == 1 / 1024).all() and not dd.any()
    assert not dn[:, :, 1:].any() and not r[:, :, 1:].any()


def test_refuse_alias_and_alignment_before_stores():
    num = torch.ones(1, 1, 64, 8, device="cuda")
    den = torch.ones(1, 1, 64, device="cuda")
    dy = torch.ones(1, 64, 1, 8, dtype=torch.bfloat16, device="cuda")
    dn, dd = torch.ones_like(num), torch.ones_like(den)
    words = _words(1, 1, 1, 8)
    for n, d in ((num, dd), (dn, den), (dn, dn.view(-1)[:64].view_as(dd)),
                 (dn, dy.view(torch.float32).flatten()[4:68].view_as(dd))):
        with pytest.raises(RuntimeError, match="overlaps"):
            _launch(num, den, dy, n, d, words)
    assert extension().readout_backward_bytes(num.device.index, words) == [0, 1]
    for limit in (0, 8192):
        assert extension().readout_backward_bytes(num.device.index, words, limit) == [0, 1]
    with pytest.raises(RuntimeError, match="negative workspace allowance"):
        extension().readout_backward_bytes(num.device.index, words, -1)
    for overlap in (den, dd, dn.flatten()[:64].view_as(dd),
                    dy.view(torch.float32).flatten()[:64].view_as(dd)):
        with pytest.raises(RuntimeError, match="overlaps"):
            _launch(num, den, dy, dn, dd, words, overlap)
    with pytest.raises(RuntimeError, match="empty scratch"):
        _launch(num, den, dy, dn, dd, words, scratch=torch.empty(1, device="cuda", dtype=torch.uint8))
    shifted = dy.new_empty(dy.numel() + 1)[1:].view_as(dy)
    with pytest.raises(RuntimeError, match="aligned"):
        _launch(num, den, shifted, dn, dd, words)
    assert all(bool((x == 1).all()) for x in (num, den, dy, dn, dd))
