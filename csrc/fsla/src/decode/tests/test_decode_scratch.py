# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The decode step's per-sequence scratch, WITHOUT a device.

The scratch is held one per sequence, weak on the state, keyed by the step's descriptor, and sized by the call alone
(docs/specs/interface/calls.md). Host-only properties, held that way: no CUDA, no extension.
"""
from __future__ import annotations

import gc

import pytest
import torch

from fsla.ops import decode as decode_ops


class _Sequence:
    """A weak-referenceable stand-in for the state object a sequence is keyed by."""


class _Poison:
    """A sequence whose every attribute read is a failure."""

    def __getattr__(self, item):
        raise AssertionError(f"the scratch read the sequence: state.{item}")


@pytest.fixture
def builds(monkeypatch):
    """`DecodeScratch.build` replaced by a recorder of its arguments, so a held scratch and a rebuilt one are told apart."""
    calls: list[tuple] = []

    def build(*args):
        calls.append(args)
        return object()

    monkeypatch.setattr(decode_ops.DecodeScratch, "build", staticmethod(build))
    return calls


def _held(sequence, key):
    return decode_ops.scratch(sequence, key, 4, 64, "cpu")


def test_a_scratch_is_built_once_per_key(builds):
    sequence = _Sequence()
    first, again, other = _held(sequence, "d64"), _held(sequence, "d64"), _held(sequence, "d32")
    assert first is again, "an identical key rebuilt the scratch"
    assert other is not first, "a different key returned the held scratch"
    assert len(builds) == 2


def test_two_live_sequences_never_share_a_scratch(builds):
    one, two = _Sequence(), _Sequence()
    assert _held(one, "d64") is _held(one, "d64") and _held(two, "d64") is not _held(one, "d64")
    assert len(builds) == 2


def test_a_dropped_sequence_drops_its_scratch(builds):
    """The weakness is required: a table keyed on dead sequences leaks the device allocations a server must free."""
    sequence = _Sequence()
    _held(sequence, "d64")
    before = len(decode_ops._SCRATCH)
    del sequence
    gc.collect()
    assert len(decode_ops._SCRATCH) == before - 1, "the scratch outlived the sequence that owned it"


def test_the_scratch_reads_the_state_as_a_key_and_never_as_an_input():
    """The held scratch is rebuildable transients and nothing else: built against a state that raises on any read."""
    held = decode_ops.scratch(_Poison(), "d64", 4, 64, "cpu")
    assert tuple(held.joint.shape) == (4, 64 + decode_ops.ROW_PAD) and held.joint.dtype == torch.float32
    assert held.arrivals.dtype == torch.int32 and held.arrivals.tolist() == [0] * 4 and not held.joint.any()


def test_a_cold_capture_never_registers_scratch_and_a_warm_capture_reuses_it(monkeypatch, builds):
    from contextlib import nullcontext

    state = _Sequence()
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    capturing = True
    cold = decode_ops.scratch(state, "descriptor", 2, 32, "cuda")
    assert state not in decode_ops._SCRATCH
    capturing = False
    eager = decode_ops.scratch(state, "descriptor", 2, 32, "cuda")
    assert eager is not cold
    capturing = True
    assert decode_ops.scratch(state, "descriptor", 2, 32, "cuda") is eager
    decode_ops.scratch(state, "another", 2, 32, "cuda")
    assert decode_ops._SCRATCH[state] == {"descriptor": eager}
    assert len(builds) == 3


def test_scratch_is_published_only_after_acceptance(monkeypatch, builds):
    from types import SimpleNamespace

    state = _Sequence()
    routes = SimpleNamespace(batch=1, write_heads=4, device="cpu")
    values = torch.empty(1, 1, 4, 32)
    monkeypatch.setattr(decode_ops, "validate_context", lambda *args: None)
    monkeypatch.setattr(decode_ops, "descriptor_of", lambda *args: "descriptor")

    def reject(*args, **kwargs):
        raise ValueError("refused")

    monkeypatch.setattr(decode_ops, "backing", reject)
    with pytest.raises(ValueError, match="refused"):
        decode_ops.decode_step(routes, values, state)
    assert not builds and state not in decode_ops._SCRATCH

    monkeypatch.setattr(decode_ops, "backing", lambda *args: object())
    monkeypatch.setattr(decode_ops, "build_launch", lambda *args: args[-1])
    monkeypatch.setattr(decode_ops, "step", reject)
    with pytest.raises(ValueError, match="refused"):
        decode_ops.decode_step(routes, values, state)
    assert len(builds) == 1 and state not in decode_ops._SCRATCH

    monkeypatch.setattr(decode_ops, "step", lambda held, **kwargs: held)
    first, _ = decode_ops.decode_step(routes, values, state)
    again, _ = decode_ops.decode_step(routes, values, state)
    assert first is again and len(builds) == 2
