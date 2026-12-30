# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The operands and outputs shared by the forward comparisons."""
from __future__ import annotations

import dataclasses

import pytest
import torch

from csrc.fsla.src.decode.tests import oracle_pair as decode
from fsla.operands.masks import density_of_masks
from hardware.kernels.prefill.tests import oracle_pair as prefill
from measure.cells import by_name, realize
from measure.cells.decode import steps, topology
from tests.oracle import forward


def _call(monkeypatch):
    cell = dataclasses.replace(by_name("carry-dense-64x64-T12288-carried-s7601"), tokens=128)
    drawn = realize(cell, device="cpu")
    monkeypatch.setattr(forward, "realize", lambda _: drawn)
    monkeypatch.setattr(forward, "window_of", lambda: 64)
    return forward.prepare(cell, {}), drawn


def test_same_stored_entry_and_values_for_both_fp64_paths(monkeypatch):
    call, drawn = _call(monkeypatch)
    assert not torch.equal(call.entry, drawn.entry.reshape(call.entry.shape).double())
    original = forward.recurrence
    used = []

    def observe(v, *args, entry, **kwargs):
        used.append((v, entry))
        return original(v, *args, entry=entry, **kwargs)

    monkeypatch.setattr(forward, "recurrence", observe)
    forward.fp64_producer_fp64_recurrence(call)
    forward.gpu_producer_fp64_recurrence(call)
    for values, entry in used[:2]:
        assert entry is call.entry and torch.equal(values, call.values.double())
    a, b = forward._op_state(call), forward._op_state(call)
    a._plane.zero_()
    assert torch.equal(b.materialize().double(), call.entry)


def test_chained_calls_take_the_original_rows_and_local_density(monkeypatch):
    call, _ = _call(monkeypatch)
    part = slice(64, 128)
    routes, values, masks, density = forward._segment(call, part)
    assert torch.equal(values, call.values[:, part])
    assert torch.equal(density, density_of_masks(routes, masks))
    assert density.shape == (call.cell.B, call.cell.H, routes.read_terms + 1, routes.topology.D)
    for a, b in zip(routes.read + routes.write, call.routes.read + call.routes.write, strict=True):
        assert torch.equal(a.data, b.data[:, :, part])
        assert torch.equal(a.scale, b.scale[:, :, part])
    for override in ({"context": 64}, {"decode_steps": 1}):
        with pytest.raises(ValueError, match="without a prefix"):
            forward.prepare(dataclasses.replace(call.cell, **override), {})


def test_retaining_readout_is_a_distinct_graded_slot(monkeypatch):
    call, _ = _call(monkeypatch)
    monkeypatch.setattr(prefill, "operands", lambda _: (call.routes, call.values, call.masks, call.density))
    monkeypatch.setattr(prefill, "entry_of", lambda *_: None)
    monkeypatch.setattr(prefill.fsla, "prefill", lambda *args, state: (int(state is not None), state))
    got = prefill.subject(prefill.Call(call.cell, False))
    assert got["y"] == 0 and got["stateful_y"] == 1
    assert prefill.prefill.slots["stateful_y"] is prefill.prefill.slots["y"]


def test_decode_reference_preserves_fp64_readout():
    cell = by_name("decode-alt-k4-64x64-carried-h2-s7202")
    seq, state = steps(cell, device="cpu")
    call = decode.Call(topology(cell), seq, state, state.materialize().double())
    result, _ = decode.reference(call)
    assert result["y"].dtype == torch.float64
    assert not torch.equal(result["y"], result["y"].float().double())


@pytest.mark.parametrize("fraction", [0.0, 0.5])
def test_reference_encoding_changes_only_the_factors(monkeypatch, fraction: float) -> None:
    monkeypatch.setattr(forward, "window_of", lambda: 64)
    v = torch.tensor([1.0000001, -2.25], dtype=torch.float64).view(1, 2, 1, 1)
    levels = torch.tensor([[1.0, fraction], [0.0, 1.0]], dtype=torch.float64).view(1, 2, 1, 2)
    read, write = (levels * 2,), (levels * 4,)
    encoded = forward.fsla.RouteFactors.from_levels(forward.fsla.Topology((2,)), read, write)
    entry = torch.ones(1, 1, 2, 2, dtype=torch.float64)
    call = forward.Call(cell=None, routes=None, values=v.bfloat16(), masks=None, density=None, entry=entry,
                        entry_plane=None, floating=(v, read, write), reference_routes=encoded)
    a, _ = forward.fp64_producer_fp64_recurrence(call)
    q, _ = forward.encoded_producer_fp64_recurrence(call)
    reconstructed = levels.clone()
    if fraction:
        reconstructed[..., 0, 0, 1] = torch.tensor(128 / 255, dtype=torch.float32)
    expected = forward.recurrence(v, (reconstructed * 2,), (reconstructed * 4,), (2,), entry=entry)
    torch.testing.assert_close(q["state"], expected.state, rtol=0, atol=0)
    assert torch.equal(q["mass"], expected.mass)
    assert torch.equal(q["y"], expected.y())
    for field in ("y", "mass", "state_values", "state_mass"):
        assert torch.equal(a[field], q[field]) == (fraction == 0)
