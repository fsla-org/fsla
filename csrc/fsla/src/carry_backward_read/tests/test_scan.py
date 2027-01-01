# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Replay identity, exact additive gradients and structural destination membership."""
from __future__ import annotations

import pytest
import torch

import fsla
from fsla.operands.factors import RouteFactors
from fsla.operands.masks import PREFILL, Masks, density_of_masks, pack_tokens
from fsla.ops import backward
from fsla.ops.carry import carry
from fsla.ops.produce import Produced
from fsla.topology import Topology
from measure.cells.decode import seed
from tests.descriptors import call_descriptor

pytestmark = pytest.mark.cuda


def _example(widths, channels, terms=1, tokens=64):
    topology = Topology(widths)
    read = [torch.ones(1, tokens, terms, w, device="cuda") for w in widths]
    if len(widths) > 1:
        for term in range(terms):
            read[0][:, :, term] *= 2 ** (term % 3)
    write = []
    for level, width in enumerate(widths):
        idx = torch.arange(tokens * width, device="cuda").reshape(1, tokens, 1, width)
        raw = ((idx * (level + 3) + 5 * level) % 251 + 1).float()
        raw[..., -1] = 255
        write.append(raw / 255)
    routes = RouteFactors.from_levels(topology, read, write)
    values = torch.full((1, tokens, 1, channels), 0.25, device="cuda", dtype=torch.bfloat16)
    masks, density = fsla.masks_and_density(routes)
    return Produced(routes, values, masks, density, None, None, None)


def _state(made, order):
    channels = made.values.shape[-1]
    state = fsla.dense_state(made.routes.topology, batch=1, write_heads=1, d_v=channels, device="cuda", order=order)
    entry = torch.zeros(*state.shape, device="cuda")
    entry[..., 0] = 0.5
    entry[..., channels - 1] = -0.25
    entry[..., -1] = 2
    seed(state, entry)
    return state


def _bind(made, logical, state, order):
    values = made.values
    dn = torch.zeros_like(values.transpose(1, 2).contiguous(), dtype=torch.float32)
    dd = torch.zeros_like(dn[..., 0].contiguous())
    dn[:, :, :logical, 0] = 2
    dn[:, :, :logical, -1] = -1
    dd[:, :, :logical] = -0.5
    dr = [torch.full_like(level.data, 3.0, dtype=torch.float32) for level in made.routes.read]
    run = backward.bind_carry_backward_read(made, dn, dd, dr, state, order=order, logical_tokens=logical)
    return run, dr


def _replay(made, order, logical):
    routes = made.routes
    initial = _state(made, order)
    forward = initial.clone()
    carry(routes, made.values, made.masks, made.density,
          call_descriptor(routes, made.values, initial, serving="carry"),
          state_in=initial._plane, state_out=forward._plane)
    run, dr = _bind(made, logical, initial, order)
    run()
    assert torch.equal(initial._plane, forward._plane)
    return dr


def test_one_cta_replay():
    made = _example((16,), 32)
    dr, = _replay(made, (0,), 64)
    assert torch.equal(dr, torch.full_like(dr, 3.25))
    for plane in _replay(_example((16, 16), 32), (0, 1), 64):
        assert torch.equal(plane, torch.full_like(plane, 7.0))


@pytest.mark.parametrize(("widths", "channels", "terms"), [
    ((16, 16), 8, 3),
    ((32, 32), 40, 2),
    ((32, 16), 64, 16),
    ((16, 16, 16), 72, 3),
    ((16, 16, 16, 16), 128, 1),
])
def test_channel_slices_mass_once_and_distinct_terms(widths, channels, terms):
    made = _example(widths, channels, terms)
    dr = _replay(made, tuple(reversed(range(len(widths)))), 64)
    for level, (width, plane) in enumerate(zip(widths, dr, strict=True)):
        for term in range(terms):
            gain = 2 ** (term % 3) if level else 1
            expected = 3 + 0.25 * (made.routes.topology.N // width) * gain
            assert torch.equal(plane[:, term], torch.full_like(plane[:, term], expected))


def test_whole_window_shared_digit_rows_preserve_leaf_offsets():
    made = _example((16, 16, 16), 64, tokens=4096)
    order = (2, 1, 0)
    masks, density = fsla.masks_and_density(made.routes, dense=((False,) * 3, (True,) * 3))
    shared = Produced(made.routes, made.values, masks, density, None, None, None)
    states = []
    for case in (made, shared):
        initial = _state(case, order)
        run, _ = _bind(case, 4096, initial, order)
        run()
        states.append(initial._plane)
    assert torch.equal(*states)
    _replay(shared, order, 4096)


def test_secondary_groups_preserve_structural_support():
    made = _example((16, 16), 64)
    live = torch.ones((1, 64, 1, 16), dtype=torch.bool, device="cuda")
    # Distinct masks in each quartet, including one supported zero-valued byte.
    row = torch.arange(64, device="cuda")[:, None]
    bit = torch.arange(4, device="cuda")
    for group in range(4):
        live[0, :, 0, 4 * group:4 * group + 4] = (((row + group) >> bit) & 1).bool()
    live[..., 0] = True
    live[:, 61:] = False
    secondary = made.routes.read[1].data
    secondary.masked_fill_(~live.transpose(1, 2), 0)
    secondary[..., 0] = 0
    for block in (*made.routes.read, *made.routes.write):
        block.data[:, :, 61:] = 0
        block.scale[:, :, 61:] = 0
    made.values[:, 61:] = 0
    masks = Masks(PREFILL, ((None, pack_tokens(live)),), (None, None))
    active = Produced(made.routes, made.values, masks, density_of_masks(made.routes, masks), None, None, None)
    first, second = _replay(active, (0, 1), 61)
    expected = 3.0 + 4.0 * live.transpose(1, 2).float()
    assert torch.equal(second, expected)
    nonzero = (secondary != 0).sum(dim=-1, keepdim=True)
    assert torch.equal(first, (3.0 + 0.25 * nonzero.float()).expand_as(first))


def test_live_zero_and_inactive_neighbor():
    made = _example((16,), 64, tokens=256)
    # Both stored bytes are immaterial for this derivative. Only the first zero is active.
    made.routes.read[0].data[..., :2] = 0
    live = torch.ones((1, 256, 1, 16), device="cuda", dtype=torch.bool)
    live[..., 1] = False
    # Exercise all sixteen vector and partial-scalar cases within each warp.
    nibble = torch.arange(256, device="cuda")[:, None] >> torch.arange(4, device="cuda")
    live[0, :, 0, 4:8] = (nibble & 1).bool()
    made.routes.read[0].data[0, 0, :, 4:8].masked_fill_(~live[0, :, 0, 4:8], 0)
    live[:, 251:] = False
    for block in (*made.routes.read, *made.routes.write):
        block.data[:, :, 251:] = 0
        block.scale[:, :, 251:] = 0
    made.values[:, 251:] = 0
    masks = Masks(PREFILL, ((pack_tokens(live),),), (None,))
    active = Produced(made.routes, made.values, masks, density_of_masks(made.routes, masks), None, None, None)
    dr, = _replay(active, (0,), 251)
    expected = 3.0 + live.transpose(1, 2).float() * 0.25
    assert torch.equal(dr, expected)


def test_stateless_first_window_and_tail():
    made = _example((16,), 32, tokens=4160)
    made.routes.write[0].data.fill_(255)
    run, (dr,) = _bind(made, 4160, None, (0,))
    run()
    expected = torch.full_like(dr, 3)
    expected[:, :, 4096:] -= 1024
    assert torch.equal(dr, expected)
