# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Repeated stored-state handoffs with independent FP64 prefixes and production decode probes."""
from __future__ import annotations

import torch

import fsla
from fsla.ops.carry import carry
from tests.descriptors import call_descriptor
from tests.oracle.chunked import recurrence
from tests.oracle.metrics import errors

WIDTH = 16
STEP = 1024
STEPS = 64
SEED = 7401
LIMIT = 0.01


def _screen(actual, expected):
    metrics = errors(actual, expected)
    metrics["passed"] = not metrics["nonfinite"] and metrics["error_sq"] <= LIMIT ** 2 * metrics["reference_sq"]
    return metrics


def _inputs(controlled, device):
    # Match the projected linear-attention fixture's BF16 draws and [input, output] weight order.
    if controlled:
        unit = torch.ones(1, STEP * STEPS, 1, WIDTH, device=device, dtype=torch.bfloat16)
        return unit, unit * 1.125, unit
    draw = dict(device=device, generator=torch.Generator(device=device).manual_seed(SEED + 1))
    x = torch.randn(1, STEP * STEPS, 32, **draw).bfloat16()
    q, k, v = ((x @ (torch.randn(32, WIDTH, **draw) * 32 ** -0.5).bfloat16()).unsqueeze(2) for _ in range(3))
    return torch.nn.functional.elu(q) + 1, torch.nn.functional.elu(k) + 1, v


def _components(actual, expected):
    return {"numerator": _screen(actual[..., :-1], expected[..., :-1]),
            "running_keys": _screen(actual[..., -1], expected[..., -1])}


@torch.no_grad()
def stress(controlled):
    """Grade fold and decode against the same stored operands. Never restart FP64 from a rounded state."""
    topology = fsla.Topology.opaque((WIDTH,))
    state = fsla.dense_state(topology, batch=1, write_heads=1, d_v=WIDTH, device="cuda")
    q, k, v = _inputs(controlled, "cuda")
    reference = None
    boundaries = []

    for i in range(STEPS):
        span = slice(i * STEP, (i + 1) * STEP)
        routes = fsla.RouteFactors.from_levels(topology, (q[:, span],), (k[:, span],))
        values = v[:, span]
        if i == STEPS - 1:
            probe = state.clone()
        descriptor = call_descriptor(routes, values, state, serving="carry")
        carry(routes, values, *fsla.masks_and_density(routes), descriptor, state_in=state._plane, state_out=state._plane)
        read, write = routes.dequantized()
        expected = recurrence(values, read, write, topology.widths, entry=reference)
        reference = expected.state
        boundaries.append(_components(state.materialize(), reference))
    if controlled:
        assert reference[..., -1].eq(73728).all()

    # Replay just the final range as decode from the penultimate fold. The terminal fold stays independent.
    rows = []
    for j in range((STEPS - 1) * STEP, STEPS * STEP):
        routes = fsla.RouteFactors.from_levels(topology, (q[:, j:j + 1],), (k[:, j:j + 1],), decode=True)
        row, updated = fsla.decode_step(routes, v[:, j:j + 1], probe)
        assert updated is probe
        rows.append(row.clone())
    y = torch.cat(rows, 1)
    checks = dict(boundaries[-1], output=_screen(y, expected.y()), late=_screen(y[:, -64:], expected.y()[:, -64:]))

    one = torch.ones_like(q[:, :1])
    routes = fsla.RouteFactors.from_levels(topology, (one,), (one,), decode=True)
    got, updated = fsla.decode_step(routes, one, state)
    assert updated is state
    expected = recurrence(one, (one,), (one,), topology.widths, entry=reference)
    checks["next_output"] = _screen(got, expected.y())
    checks.update({"next_" + k: v for k, v in _components(state.materialize(), expected.state).items()})

    passed = all(m["passed"] for parts in [*boundaries, checks] for m in parts.values())
    return {"status": "passed" if passed else "failed", "errors": checks, "boundaries": boundaries,
            "rule": {"relative_l2": LIMIT, "zero_norm": "exact"}, "exact_checks": True,
            "built": {"scope": "fold_and_decode", "tokens": STEP * STEPS, "segments": [STEP] * STEPS,
                      "output": "decode_from_penultimate_fold", "output_tokens": STEP, "late_tokens": 64,
                      "reference": "stored_operands_fp64", "seed": SEED, "draw_seed": SEED + 1,
                      "controlled": controlled, "batch": 1, "heads": 1, "widths": list(topology.widths), "d_v": WIDTH}}
