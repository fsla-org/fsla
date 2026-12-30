# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Seeded graph replays at the registered dimensions, separate from the slot-wise controlled fixtures.

These downstream diagnostics start at the producer's stored operands. They leave the producer comparison
to the matched floating and stored paths of tests/oracle/forward.py. The aggregate screen supplements the
slot-wise checks. A long decode checks the append from its actual entry state and the prefix's total mass.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from fsla.ops.produce import produce_decode, produce_prefill
from measure import forward_facts
from measure.cells import by_name
from measure.cells.layer import build
from measure.subjects import SUBJECTS
from measure.tests.test_forward_oracle import _reference, _replay
from tests.oracle.metrics import errors
from tests.oracle.tolerances import BF16_RTOL

#: Each paired control draws its own registered inputs. The largest grids use a bounded causal prefix.
_PROMPTS = (
    "layer-alt-entmax1.5-16x16x16x16-T65536-w2048-q4-h4-g4-s7401",
    "layer-dense-softmax-16x16x16x16-T65536-w2048-q4-h4-g4-s7401",
    "layer-alt-entmax1.5-16x16-T65536-w2048-q4-h4-g4-s7401",
    "layer-dense-softmax-16x16-T65536-w2048-q4-h4-g4-s7401",
)
_EXTREMES = (
    "layer-alt-entmax1.5-16x16x16x16-T65536-w2048-h4-g4-s7401",
    "layer-alt-entmax1.5-16x16x16x16-T65536-w2048-q16-h4-g4-s7401",
    "layer-alt-entmax1.5-32x32x32x32-T65536-w2048-q4-h4-g4-s7401",
    "layer-dense-softmax-32x32x32x32-T65536-w2048-q4-h4-g4-s7401",
    "layer-alt-entmax1.5-16x16x16x16-T1048576-w2048-q4-h4-g4-s7401",
)
_PREFIXES = (
    "layer-alt-entmax1.5-16x16x16x16-T1048576-w2048-q4-h4-g4-dec1-s7430",
    "layer-dense-softmax-16x16x16x16-T1048576-w2048-q4-h4-g4-dec1-s7430",
)
NUMERICAL_CASES = {f"{name}.{draw}": (name, draw) for name, draws in (
    ("layer_prefill_stateless", _PROMPTS + _EXTREMES),
    ("layer_prefill_retaining", _PROMPTS[:2]),
    ("layer_decode_populated", _PREFIXES),
) for draw in draws}


def _screen(actual, expected):
    record = errors(actual, expected)
    record["passed"] = not record["nonfinite"] and record["error_sq"] <= BF16_RTOL**2 * record["reference_sq"]
    return record


def _prefix_mass(layer, x):
    total = 0
    for block in x.split(16384, dim=1):
        routes, *_ = produce_prefill(block, layer.routing, layer._weights(block))
        _, writes = routes.dequantized()
        weight = 1
        for level in writes:
            weight = weight * level.double().sum(dim=-1)
        total = total + weight.sum(dim=1)
    return total


@torch.no_grad()
def _observe(name, draw):
    cell, subject = by_name(draw), SUBJECTS[name]
    fx = build(cell)
    layer = fx["layer"]
    states = []
    make = layer.new_state

    def allocate(*args, **kwargs):
        state = make(*args, **kwargs)
        states.append(state)
        return state

    with patch.object(layer, "new_state", allocate):
        launch, built = forward_facts.prepare(subject, fx)
    prefix = cell.tokens if subject.decodes else cell.context
    entry = states[0].materialize().double() if prefix else None
    actual = _replay(launch)
    x, = launch.inputs
    count = min(x.size(1), 128 if cell.routing.N > 65536 else 65536 // cell.B)
    tokens = x[:, :count].contiguous()
    produce = produce_decode if subject.decodes else produce_prefill
    operands = produce(tokens, layer.routing, layer._weights(tokens))
    y, state, _ = _reference(layer, operands, "op", entry, tokens=count)
    target = y[..., :layer.d_v].flatten(2) @ layer.state_dict()["o_proj.weight"].double().T
    raw = {"output": _screen(actual[:, :count], target)}
    if states:
        observed = states[0].materialize().double()
        raw["numerator"] = _screen(observed[..., :-1], state[..., :-1])
        raw["mass"] = _screen(observed[..., -1], state[..., -1])
    if prefix:
        expected = _prefix_mass(layer, fx["x"][:, :prefix])
        raw["prefix_mass"] = _screen(entry[..., -1].sum(dim=-1), expected)
    finite = bool(actual.isfinite().all())
    passed = finite and all(row["passed"] for row in raw.values())
    return {"status": "passed" if passed else "failed", "errors": raw, "built": built,
            "checked_output_tokens": count, "finite_whole_output": finite, "execution": "graph",
            "rule": {"relative_l2": BF16_RTOL, "zero_reference": "exact"},
            "reference": "stored factors and values through FP64 recurrence and logical output map"}


@pytest.mark.cuda
@pytest.mark.parametrize("case", sorted(NUMERICAL_CASES))
def test_seeded_graph(case: str) -> None:
    run_seeded_graph(case, NUMERICAL_CASES[case])


def run_seeded_graph(case: str, subject_cell: tuple[str, str]) -> None:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        result = _observe(*subject_cell)
    stream.synchronize()
    path = Path(os.environ["TEST_UNDECLARED_OUTPUTS_DIR"]) / f"{case}.json"
    path.write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
