# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Phase-specific native replay and a separate compact stored-operand training comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from fsla_devtools.compare import assert_slots_close

from measure.cells import by_name
from measure.provider import timed
from measure.training import TrainingCall
from tests.oracle.layer_training import Call, training


def _replay(entry):
    """Check the exact public phase and its saved-forward lifetime on the full measured cell."""
    for _ in range(3):
        entry.launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = entry.launch()
    for _ in range(2):
        graph.replay()
        expected = entry.launch()
        pairs = [(result, expected)] if isinstance(result, torch.Tensor) else zip(result, expected, strict=True)
        for actual, eager in pairs:
            if not torch.isfinite(actual).all() or not torch.equal(actual, eager):
                raise AssertionError("nonfinite or inconsistent eager and replay results")


def _probe(spec, phase):
    """Sample early, middle and late inputs as a short causal sequence. This is representative evidence."""
    full = training.prepare(spec, {}).data
    n = spec.tokens
    rows = sorted({0, min(n - 1, 63), min(n - 1, 64), n // 2, n - 1})
    data = TrainingCall(full.layer, full.x[:, rows].detach().requires_grad_(), full.dy[:, rows])
    del full
    call = Call(data)
    got = training.subject(call)
    reference, cells = training.reference(call)
    errors = {}
    for key in (["output"] if phase == "forward" else list(got)):
        try:
            assert_slots_close(got[key], reference[key], rule=training.slots[key], what=key, cell=cells.get(key))
        except AssertionError as exc:
            errors[key] = dict(passed=False, reason=str(exc))
        else:
            errors[key] = dict(passed=True)
    return dict(rows=rows, coverage="compact stored-operand sequence", errors=errors,
                passed=all(check["passed"] for check in errors.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("phase", choices=("step", "forward", "backward"))
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    spec = by_name(args.name)
    arm = f"layer_training_{args.phase}_stateless"
    bundle = json.loads(Path("measure/bundle.bundle.json").read_text())
    report = dict(schema="training-check/v1", subject=arm, cell=args.name,
                  bundle={k: bundle[k] for k in ("digest", "environment")},
                  device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda)
    with torch.cuda.stream(torch.cuda.Stream()):
        try:
            entry = timed(spec, {"arm": arm, "scope": "layer"})
            report.update(built=entry.built)
            _replay(entry)
            del entry
            report.update(replay=True, finite_full=True)
            report.update(_probe(spec, args.phase))
        except (ValueError, RuntimeError, AssertionError) as exc:
            report.update(passed=False, reason=f"{type(exc).__name__}: {exc}")
    args.json.write_text(json.dumps(report, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
