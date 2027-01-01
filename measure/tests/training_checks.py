# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Phase-specific native replay and a separate compact stored-operand training comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from fsla_devtools.compare import allowances, slots_close

from measure.cells import by_name
from measure.provider import arms, prepare_arm
from measure.training import TrainingCall, phase_launch
from tests.oracle.layer_training import Call, training


def _capture(launch):
    for _ in range(3):
        launch.call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = launch.call()
    return graph, result


def _outputs(result, phase, targets):
    if phase == "forward":
        return {"output": result}
    keys = list(targets)
    if phase == "step":
        keys.insert(0, "output")
    return dict(zip(keys, result, strict=True))


@torch.no_grad()
def _difference(actual, eager):
    """Bound temporary storage even for a million tokens. Count differences without assuming a reduction order."""
    if actual.shape != eager.shape or actual.dtype != eager.dtype:
        raise AssertionError("replay changed output shape or dtype")
    different = 0
    maximum = 0.0
    for a, b in zip(actual.flatten().split(2**22), eager.flatten().split(2**22), strict=True):
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise AssertionError("nonfinite replay or eager output")
        different += int((a != b).sum())
        maximum = max(maximum, float((a.double() - b.double()).abs().max()))
    return dict(elements=actual.numel(), different=different, maximum_absolute=maximum)


def _replay(launch, built):
    """Exercise one captured graph on real, zero and restored inputs, keeping backward's saved forward."""
    graph, result = _capture(launch)
    phase = built["phase"]
    targets = built["gradient_targets"]
    captured = _outputs(result, phase, targets)

    # Forward receives x. Backward and step receive dy as their last input.
    operand = launch.inputs[-1].detach()
    original = operand.clone()
    diagnostics = {}
    previous_output = None

    try:
        for draw in ("original", "zero", "restored"):
            if draw == "zero":
                operand.zero_()
            elif draw == "restored":
                operand.copy_(original)

            graph.replay()
            eager = _outputs(launch.call(), phase, targets)
            diagnostics[draw] = {}
            for key, actual in captured.items():
                expected = eager[key].detach()
                diff = _difference(actual, expected)
                diagnostics[draw][key] = diff
                if phase == "forward":
                    # Biases can make an all-zero input produce a nonzero output. The replay must follow
                    # the new eager response more closely than the previous one.
                    if previous_output is not None:
                        stale = _difference(actual, previous_output)
                        if diff["maximum_absolute"] >= stale["maximum_absolute"]:
                            raise AssertionError(f"{draw}: forward replay did not follow the changed input")
                    previous_output = expected
                elif key != "output":
                    if draw == "zero" and (torch.count_nonzero(actual) or torch.count_nonzero(expected)):
                        raise AssertionError(f"{key}: nonzero gradient for zero cotangent")
                    if draw != "zero" and bool(torch.count_nonzero(actual)) != bool(torch.count_nonzero(expected)):
                        raise AssertionError(f"{key}: replay and eager disagree on a zero gradient")
            del eager
    finally:
        operand.copy_(original)
    return diagnostics


@torch.no_grad()
def _check(key, eager, replay, reference, cell):
    """Both calls must meet the same stored-operand rule. Their mutual bound follows by triangle inequality."""
    rule = training.slots[key]
    reports = {}
    for name, actual in (("eager", eager), ("replay", replay)):
        result = slots_close(actual, reference, rule=rule, what=key, cell=cell)
        reports[name] = dict(failed=result["failed"], worst=result["worst"])
    bound, _ = allowances(reference, rule, cell)
    mutual = int(((eager.double() - replay.double()).abs() > 2 * bound).sum())
    return dict(**reports, mutual_failed=mutual, passed=not mutual and not any(r["failed"] for r in reports.values()))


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
    launch = phase_launch(data, phase)
    graph, result = _capture(launch)
    graph.replay()
    replay = _outputs(result, phase, data.targets())
    if phase == "backward":
        replay["output"] = launch.outputs[0]
    errors = {key: _check(key, got[key], actual, reference[key], cells.get(key)) for key, actual in replay.items()}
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
            if arm not in arms(spec):
                raise ValueError(f"{arm} unavailable for {args.name}")
            launch, built = prepare_arm(arm, spec)
            report.update(built=built)
            report.update(repeatability=_replay(launch, built), replay=True, finite_full=True)
            del launch
            report.update(_probe(spec, args.phase))
        except (ValueError, RuntimeError, AssertionError) as exc:
            report.update(passed=False, reason=f"{type(exc).__name__}: {exc}")
    args.json.write_text(json.dumps(report, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
