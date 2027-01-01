# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""FSLA'S RUNNER: this tree's bench subjects as timed arms, built on central cells for the timing system, and the
executors its timing entries name (`timed`; `measure/BUILD.bazel`).

`arms(cell)` takes a central carry cell (a routing, a draw and the state it binds), a central layer cell (an input, and
the routing and gain its layer is built with) or a central decode cell (one step's routing at a stated density, its
values and the state it steps from) and returns a builder for every arm this checkout runs on it, or
refuses the cell by raising, always by a FACT of the cell or the binary and never by the cell's name:
- any cell, when the binary is an iteration build (its build record's `iteration` mark: a narrowed `--//:contract`, or
architectures
  other than the built set), or lacks an arm its tree declares (`arms.bzl`, as the graph generated its table): a narrowed
  binary carries a subset of the tree, and its own generated table is that subset, so the record is what refuses it;
- a cell of another kind.
`timed`, the timing entries' executor, calls it on the cell an entry names, and builds the arm its `params` name.
An arm is a subject that applies to the cell (`measure.subjects.applicable`, the cell's own facts) and whose kernel this
binary carries at the cell's shape. Only the requested arm is built. Building one proves, before anything is timed,
from a fact the device produces, that this binary carries the subject's family (its stamp entry; a path or a hash
cannot catch a stale binary), and refuses the arm by name when it does not. That `fsla` and the extension loaded from inside
the entry's bundle is the session's check (the bundle's `binds`).

Each arm returns a `fsla_devtools.timing.Timed` with the subject's launch and reset callbacks. The session
times the launch with the devtools stopwatch. Between calls it runs the reset outside the timed window to restore
only what changed, such as a carried state or a decode plane. The first call uses the state prepared at setup.
Each arm reports the cell facts, family stamp, device, torch and assembler. The timing session records the SM clock
(docs/guides/measurement.md).
"""
from __future__ import annotations

import dataclasses
import os
from functools import partial
from pathlib import Path

#: this tree -- a timing entry's bundle -- as it was imported, its links unresolved (a bundle's runfiles are links into
#: the tree that built them, and what it reads is the bundle's)
CHECKOUT = Path(os.path.abspath(__file__)).parents[1]


#: a warp's row: warpline's head and the entries its kernel declares (`common/stamp_rows.cuh`'s `entries_for`)
ROW_HEAD = 16
#: the scratch rows a stamped entry's first launch is bound to, before its call's own are sized
SCRATCH_ROWS = 1 << 25


def timed(cell, params):
    """A TIMING ENTRY'S EXECUTOR: the arm `params["arm"]` names, on the cell; a cell this tree runs no such arm on is
    refused, naming the arms it runs there. `params["stamp_level"]` is the stamp level of the call's descriptor
    (docs/specs/measurement/stamps.md): the same library, the arm an internal descriptor reaches -- its scratch rows bound
    before the subject's set-up launches, and the entry's `ready`, `prepare` and `collect` its rows and records (`_stamped`);
    a timing entry never sets it."""
    level = int(params.get("stamp_level", 0))
    offered = arms(cell, stamp_level=level)
    if params["arm"] not in offered:
        raise LookupError(f"{cell.name}: this tree runs no arm {params['arm']} there; it runs {sorted(offered)}")
    build = offered[params["arm"]]
    if not level:
        return build()
    ops = _bind_scratch()
    try:
        return _stamped(build())
    except BaseException:
        ops.fsla_trace_reset()
        raise


def _bind_scratch():
    """A stamped entry's scratch rows, bound before its first launch (the subject's set-up may launch): its call's rows are
    sized from what it launched."""
    import torch

    from fsla.ops._ext import extension

    ops = extension()
    rows = torch.zeros((SCRATCH_ROWS, 2), dtype=torch.int32, device="cuda")
    ops.fsla_trace_bind(rows)
    return ops


def _stamped(built):
    """A stamped entry's hooks for an instrumented run of its reps (`fsla_devtools.timing.reps`): `ready(reps)` sizes a rep's
    rows from the launches its warm-up made and allocates every rep's before the profiler's region; `prepare(i)` binds rep
    `i`'s; `collect` writes each rep's record of each launch where `warpline run --stamps` reads it (`fsla_trace_write`)."""
    import torch

    rows: list = []

    def launches() -> list[list[str]]:
        return [line.split() for line in torch.ops.fsla.fsla_trace_launches().splitlines()]

    def allocate(reps: int) -> None:
        size = sum(int(blocks) * int(warps) * (ROW_HEAD + int(cap)) for _, _, blocks, warps, cap in launches())
        rows[:] = [torch.zeros((size, 2), dtype=torch.int32, device="cuda") for _ in range(reps)]

    def bind(i: int) -> None:
        torch.ops.fsla.fsla_trace_bind(rows[i])

    def write_records(_out: str) -> None:
        try:
            for i, rep in enumerate(rows):
                host = rep.cpu()
                for j, _ in enumerate(launches()):
                    if not torch.ops.fsla.fsla_trace_write(host, j, f"rep{i:03d}.launch{j}", 0.0, 0.0):
                        raise RuntimeError("a stamped rep wrote no record: its reps run under `warpline run --stamps`")
        finally:
            torch.ops.fsla.fsla_trace_reset()

    return dataclasses.replace(built, ready=allocate, prepare=bind, collect=write_records)


def arms(data, stamp_level: int = 0) -> dict:
    """Every arm this checkout runs on a cell's data, each as a builder; raises to refuse the cell. `stamp_level`: the stamp
    level of the call's descriptor. A stamped op must bind every launch before the first runs."""
    from measure.subjects import SUBJECTS, applicable

    _refuse_an_iteration_binary()
    _refuse_a_partial_binary()
    if data.kind not in ("carry", "layer", "decode"):
        raise TypeError(f"fsla's runner takes a central carry, layer or decode cell, got a {data.kind} cell")
    out = {}
    for subject in SUBJECTS.values():
        if stamp_level and subject.level != "kernel":
            continue
        if subject.name in applicable(data) and _kernel_carried(subject.name, data, stamp_level):
            out[subject.name] = partial(_build, subject.name, data, stamp_level)
    return out


def _declared(family: str) -> tuple:
    """The arms this tree declares for `family`: the table the graph generated from the declaration
    (`bazel/arms.bzl`'s `arm_table`), which a timing entry's bundle lays out at `build/generated` (`bazel/defs.bzl`'s
    `timing_bundle`)."""
    import importlib.util

    path = CHECKOUT / "build" / "generated" / f"{family}_arms.py"
    if not path.is_file():
        raise RuntimeError(f"{path.relative_to(CHECKOUT)} is missing: the {family} family's declared arms are the graph's "
                           "table, which a timing bundle lays out (`bazel/defs.bzl`'s `timing_bundle`)")
    spec = importlib.util.spec_from_file_location(f"_{family}_arms", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ARMS


def _declared_families() -> list[str]:
    """The kernels this tree ships: `KERNELS` in `bazel/arms.bzl`, the one registry (a literal read by AST), each
    answering what the binary carries through its own op (`fsla_<family>_arms`)."""
    from tools.shipped_kernels import shipped_kernels

    return sorted(shipped_kernels(CHECKOUT))


def _build_config() -> dict:
    """The binary's own build record (`fsla_cu13/_build_config.py`, written by the build); empty when this binary has none."""
    try:
        from fsla_cu13._build_config import BUILD_CONFIG
    except ImportError:
        return {}
    return BUILD_CONFIG


def _refuse_an_iteration_binary() -> None:
    """A binary built under a non-default `--//:contract` (or other than the built architectures) is refused: its generated
    arm table is its own narrowed one, so the declared-against-built comparison below cannot see that it is partial."""
    record = _build_config()
    if not record:
        raise RuntimeError(
            "this binary carries no build record (fsla_cu13/_build_config.py), so it cannot state that it was built "
            "under the full contract; build the library (`bazel run //:library`)"
        )
    if record.get("iteration", True):
        raise RuntimeError(
            "this binary is an iteration build (its build record's `iteration` is set: a narrowed --//:contract or "
            "other architectures than the built set), a subset of the tree; measure a build under the full contract "
            "(`bazel run //:library`, no --//:contract)"
        )


def _carried(family: str) -> tuple:
    """The arms THIS BINARY carries for `family`, as its own op reports them (`fsla_<family>_arms`, the op the build's arm gate
    asks)."""
    from fsla.ops._ext import extension

    return tuple(tuple(int(x) for x in row) for row in getattr(extension(), f"fsla_{family}_arms")())


def _refuse_a_partial_binary() -> None:
    for family in _declared_families():
        declared = {tuple(int(x) for x in row) for row in _declared(family)}
        built = {tuple(int(x) for x in arm) for arm in _carried(family)}
        if declared - built:
            raise RuntimeError(f"this binary carries the {family} arms {sorted(built)} and lacks the declared arms "
                               f"{sorted(declared - built)}: a binary that lacks arms this tree declares (a stale or "
                               "hand-assembled build) measures a subset of the tree; rebuild it (`bazel run //:library`)")


def _kernel_carried(subject: str, spec, stamp_level: int = 0) -> bool:
    """Whether this binary carries the kernel `subject` launches at the cell's shape (the cell's own facts are
    `measure.subjects.applicable`'s)."""
    from fsla.ops import decode
    from measure.subjects import SUBJECTS

    if stamp_level and spec.kind == "layer":
        # Only the single-token producer forwards a stamp level to a descriptor.
        return subject == "kernel_produce_decode" and (stamp_level,) in _carried("produce_decode")
    if stamp_level and spec.kind == "carry":
        from hardware.registry import contexts

        if subject != "kernel_carry_plan":
            return False
        facts = {"levels": spec.routing.D, "d_v": spec.dv, "stamp": stamp_level}
        if not any(all(context.facts[k][0] <= v <= context.facts[k][1] for k, v in facts.items())
                   for context in contexts("prefill", internal=True)):
            return False
        return any(depth == spec.routing.D and stamp == stamp_level for depth, _, _, stamp in _carried("carry_plan"))
    if SUBJECTS[subject].kind == "decode" or SUBJECTS[subject].decodes:
        rows = {tuple(row) for row in decode.arms()}
        padded = [channels for channels, _depth, _stamp in rows if channels >= spec.dv]
        return bool(padded) and (min(padded), spec.routing.D, stamp_level) in rows
    return True


def _build(name: str, spec, stamp_level: int):
    """The subject `name` on the cell `spec`, handed to devtools' timing system as a launch, which times it with its stopwatch
    (`fsla_devtools.timing.stopwatch`: each call a CUDA graph replay, its GPU time, and a traced replay's kernel windows)."""
    from fsla_devtools.timing import Timed

    launch, cell = prepare_arm(name, spec, stamp_level)
    return Timed(launch=launch.call, built=cell, reset=launch.reset, outside_allocator=launch.outside_allocator)


def prepare_arm(name: str, spec, stamp_level: int = 0):
    """The admitted launch and facts before timing drops the setup-only input handles."""
    import torch

    from fsla.ops._ext import extension
    from hardware import registry
    from measure.forward_facts import prepare
    from measure.subjects import SUBJECTS

    subject = SUBJECTS[name]
    stamp = getattr(extension(), subject.stamp, None)
    if stamp is None:
        raise RuntimeError(f"this binary carries no {subject.stamp} entry, so it cannot state that it has {name}'s family")
    fx = _layer_fixture(spec) if spec.kind == "layer" else {"cell": spec}
    fx["stamp_level"] = stamp_level
    launch, facts = prepare(subject, fx)
    BUILD_CONFIG = _build_config()
    props = torch.cuda.get_device_properties(0)

    cell = {"cell": spec.name, "kind": spec.kind, "subject": name, "level": subject.level,
            "state": spec.state, "backing": spec.backing, "tokens": spec.tokens, "d_v": spec.dv,
            "widths": list(spec.routing.topology),
            "ptxas": BUILD_CONFIG.get("ptxas"),
            "family_stamp": int(stamp()), "device": torch.cuda.get_device_name(0),
            "sm": registry.device_arch(props.major, props.minor),
            "torch": torch.__version__}
    cell.update(facts)
    return launch, cell


def _layer_fixture(spec):
    from measure.cells.layer import build

    return build(spec)
