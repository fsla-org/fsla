"""A kernel's measurements over its cells (bazel/measurements.bzl's `kernel_time`, bazel/floor.bzl's `kernel_floor`), as the
kernels' BUILD files declare them and the graph expands them: ONE timing session whose members are the kernel's subject on
every cell, in the cells' order, stored at the label the kernel's `:time` always had; the floors over the same cells; the
profiled sessions and the run's floor on the first cell.

See docs/guides/floors.md#a-kernels-measurements.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

#: the kernels whose measurements are declared over many cells, each its package under csrc/fsla/src/
KERNELS = ["carry", "carry_plan"]


def calls(kernel: str) -> dict[str, dict[str, ast.expr]]:
    """The kernel's BUILD file's measurement calls by their function's name, each its keyword arguments."""
    tree = ast.parse((ROOT / "csrc/fsla/src" / kernel / "BUILD.bazel").read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
            out[node.value.func.id] = {k.arg: k.value for k in node.value.keywords}
    return out


def constant(kernel: str, name: str):
    """A module-level constant of the kernel's BUILD file, as its literal."""
    tree = ast.parse((ROOT / "csrc/fsla/src" / kernel / "BUILD.bazel").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{kernel}'s BUILD file has no {name}")


def manifest(kernel: str) -> dict:
    """The kernel's timing session's program manifest (`:time.program`, devtools' `device_session`), as the graph wrote it."""
    return json.loads((ROOT / "csrc/fsla/src" / kernel / "time.program.session.json").read_text())


@pytest.mark.parametrize("kernel", KERNELS)
def test_the_time_and_the_floors_are_over_the_same_cells_and_the_profiled_runs_on_the_first(kernel):
    cells = constant(kernel, "_CELLS")
    assert len(cells) > 1 and len(set(cells)) == len(cells)
    found = calls(kernel)
    for macro in ("kernel_time", "kernel_floor"):
        assert ast.unparse(found[macro]["cells"]) == "_CELLS", f"{kernel}'s {macro} is over its `_CELLS`"
    for macro in ("kernel_inspect", "kernel_run_floor"):
        assert ast.unparse(found[macro]["cell"]) == "_CELLS[0]", f"{kernel}'s {macro} is on its first cell"
    assert ast.unparse(found["kernel_time"]["name"]) == "'time'" and ast.unparse(found["kernel_floor"]["name"]) == "'floor'"


@pytest.mark.parametrize("kernel", KERNELS)
def test_the_timing_is_one_session_of_every_cell_stored_at_the_kernels_time(kernel):
    cells = constant(kernel, "_CELLS")
    arm = constant(kernel, "_ARM")
    session = manifest(kernel)
    assert session["mode"] == "session"
    #: the record's label is the one `:time` always had: the records stored under it stay the kernel's
    assert session["label"] == f"@fsla//csrc/fsla/src/{kernel}:time"
    assert session["session"] == f"//csrc/fsla/src/{kernel}:time"
    #: a member a cell, in the cells' order: the first is the central cell the unsuffixed names are of
    assert session["entries"] == [f"_main/measure/{arm}_{cell}.entry.json" for cell in cells]
