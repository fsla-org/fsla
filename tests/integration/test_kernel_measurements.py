"""A kernel's measurements over its cells (bazel/measurements.bzl, bazel/floor.bzl), as the kernels' BUILD files declare them
and the graph expands them: ONE cells list a kernel, which its timing, its floors, its profiled sessions and its run floors all
take; ONE timing session whose members are the kernel's subject on every cell, in the cells' order, stored at the label the
kernel's `:time` always had; every profiled session of a cell named by its identity, the kernel's package and the cell, and no
kernel's name declared anywhere in a kernel's measurements (warpline reads the kernel a session is of from what ran).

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

#: the measurement macros of a kernel, each over the kernel's one cells list
MEASUREMENTS = ("kernel_time", "kernel_floor", "kernel_inspect", "kernel_run_floor")

#: the measurements' Starlark: the macros that make a kernel's measurements
MACROS = ("bazel/measurements.bzl", "bazel/floor.bzl")

#: what a kernel's name holds and no measurement declaration does: its namespace's detail, its build tag, its stamp level's
#: template argument
SYMBOL_PARTS = ("::detail::", "BuildTag<", "@stamp@")


def tree(path: str) -> ast.Module:
    return ast.parse((ROOT / path).read_text())


def build(kernel: str) -> str:
    return f"csrc/fsla/src/{kernel}/BUILD.bazel"


def calls(kernel: str) -> dict[str, dict[str, ast.expr]]:
    """The kernel's BUILD file's top-level calls by their function's name, each its keyword arguments."""
    out = {}
    for node in tree(build(kernel)).body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
            out[node.value.func.id] = {k.arg: k.value for k in node.value.keywords}
    return out


def constant(kernel: str, name: str):
    """A module-level constant of the kernel's BUILD file, as its literal."""
    for node in tree(build(kernel)).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{kernel}'s BUILD file has no {name}")


def function(path: str, name: str) -> ast.FunctionDef:
    for node in tree(path).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{path} defines no {name}")


@pytest.mark.parametrize("kernel", KERNELS)
def test_every_measurement_of_a_kernel_is_over_its_one_cells_list(kernel):
    cells = constant(kernel, "_CELLS")
    assert len(cells) > 1 and len(set(cells)) == len(cells)
    found = calls(kernel)
    for macro in MEASUREMENTS:
        assert ast.unparse(found[macro]["cells"]) == "_CELLS", f"{kernel}'s {macro} is over its `_CELLS`"
    assert ast.unparse(found["kernel_inspect"]["package"]) == "package_name()"


def test_a_cells_sessions_are_named_by_the_kernels_package_and_the_cell_and_by_no_kernel():
    identity = function(MACROS[0], "session_identity")
    assert ast.unparse(identity.body[-1]) == "return '%s@%s' % (package, cell)"
    sessions = [n for n in ast.walk(function(MACROS[0], "_cell_sessions"))
                if isinstance(n, ast.Call) and ast.unparse(n.func) == "warpline_session"]
    assert sessions, "a cell's sessions are warpline sessions"
    for call in sessions:
        given = {k.arg: ast.unparse(k.value) for k in call.keywords}
        assert given.get("identity") == "identity", "every session of a cell names the cell's identity"
        assert "kernel" not in given and "place" not in given, "no session names its kernel: warpline reads it from what ran"


@pytest.mark.parametrize("path", [build(k) for k in KERNELS] + list(MACROS))
def test_no_measurement_declaration_holds_a_kernels_name(path):
    text = (ROOT / path).read_text()
    assert not [part for part in SYMBOL_PARTS if part in text], f"{path} holds a kernel's name"


@pytest.mark.parametrize("kernel", KERNELS)
def test_the_timing_is_one_session_of_every_cell_stored_at_the_kernels_time(kernel):
    cells = constant(kernel, "_CELLS")
    arm = constant(kernel, "_ARM")
    session = json.loads((ROOT / "csrc/fsla/src" / kernel / "time.program.session.json").read_text())
    assert session["mode"] == "session"
    #: the record's label is the one `:time` always had: the records stored under it stay the kernel's
    assert session["label"] == f"@fsla//csrc/fsla/src/{kernel}:time"
    assert session["session"] == f"//csrc/fsla/src/{kernel}:time"
    #: a member a cell, in the cells' order: the first is the central cell the unsuffixed names are of
    assert session["entries"] == [f"_main/measure/{arm}_{cell}.entry.json" for cell in cells]
