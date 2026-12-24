"""A kernel's measurements over its cells (bazel/measurements.bzl, bazel/floor.bzl), as the macros make them: every profiled
session of a cell named by its identity, the kernel's package and the cell, and no kernel's name declared in the measurements'
Starlark (warpline reads the kernel a session is of from what ran).

See docs/guides/floors.md#a-kernels-measurements.
"""
from __future__ import annotations

import ast
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

#: the measurements' Starlark: the macros that make a kernel's measurements
MACROS = ("bazel/measurements.bzl", "bazel/floor.bzl")

#: what a kernel's name holds and no measurement declaration does: its namespace's detail, its build tag, its stamp level's
#: template argument
SYMBOL_PARTS = ("::detail::", "BuildTag<", "@stamp@")


def tree(path: str) -> ast.Module:
    return ast.parse((ROOT / path).read_text())


def function(path: str, name: str) -> ast.FunctionDef:
    for node in tree(path).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{path} defines no {name}")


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


@pytest.mark.parametrize("path", MACROS)
def test_no_measurement_declaration_holds_a_kernels_name(path):
    text = (ROOT / path).read_text()
    assert not [part for part in SYMBOL_PARTS if part in text], f"{path} holds a kernel's name"


def _target_rules():
    def fail(reason):
        raise ValueError(reason)

    return runpy.run_path(str(ROOT / "bazel/kernel_targets.bzl"), init_globals={"fail": fail})


def _check_target(name, action, arm="", family=""):
    _target_rules()["check_kernel_target"](name, action, arm, "csrc/fsla/src/" + family)


@pytest.mark.parametrize(("family", "subject", "suite"), [
    ("produce_decode", "kernel_produce_decode", "time_breakdown"),
    ("produce_prefill", "kernel_produce_prefill", "time_sweep_length"),
    ("carry_plan", "kernel_carry_plan", "time"),
    ("carry", "kernel_carry_fold", "time_fold"),
    ("carry", "prepared_carry_fold", "time_fold_prepared"),
    ("intra", "kernel_intra", "time"),
])
def test_timing_target_names_the_measured_boundary(family, subject, suite):
    _check_target(suite, "time", subject, family)


def test_a_fold_cannot_claim_a_complete_carry_or_a_different_scope():
    _check_target("inspect_fold", "inspect", "kernel_carry_fold", "carry")
    _check_target("oracle_fold", "oracle")
    with pytest.raises(ValueError, match="time_fold"):
        _check_target("time", "time", "kernel_carry_fold", "carry")
    with pytest.raises(ValueError, match="time_fold_prepared"):
        _check_target("time_fold", "time", "prepared_carry_fold", "carry")
    with pytest.raises(ValueError, match="isolated"):
        _check_target("inspect_fold", "inspect", "prepared_carry_fold", "carry")
    with pytest.raises(ValueError, match="cannot measure"):
        _check_target("time", "time", "kernel_carry_plan", "decode")


@pytest.mark.parametrize(("family", "arm", "name"), [
    ("intra", "kernel_intra", "time"),
    ("carry", "kernel_carry_fold", "time_fold"),
])
def test_climb_is_a_separate_strict_subset_of_one_canonical_suite(family, arm, name):
    suites = _target_rules()["timing_suites"]
    cells = ["small", "medium", "large"]
    args = name, arm, "csrc/fsla/src/" + family, cells
    assert suites(*args, []) == {name: cells}
    selected = ["large", "small"]
    assert suites(*args, selected) == {name: cells, name + "_climb": selected}
    with pytest.raises(ValueError, match="outside"):
        suites(*args, ["other"])
    with pytest.raises(ValueError, match="smaller"):
        suites(*args, cells[::-1])
    with pytest.raises(ValueError, match="only a canonical suite"):
        suites(name + "_breakdown", *args[1:], selected)
