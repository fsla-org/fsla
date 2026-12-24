# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""This tree's timing entries and diff sides (`measure/entries.bzl`), evaluated here over the central cells' fields as
Bazel evaluates them (the macro file is Starlark that reads as Python once its `load` lines are dropped): every subject
of the roster on every cell of its kind it takes, each a label of its arm and cell; each diff surface on the cells of its
kind and tier, the backward's under its retained-state budget. No GPU: nothing is built."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from fsla_devtools.cells import cell, facts

from measure.forward_facts import oracle_requirement
from measure.subjects import SUBJECTS
from tests.oracle import sides

MACROS = Path(__file__).resolve().parents[2] / "measure" / "entries.bzl"


def evaluate() -> tuple[dict, list[dict], list[dict]]:
    """The macro file's namespace, and what its two macros declare (each call's arguments)."""
    entries, diff_sides = [], []
    namespace = {"CELLS": facts(), "json": SimpleNamespace(encode=json.dumps), "timing_entry": lambda **kw: entries.append(kw),
                 "diff_side": lambda **kw: diff_sides.append(kw)}
    source = "\n".join(line for line in MACROS.read_text().splitlines() if not line.startswith("load("))
    exec(compile(source, str(MACROS), "exec"), namespace)  # noqa: S102 -- the tree's own macro file
    namespace["timing_entries"]()
    namespace["diff_sides"]()
    return namespace, entries, diff_sides


def test_every_subject_is_one_entry_on_every_cell_of_its_kind_it_takes():
    _namespace, entries, _sides = evaluate()
    for entry in entries:
        params = json.loads(entry["params"])
        assert params["scope"] == SUBJECTS[params["arm"]].level
        assert params["scope"] in {"kernel", "prepared", "op", "projected", "layer"}
    declared = {(json.loads(e["params"])["arm"], e["cells"][0].removeprefix("@fsla_cells//:")) for e in entries}
    for arm, name in declared:
        plan = oracle_requirement(SUBJECTS[arm], cell(name))
        assert plan["target"] and plan["status"] == "unverified"
        assert (plan["subject"], plan["cell"]) == (arm, name)
    for name, subject in SUBJECTS.items():
        wanted = {c for c, f in facts().items() if f["kind"] == subject.kind
                  and (not subject.decodes or f["decode_steps"] > 0) and (f["context"] > 0) == subject.continues}
        assert {c for arm, c in declared if arm == name} == wanted, name
    assert all(e["name"] == f"{json.loads(e['params'])['arm']}_{e['cells'][0].removeprefix('@fsla_cells//:')}"
               for e in entries)
    assert all(e["executor"] == "measure.provider:timed" for e in entries)


def test_each_surface_is_a_side_of_an_existing_executor_and_the_backward_admits_only_its_budget():
    namespace, _entries, declared = evaluate()
    by = {s["name"]: s for s in declared}
    assert sorted(by) == sorted(f"side_{surface}" for surface in namespace["SURFACES"])
    for surface, (executor, _kind, _tier, device) in namespace["SURFACES"].items():
        module, _, function = executor.partition(":")
        assert module == "tests.oracle.sides" and callable(getattr(sides, function)), executor
        assert by[f"side_{surface}"]["device"] is device
    oracle = {c.removeprefix("@fsla_cells//:") for c in by["side_oracle"]["cells"]}
    tier = {c for c, f in facts().items() if f["kind"] == "carry" and f["tier"] == "oracle"}
    retained = {c: 2 * cell(c).tokens * cell(c).routing.N * (cell(c).dv + 1) * 8 for c in tier}
    assert oracle == {c for c in tier if retained[c] < namespace["RETAINED_STATE_BUDGET"]}
    assert oracle
