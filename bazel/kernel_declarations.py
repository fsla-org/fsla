#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A KERNEL'S DECLARATIONS, written from its `kernel_checks` arguments (bazel/checks.bzl) for warpline's comparison of
the kernel's own units (its `:check`). What is fsla's is what the declarations say; warpline computes every finding and
makes the one judgment:

- each ALLOWANCE (`allow`) and BOUND (`bound`): over the arms `where` selects, each arm's exact kernel pattern (its
  family's rows and kernel pattern, `bazel/arm_emit.py`'s `kernel_pattern`), on the architectures its `arch` names; or
  over the hand unit's kernel its `kernel` names (a regex over the demangled name);
- each arm the build carries as a PRESENCE, its exact pattern naming one function (`exactly: 1`): the kernel's units
  carry exactly its declared arms;
- each kernel the sources define as a presence (`at_least: 1`, `tools/kernels.py`): a check that cannot see a kernel
  has not checked it;
- fsla's guidance a rule as the notes (`bazel/checker_guidance.json`), printed after a refusal's fix;
- `strict`: an allowance a count no function it names has is refused, so the declarations say only what is so.

    kernel_declarations.py --archs 90a [--rows R --family F --kernel PATTERN --spellings JSON]
        [--allow JSON]... [--bound JSON]... [--source FILE]... --rules bazel/checker_guidance.json --out FILE

Docs: docs/guides/ptxas-signatures.md.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parent))
sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "tools"))
import arm_emit  # noqa: E402 -- path insert must precede this import
import kernels  # noqa: E402 -- path insert must precede this import


def source_pattern(name: str) -> str:
    """The pattern of a source kernel's name over a demangled function name: the name the toolkit's demangler writes before the
    parameter list, after the return type and the namespaces, its template arguments cut (`tools/kernels.py`'s
    `function_name`)."""
    return rf"^(?:\S+ )?(?:[^\s:<>()]+::)*{re.escape(name)}(?:<.*>)?(?:\(|$)"


def _check(d: dict, pattern: str) -> dict:
    """One stated entry as warpline reads it, over one kernel pattern: an allowance (`violations`) or a bound."""
    if "rule" in d:
        return {"kernel": pattern, "rule": d["rule"], "allow": d["allow"], "reason": d["reason"]}
    return {"kernel": pattern, "check": "bound", "figure": d["figure"], d["comparison"]: d["value"], "reason": d["reason"]}


def arms_of(family: dict, archs: list[str]) -> list[dict]:
    """Each arm the build carries, on each built architecture: its family, index, row and exact kernel pattern
    (`family`: `name`, `key`, `rows`, `kernel`, `spellings`)."""
    return [{"arch": "sm_" + arch, "family": family["name"], "arm": i, "key": family["key"], "row": row,
             "kernel": arm_emit.kernel_pattern(family["kernel"], family["key"], row, arch, family["spellings"])}
            for arch in archs for i, row in enumerate(family["rows"])]


def declarations(stated: list[dict], arms: list[dict], sources: list[tuple[str, str]], rules: dict, archs: list[str]) -> dict:
    """The kernel's declarations file: each stated entry (an allowance or a bound) over the hand kernel it names, or
    over the arms (`arms_of`) on the architecture it attaches to whose fields `where` selects; each arm and each source
    kernel (`(name, where)`) a presence; the notes; strict. A stated entry comes first, so it is the one that applies."""
    entries = [_check(d, d["kernel"]) for d in stated
               if d.get("kernel") and (d["arch"] is None or d["arch"].removeprefix("sm_") in archs)]
    for arm in arms:
        for d in stated:
            if d.get("kernel") or d["arch"] not in (None, arm["arch"]):
                continue
            if all(arm["row"][arm["key"].index(f)] in wanted for f, wanted in d["where"].items()):
                entries.append(_check(d, arm["kernel"]))
    present = [{"kernel": arm["kernel"], "check": "present", "exactly": 1,
                "reason": f"arm {arm['family']}[{arm['arm']}], which the build carries: its exact kernel pattern names "
                          "one function"}
               for arm in arms]
    present += [{"kernel": source_pattern(name), "check": "present", "at_least": 1,
                 "reason": f"{where}: `{name}`, a kernel the source defines: a check that cannot see a kernel has not "
                           "checked it"}
                for name, where in sources]
    notes = {rule: entry["guidance"] for rule, entry in rules["checker"].items()}
    return {"declarations": entries + present, "notes": notes, "strict": True}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archs", required=True, help="the built architectures, comma-separated (`90a`)")
    ap.add_argument("--rows", type=Path, help="the arm family's rows file")
    ap.add_argument("--family", default="")
    ap.add_argument("--kernel", default="", help="the arm's kernel pattern (`bazel/cuda.bzl`'s `kernel_pattern`)")
    ap.add_argument("--spellings", default="{}")
    ap.add_argument("--allow", action="append", default=[], help="an allowance (`allow`), JSON")
    ap.add_argument("--bound", action="append", default=[], help="a bound (`bound`), JSON")
    ap.add_argument("--source", action="append", default=[], type=Path, help="a source of the kernel's")
    ap.add_argument("--rules", type=Path, required=True,
                    help="bazel/checker_guidance.json: its entries' guidance are the notes")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    archs = [x for x in a.archs.split(",") if x]
    arms = []
    if a.rows:
        key, rows = arm_emit.rows_of(a.rows)
        arms = arms_of({"name": a.family, "key": key, "rows": rows, "kernel": a.kernel, "spellings": json.loads(a.spellings)},
                       archs)
    sources = [(name, f"{path}:{line}") for path in a.source if path.suffix in (".cu", ".cuh")
               for name, line, _ in kernels.parse(path.read_text())]
    out = declarations([json.loads(d) for d in a.allow + a.bound], arms, sources, json.loads(a.rules.read_text()), archs)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
