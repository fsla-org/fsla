#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A KERNEL'S REGIONS, BY FUNCTION (docs/guides/floors.md#a-kernels-measurements): warpline groups a profile's samples by
spans of source lines (`warpline-regions/1`: `FILE` or `FILE:A-B`), for line info has no function names -- and a line range
kept by hand is wrong after the next edit above it. A kernel therefore DECLARES its regions by the functions they hold
(`fsla-regions/1`, beside the kernel), and this tool writes warpline's file from the sources when the build runs:

    {"format": "fsla-regions/1",
     "regions": {"supply.close": ["carry/carry_kernel.cuh:close_slot"],
                 "search": ["carry_plan/carry_plan_kernel.cuh:sizes_of..search_cta", "plan/carry_work.h"]}}

A span is `FILE` (the whole file, as warpline takes it), `FILE:FUNCTION` (the function's lines: its `template` line, if it
has one, to its closing brace) or `FILE:FIRST..LAST` (from FIRST's first line to LAST's closing brace, every line between
them). A function is a definition at the file's top level, found by its name before `(`; a name defined several times
(overloads) starts at its first definition and ends at its last. An unknown file or function is refused by name.

    regions.py --declared REGIONS.json --root csrc/fsla/src [--root ...] --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

DECLARED, WRITTEN = "fsla-regions/1", "warpline-regions/1"


def spans_of(text: str, name: str) -> list[tuple[int, int]]:
    """The 1-based (first, last) lines of each top-level definition of the function `name` in `text`: from its `template`
    line, where the line above its signature is one, to the first line after it that is a closing brace at column 0."""
    lines = text.splitlines()
    head = re.compile(rf"^[A-Za-z_].*\b{re.escape(name)}\(")
    found = []
    for i, line in enumerate(lines):
        if not head.match(line) or line.lstrip().startswith(("//", "#", "using ", "static_assert")):
            continue
        #: a declaration's signature ends in `;` before any body opens: only a definition has a region
        opens = next((j for j in range(i, len(lines)) if "{" in lines[j] or lines[j].rstrip().endswith(";")), None)
        if opens is None or "{" not in lines[opens]:
            continue
        end = next((j for j in range(opens, len(lines)) if lines[j] == "}"), None)
        if end is None:
            continue
        first = i - 1 if i and lines[i - 1].startswith("template") else i
        found.append((first + 1, end + 1))
    return found


def resolve(span: str, roots: list[Path]) -> str:
    """A declared span as warpline's: `FILE` kept, `FILE:FUNCTION` and `FILE:FIRST..LAST` as `FILE:A-B`."""
    file, _, functions = span.partition(":")
    if not functions:
        return file
    paths = [root / file for root in roots if (root / file).is_file()]
    if not paths:
        raise SystemExit(f"regions: {file} is under none of {[str(r) for r in roots]} (the span {span!r})")
    text = paths[0].read_text()
    first, _, last = functions.partition("..")
    begins, ends = spans_of(text, first), spans_of(text, last or first)
    for name, got in ((first, begins), (last or first, ends)):
        if not got:
            raise SystemExit(f"regions: {file} defines no function {name!r} at its top level (the span {span!r})")
    a, b = begins[0][0], ends[-1][1]
    if b < a:
        raise SystemExit(f"regions: in {file}, {last!r} ends at line {b}, before {first!r} begins at {a} (the span {span!r})")
    return f"{file}:{a}-{b}"


def written(declared: dict, roots: list[Path]) -> dict:
    """warpline's regions file of a declaration."""
    if declared.get("format") != DECLARED:
        raise SystemExit(f"regions: the declaration's format is {declared.get('format')!r}, not {DECLARED!r}")
    return {"format": WRITTEN,
            "regions": {name: [resolve(span, roots) for span in spans] for name, spans in declared["regions"].items()}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--declared", required=True, type=Path)
    ap.add_argument("--root", action="append", required=True, type=Path, help="a directory the spans' files are under")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.write_text(json.dumps(written(json.loads(a.declared.read_text()), a.root), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
