#!/usr/bin/env python3
"""Check potential runtime dispatch sites against docs/rules/kernels/uniform-switch.md.

The heuristic covers switches on a simple key and connected if/else-if chains comparing
one key for equality or inequality. Independent tests are ordinary predicates. Review
still checks which values select compiled implementations, exhaustiveness and coverage.
The marker identifies the case set for the lint. It never replaces the dispatch helpers.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from device_discipline import Kernel, code_of, line_of, matching

ROOT = Path(__file__).resolve().parents[2]
CSRC = ROOT / "csrc" / "fsla"

SWITCH_RE = re.compile(r"\bswitch\s*\(\s*(\w+)\s*\)\s*\{")
IF_RE = re.compile(r"\bif\s*\(\s*(\w+)\s*(?:==|!=)")
ELSE_RE = re.compile(r"\s*else\b\s*")
MARKER_RE = re.compile(r"//\s*R9-CASES:\s*\S")
TRAP_RE = re.compile(r"^\s*(?:\{\s*)?__trap\s*\(")
DEFAULT_RE = re.compile(r"\bdefault\s*:")


def device_files():
    for suf in (".cu", ".cuh"):
        for p in CSRC.rglob(f"*{suf}"):
            if "third_party" in p.parts:
                continue
            yield p


def has_marker_above(lines: list[str], idx: int, lookback: int = 3) -> bool:
    return any(MARKER_RE.search(lines[j]) for j in range(max(0, idx - lookback), idx))


def statement_end(code: str, start: int) -> int:
    """Return the position after one block or simple statement."""
    if start < len(code) and code[start] == "{":
        return matching(code, start) + 1
    stop = code.find(";", start)
    return len(code) if stop < 0 else stop + 1


def fallback(code: str, first: re.Match[str]) -> str | None:
    """Follow only the else attached to each arm. Ignore separate predicates and nested bodies."""
    arm = first
    while True:
        closing = matching(code, code.index("(", arm.start()), "()")
        body = closing + 1
        while body < len(code) and code[body].isspace():
            body += 1
        tail = ELSE_RE.match(code, statement_end(code, body))
        if tail is None:
            return None
        start = tail.end()
        other = IF_RE.match(code, start)
        if other and other[1] == first[1]:
            arm = other
        elif arm is first or re.match(r"if\b", code[start:]):
            return None
        else:
            return code[start:statement_end(code, start)]


def findings(path: Path, text: str) -> list[str]:
    lines = text.splitlines()
    code = code_of(text)
    problems = []

    def check(at: int, what: str, default: str) -> None:
        line = line_of(code, at)
        missing = []
        if not TRAP_RE.match(default):
            missing.append("fallback must trap")
        if not has_marker_above(lines, line - 1):
            missing.append("no case set marked with // R9-CASES:")
        if missing:
            problems.append(f"{path}:{line}: {what} -- {', '.join(missing)}")

    for decl in re.finditer(r"\b(?:__global__|__device__)\b", code):
        body = Kernel(code, decl.start()).body
        if not body:
            continue
        start, end = body
        for switch in SWITCH_RE.finditer(code, start, end):
            block = code[switch.end():matching(code, switch.end() - 1)]
            default = DEFAULT_RE.search(block)
            check(switch.start(), f"switch ({switch[1]})", block[default.end():] if default else "")
        for first in IF_RE.finditer(code, start, end):
            if re.search(r"\belse\s*$", code[start:first.start()]):
                continue
            default = fallback(code, first)
            if default is not None:
                check(first.start(), f"if-chain on '{first[1]}'", default)
    return problems


def self_test() -> int:
    """Require a finding at each marked bad site and nowhere else."""
    fixture = ROOT / "tools" / "lint" / "fixtures" / "r9_switch.cuh"
    text = fixture.read_text()
    expected = [n for n, line in enumerate(text.splitlines(), 1) if "// EXPECT-FINDING" in line]
    found = findings(fixture, text)
    actual = [int(item.split(":")[1]) for item in found]
    if not expected or sorted(actual) != expected:
        print(f"Expected findings at {expected}, got {found}", file=sys.stderr)
        return 1
    print("r9_enforcement.py --test-fixtures: PASS")
    return 0


def main() -> int:
    if "--test-fixtures" in sys.argv:
        return self_test()

    all_findings = []
    for p in device_files():
        rel = p.relative_to(ROOT)
        all_findings.extend(findings(rel, p.read_text()))

    print(f"r9_enforcement: {len(all_findings)} structure-branch finding(s) "
          f"(missing __trap() default and/or the R9-CASES marker this lint defines)")
    for f in all_findings:
        print(f"  {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
