#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE OWNERSHIP CHECK (docs/rules/structure/ownership.md, fsla-devtools' page): fsla holds no code that runs or parses
compiled
code or a profile, which is warpline's job, and imports warpline nowhere outside its Bazel rule helpers. A ratchet
(`//:ratchet_ownership`, docs/rules/linting/ratchets.md): its baseline is the hits the tree carried when the lint began
gating, and
only shrinks.

    python3 tools/lint/ownership.py                 # the findings, `path:line: message`; exit 0
    python3 tools/lint/ownership.py --test-fixtures

It reads every tracked Python (`*.py`), Starlark (`*.bzl`, `BUILD*`) and shell (`*.sh`) file, less this lint and its
fixtures, and reports

- a disassembler or profiler named in code: `cuobjdump`, `nvdisasm`, `ncu` (Nsight Compute, its label
`@nsight_compute`), an identifier,
  an argument or a string that a rule or a script passes along or runs;
- SASS text read: the `-sass` argument, a `/*0010*/` instruction-offset pattern, or an opcode family's name as a string
  (`"HFMA2"`), which a regex or a table over a listing needs;
- `import warpline` or `from warpline ...` in a file outside `bazel/` (`RULE_HELPERS`), whose scripts a rule's action
runs to hand
  work to warpline's own rules.

A comment and a docstring are text and pass; a string or a name in code is read. Docs: docs/guides/tools/lint.md#ownership.
"""
from __future__ import annotations

import ast
import io
import re
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXDIR = Path(__file__).resolve().parent / "fixtures"
#: the lint itself and its planted fixtures name what they look for
SKIP = ("tools/lint/ownership.py", "tools/lint/fixtures/")
#: the Bazel rule helpers: the scripts a rule's action runs, which may import warpline to hand it work
RULE_HELPERS = ("bazel/",)

_TOOLS = re.compile(r"cuobjdump|nvdisasm|nsight[ _-]?compute|(?<![A-Za-z0-9])ncu(?![A-Za-z0-9])", re.IGNORECASE)
_SASS = re.compile(r"(?<![\w-])-sass\b|/\\?\*\[0-9a-f\]\{4\}\\?\*/|/\*[0-9a-f]{4}\*/"
                   r"|[\"'](?:HFMA2|FFMA|FMUL|FADD|F2FP|PRMT|IMAD|LDGSTS|LDSM|HMMA|MUFU)[\"'.]")
_IMPORT = re.compile(r"^[ \t]*(?:import|from)[ \t]+warpline\b", re.MULTILINE)
TOOL_MESSAGE = "a disassembler or profiler (cuobjdump, nvdisasm, ncu) is run or read here: that job is warpline's"
SASS_MESSAGE = "SASS text is read here (its offsets, its opcodes, `-sass`): that job is warpline's"
IMPORT_MESSAGE = "warpline is imported outside a Bazel rule helper: its work is handed over by a rule, never imported"


def docstring_lines(tree: ast.AST) -> set[int]:
    """The lines of every module, class and function docstring of a parsed file."""
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                lines.update(range(first.lineno, first.end_lineno + 1))
    return lines


def code_pieces(text: str, path: str) -> list[tuple[int, str]]:
    """`(line, text)` of every name and string of a Python, Starlark or shell file's code: its comments dropped, its docstrings
    dropped where the file parses."""
    if path.endswith(".sh"):
        return [(i, re.sub(r"(^|\s)#.*", "", line)) for i, line in enumerate(text.splitlines(), 1)]
    try:
        skip = docstring_lines(ast.parse(text))
    except SyntaxError:
        skip = set()
    pieces = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type not in (tokenize.NAME, tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", -1)):
                continue
            if token.type == tokenize.STRING and token.start[0] in skip:
                continue
            for offset, part in enumerate(token.string.split("\n")):
                pieces.append((token.start[0] + offset, part))
    except (tokenize.TokenError, IndentationError):
        pieces = [(i, re.sub(r"#.*", "", line)) for i, line in enumerate(text.splitlines(), 1)]
    return pieces


def scan(path: str, text: str) -> list[tuple[int, str]]:
    """`(line, message)` of each hit in one file."""
    hits: list[tuple[int, str]] = []
    for line, piece in code_pieces(text, path):
        if _TOOLS.search(piece):
            hits.append((line, TOOL_MESSAGE))
        if _SASS.search(piece):
            hits.append((line, SASS_MESSAGE))
    if not path.startswith(RULE_HELPERS):
        for match in _IMPORT.finditer(text):
            hits.append((text.count("\n", 0, match.start()) + 1, IMPORT_MESSAGE))
    return sorted(set(hits))


def tracked() -> list[str]:
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True, text=True)
    files = [f for f in out.stdout.split("\0") if f and (ROOT / f).is_file()]
    kept = [f for f in files if f.endswith((".py", ".bzl", ".sh")) or Path(f).name in ("BUILD", "BUILD.bazel")]
    return [f for f in kept if not f.startswith(SKIP)]


def self_test() -> int:
    """The clean fixture has no hit; the offending fixture has its three kinds, at their lines."""
    clean = scan("tools/x.py", (FIXDIR / "ownership_ok.py").read_text())
    bad = scan("tools/x.py", (FIXDIR / "ownership_bad.py").read_text())
    kinds = sorted({message for _, message in bad})
    lines = sorted({line for line, _ in bad})
    if clean or kinds != sorted([TOOL_MESSAGE, SASS_MESSAGE, IMPORT_MESSAGE]) or lines != [5, 7, 8, 9]:
        print(f"SELF-TEST FAILED: clean fixture hits {clean}, offending fixture hits {bad}", file=sys.stderr)
        return 1
    if scan("bazel/helper.py", "from warpline import command\n"):
        print("SELF-TEST FAILED: a Bazel rule helper's warpline import is a hit", file=sys.stderr)
        return 1
    print("ownership.py --test-fixtures: PASS")
    return 0


def main() -> int:
    if "--test-fixtures" in sys.argv:
        return self_test()
    count = 0
    for path in tracked():
        for line, message in scan(path, (ROOT / path).read_text(errors="replace")):
            print(f"  {path}:{line}: {message} (docs/rules/structure/ownership.md)")
            count += 1
    print(f"ownership: {count} hit(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
