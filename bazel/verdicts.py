#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A LIBRARY CHECK'S TEST: reads the verdicts the library's rule captured (bazel/private/extension.bzl's `_captured`: a
check's output, then `exit <status>`), prints each, and fails when any check refused. The checks are the library's own
actions, cached with it and built only for this test, so the library builds whenever its code compiles and a refusal is a
test's failure, named for its rule (`library_checks`: `//:library_checks.closed_world`, `//:library_checks.arms`,
`//:library_checks.build_rules`, and each variant's).

    verdicts.py VERDICT...

Docs: docs/guides/build-graph.md#gates.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_STATUS = re.compile(r"exit (\d+)")


def status(text: str) -> int:
    """A captured verdict's exit status: its last line's (`exit <status>`); a verdict with none did not finish, which is 1."""
    lines = text.splitlines()
    m = _STATUS.fullmatch(lines[-1].strip()) if lines else None
    return int(m.group(1)) if m else 1


def main(paths: list[str]) -> int:
    if not paths:
        print("verdicts: no verdict -- a check with nothing to read does not pass")
        return 1
    red = 0
    for path in paths:
        text = Path(path).read_text()
        print(f"== {path} ==\n{text.rstrip()}")
        red += status(text) != 0
    print(f"verdicts: {red} of {len(paths)} check(s) refused")
    return 1 if red else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
