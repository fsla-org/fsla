# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A LIBRARY CHECK'S TEST READS ITS CAPTURED VERDICT (bazel/verdicts.py, docs/guides/build-graph.md#gates): the check's
action captures its output and its exit status and succeeds whatever it found, so the library builds; the test that reads
the verdict fails on a refusal, on a verdict that never finished, and on having none to read."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bazel"))

import verdicts  # noqa: E402


def _verdict(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def test_a_check_that_held_passes_and_a_refusal_fails_its_test(tmp_path, capsys):
    held = _verdict(tmp_path, "held.txt", "rule 2: no PTX image in any of the 11 units\nexit 0\n")
    refused = _verdict(tmp_path, "refused.txt", "RED  rule 2: arm_3.pic.o carries the PTX image(s) above\nexit 1\n")
    assert verdicts.main([held]) == 0
    assert verdicts.main([held, refused]) == 1
    said = capsys.readouterr().out
    assert "RED  rule 2: arm_3.pic.o carries the PTX image(s) above" in said and "1 of 2 check(s) refused" in said


def test_a_verdict_that_never_finished_and_no_verdict_at_all_fail(tmp_path):
    assert verdicts.status("the check was killed before it wrote its status\n") == 1
    assert verdicts.status("") == 1
    assert verdicts.main([_verdict(tmp_path, "cut.txt", "rule 1 OK\n")]) == 1
    assert verdicts.main([]) == 1
