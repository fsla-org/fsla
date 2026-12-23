# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Store device observations independently of the test verdict."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import pytest
import torch


class Outcomes:
    def __init__(self):
        self.tests = {}

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.failed or report.skipped:
            self.tests[report.nodeid] = "unbuilt" if hasattr(report, "wasxfail") else report.outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("suite")
    args = parser.parse_args()
    bundle = json.loads(Path("measure/bundle.bundle.json").read_text())
    outcomes = Outcomes()
    if args.suite == "stress":
        from tests.oracle.stress import stress

        cases = {"long-controlled": stress(True), "long-seeded": stress(False)}
        complete = True
    else:
        plugin = [] if args.suite.startswith("tests/") else ["-p", "tests.conftest"]
        with tempfile.TemporaryDirectory() as directory:
            os.environ["TEST_UNDECLARED_OUTPUTS_DIR"] = directory
            result = pytest.main(["-q", "-m", "cuda", *plugin, args.suite], plugins=[outcomes])
            if result not in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED):
                raise SystemExit(result)
            cases = {p.stem: json.loads(p.read_text()) for p in sorted(Path(directory).glob("*.json"))}
        complete = result == 0 and bool(outcomes.tests) and "skipped" not in outcomes.tests.values()
    report = {"schema": "forward-numerics/v1", "family": "fsla", "suite": args.suite,
              "bundle": {k: bundle[k] for k in ("digest", "environment")}, "complete": complete,
              "device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
              "cases": cases, "tests": outcomes.tests}
    args.json.write_text(json.dumps(report, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
