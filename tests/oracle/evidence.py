# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Store device observations independently of the test verdict."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from fsla_devtools.compare.evidence import collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("suite")
    args = parser.parse_args()
    bundle = json.loads(Path("measure/bundle.bundle.json").read_text())
    if args.suite == "stress":
        from tests.oracle.stress import stress

        data = {"cases": {"long-controlled": stress(True), "long-seeded": stress(False)},
                "tests": {}, "complete": True}
    else:
        plugin = [] if args.suite.startswith("tests/") else ["-p", "tests.conftest"]
        data = collect(["-m", "cuda", *plugin, args.suite])
    report = {"schema": "forward-numerics/v1", "family": "fsla", "suite": args.suite,
              "bundle": {k: bundle[k] for k in ("digest", "environment")},
              "device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
              **data}
    args.json.write_text(json.dumps(report, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
