# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The producer matcher reaches both prefill arms from one contract, plus decode.
Only the internal contract includes the stamped decode arm."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

from hardware import registry  # noqa: E402

TOOL = ROOT / "csrc" / "fsla" / "arms_gen"


def _run(tmp_path: Path, *kernels: str):
    args = []
    for kernel in kernels:
        path = tmp_path / f"{kernel}.txt"
        path.write_text(registry.contexts_text(kernel, registry.contexts(kernel)))
        args += ["--contexts", str(path)]
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return subprocess.run([str(TOOL), "--family", "produce", *args, "--out-dir", str(out)], capture_output=True, text=True,
                          timeout=120), out


PUBLIC = [[0, 0, 0], [0, 1, 0], [1, 0, 0]]
FULL = [[0, 0, 0], [0, 1, 0], [0, 1, 1], [1, 0, 0]]


def test_the_public_contract_and_the_internal_build_reach_exactly_their_arms(tmp_path):
    run, out = _run(tmp_path, "produce")
    assert run.returncode == 0, run.stderr
    key = ["residues", "decode", "stamp"]
    public = json.loads((out / "produce_arm_rows.json").read_text())
    assert public == {"family": "produce", "key": key, "arms": PUBLIC}
    graph = json.loads((ROOT / "csrc" / "fsla" / "produce_plan" / "produce_arm_rows.json").read_text())
    assert graph == {"family": "produce", "key": key, "arms": FULL}


def test_the_producer_family_reads_only_one_producer_contract(tmp_path):
    run, _ = _run(tmp_path, "produce", "decode")
    assert run.returncode == 1 and "reads 1 kernels' contexts, a file each; 2 given" in run.stderr
    run, _ = _run(tmp_path, "decode")
    assert run.returncode == 1 and "the family produce reads no decode contract" in run.stderr
