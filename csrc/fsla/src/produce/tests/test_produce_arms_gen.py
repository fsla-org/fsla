# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S MATCHER OVER ITS TWO PROFILES (`csrc/fsla/src/common/plan/produce_arms.h`, `arms_gen.cpp --family produce`,
docs/specs/interface/descriptors.md): its arms are what the matcher reaches over its forward profile's descriptors
(`hardware/kernels/produce`, `residues` 0) and its backward profile's (`hardware/kernels/produce_backward`, `residues` 1, the
training forward that writes the lo plane), one family over two registries, the rows the build writes for it. The built
contract holds each profile's descriptors and reaches both arms."""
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


def test_the_built_contract_reaches_both_arms_and_so_does_the_trees_own(tmp_path):
    run, out = _run(tmp_path, "produce", "produce_backward")
    assert run.returncode == 0, run.stderr
    assert json.loads((out / "produce_arm_rows.json").read_text())["arms"] == [[0, 0, 0], [0, 1, 0], [1, 0, 0]]
    graph = json.loads((ROOT / "csrc" / "fsla" / "produce_plan" / "produce_arm_rows.json").read_text())
    assert graph == {"family": "produce", "key": ["residues", "decode", "stamp"],
                     "arms": [[0, 0, 0], [0, 1, 0], [0, 1, 1], [1, 0, 0]]}


def test_the_family_reads_each_of_its_profiles_once_and_no_other_kernels(tmp_path):
    run, _ = _run(tmp_path, "produce")
    assert run.returncode == 1 and "reads 2 kernels' contexts, a file each; 1 given" in run.stderr
    run, _ = _run(tmp_path, "produce", "decode")
    assert run.returncode == 1 and "the family produce reads no decode contract" in run.stderr
