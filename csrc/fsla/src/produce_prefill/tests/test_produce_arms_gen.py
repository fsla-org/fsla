# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Only produce_prefill descriptors generate produce_prefill arms."""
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
    return subprocess.run([str(TOOL), "--family", "produce_prefill", *args, "--out-dir", str(out)],
                          capture_output=True, text=True, timeout=120), out


def test_the_public_contract_and_internal_build_reach_exactly_their_arms(tmp_path):
    run, out = _run(tmp_path, "produce_prefill")
    assert run.returncode == 0, run.stderr
    filename = "produce_prefill_arm_rows.json"
    public = json.loads((out / filename).read_text())
    assert public == {"family": "produce_prefill", "key": ["save_for_backward"], "arms": [[0], [1]]}
    plan = ROOT / "csrc" / "fsla" / "produce_prefill_plan" / filename
    assert json.loads(plan.read_text()) == {**public, "arms": [[0], [1]]}


def test_the_family_refuses_other_contracts(tmp_path):
    run, _ = _run(tmp_path, "produce_prefill", "produce_decode")
    assert run.returncode == 1 and "reads 1 kernels' contexts, a file each; 2 given" in run.stderr
    run, _ = _run(tmp_path, "produce_decode")
    assert run.returncode == 1 and "the family produce_prefill reads no produce_decode contract" in run.stderr
