"""The readout constant is shared by the FP64 oracle, decode and readout."""
from __future__ import annotations

import inspect
from pathlib import Path

from fsla.ops.constants import READOUT_EPS

ROOT = Path(__file__).resolve().parents[2]


def test_the_oracle_and_both_cuda_readouts_share_the_definition():
    from fsla.ops import decode, readout
    from fsla.oracle.naive import naive_fsla

    assert inspect.signature(naive_fsla).parameters["eps"].default == READOUT_EPS
    assert decode.READOUT_EPS == readout.READOUT_EPS == READOUT_EPS


def test_no_module_under_fsla_inlines_the_readout_epsilon():
    literal = repr(READOUT_EPS)
    offenders = []
    for path in sorted((ROOT / "fsla").rglob("*.py")):
        if path == ROOT / "fsla" / "ops" / "constants.py":
            continue
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if literal in line and "eps" in line.lower():
                offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    assert not offenders, (
        "the readout epsilon is inlined again; import it from fsla.ops.constants:\n"
        + "\n".join(offenders)
    )
