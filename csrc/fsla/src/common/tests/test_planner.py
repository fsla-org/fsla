# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PLANNER ON ENVIRONMENTS THAT ARE NOT THIS MACHINE'S (`csrc/fsla/src/common/plan/planner.h`,
docs/specs/interface/descriptors.md): `plan_tool` is the library's own planner on device facts and a call given by hand. The
carry and its planner accept their own descriptors while the complete prefill waits on its remaining kernels. No GPU."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

from hardware import registry  # noqa: E402

TOOL = ROOT / "csrc" / "fsla" / "plan_tool"

#: the device the registry's part describes, every integer fact a point (a range at its upper end)
DEVICE = registry.device_point()


def _full(call: str, kernel: str) -> str:
    """The call with the facts it does not name given a lawful value: one batch-head, 16-wide levels stored in the declared
    order; decode's one query head a write head at an L2 fetch grain of 64, the prefill's one token, a state and no stamps."""
    named = dict(cell.split("=") for cell in call.split(",") if "=" in cell)
    levels = int(named.get("levels", 0))
    rest = {"batch_heads": 1,
            **({"tokens": 1, "stateful": 1, "stamp": 0} if kernel == "prefill" else {"group": 1, "l2_fetch_grain": 64}),
            **{f"width_bits_{k}": 4 if k <= levels else 0 for k in (1, 2, 3, 4)},
            **{f"stored_level_{k}": k if k <= levels else 0 for k in (1, 2, 3, 4)}}
    return ",".join([call, *(f"{k}={v}" for k, v in rest.items() if k not in named)])


def _plan(kernel: str, call: str, serving: str = "", device=None):
    facts = DEVICE if device is None else device
    return subprocess.run(
        [str(TOOL), "--kernel", kernel, "--device", ",".join(f"{k}={v}" for k, v in facts.items()),
         "--call", _full(call, kernel), "--serving", serving],
        capture_output=True, text=True, timeout=120,
    )


def test_an_empty_decode_contract_refuses_the_device_by_name():
    run = _plan("decode", "d_v=64,levels=2")
    assert run.returncode == 1 and "FSLA's decode contract" in run.stderr, run.stderr


@pytest.mark.parametrize("serving", ["", "intra", "readout"])
def test_the_whole_prefill_and_its_unavailable_kernels_are_owed(serving):
    run = _plan("prefill", "d_v=64,levels=2,decay=0", serving)
    assert run.returncode == 1 and "intra, readout" in run.stderr, run.stderr


@pytest.mark.parametrize("levels", range(1, 5))
@pytest.mark.parametrize("dv", range(8, 129, 8))
def test_carry_and_its_planner_choose_the_same_envelope(levels, dv):
    call = f"levels={levels},d_v={dv},decay=0,tokens=1024"
    runs = [_plan("prefill", call, name) for name in ("carry", "carry_plan")]
    for run in runs:
        assert run.returncode == 0, run.stderr
    assert runs[0].stdout == runs[1].stdout
    assert f"arm: levels={levels} share={32 if dv <= 32 else 64} window=1024 stamp=0" in runs[0].stdout


@pytest.mark.parametrize("dv", [0, 7, 12, 36, 136])
def test_channel_groups_do_not_broaden_the_value_width_contract(dv):
    run = _plan("prefill", f"levels=2,d_v={dv},decay=0", "carry")
    assert run.returncode == 1 and "d_v" in run.stderr, run.stderr


def test_wrong_device_is_refused_even_for_an_individual_carry_call():
    run = _plan("prefill", "levels=2,d_v=64,decay=0", "carry", {**DEVICE, "cc": 900})
    assert run.returncode == 1 and "cc" in run.stderr, run.stderr


def test_generated_carry_arms_cover_the_same_launch_keys():
    plans = [json.loads((TOOL.parent / f"{name}_plan" / f"{name}_arm_rows.json").read_text())
             for name in ("carry", "carry_plan")]
    expected = [[levels, share, 1024, 0] for levels in range(1, 5) for share in (32, 64)]
    expected.extend([[levels, 64, 1024, 1] for levels in (2, 3)])
    for plan in plans:
        assert plan["key"] == ["levels", "share", "window", "stamp"]
        assert sorted(plan["arms"]) == sorted(expected)
