# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PLANNER ON ENVIRONMENTS THAT ARE NOT THIS MACHINE'S (`csrc/fsla/src/common/plan/planner.h`,
docs/specs/interface/descriptors.md): `plan_tool` is the library's own planner on device facts and a call given by hand. The
carry and its planner accept their own descriptors while the complete prefill waits on its remaining kernels. No GPU."""
from __future__ import annotations

import json
import re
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
    order; decode's one term plane a write head, the prefill's one token, a state and no stamps."""
    named = dict(cell.split("=") for cell in call.split(",") if "=" in cell)
    levels = int(named.get("levels", 0))
    rest = {
            **({"batch_terms": 1, "tokens": 1, "stateful": 1, "stamp": 0} if kernel == "prefill"
               else {"batch_heads": 1, "read_terms": 1, "stamp": 0}),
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


@pytest.mark.parametrize("dv", range(8, 129, 8))
def test_decode_accepts_whole_value_pieces(dv):
    run = _plan("decode", f"d_v={dv},levels=2")
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("dv", [1, 2, 3, 7, 10, 13, 33, 63, 65, 95, 97, 127, 129, 136])
def test_decode_rejects_widths_outside_the_contract(dv):
    run = _plan("decode", f"d_v={dv},levels=2")
    assert run.returncode == 1 and "d_v" in run.stderr, run.stderr


@pytest.mark.parametrize("depth", range(1, 5))
def test_decode_stamp_levels(depth):
    call = f"d_v=64,levels={depth}"
    plain = _plan("decode", call)
    assert plain.returncode == 0, plain.stderr
    stamped = _plan("decode", call + ",stamp=1")
    assert (stamped.returncode == 0) == (depth in (2, 4)), stamped.stderr


@pytest.mark.parametrize("serving", ["", "prefill"])
def test_the_whole_prefill_and_its_unavailable_kernels_are_owed(serving):
    run = _plan("prefill", "d_v=64,levels=2,decay=0", serving)
    assert run.returncode == 1 and "serve it yet: prefill" in run.stderr, run.stderr


@pytest.mark.parametrize("levels", range(1, 5))
@pytest.mark.parametrize("dv", range(8, 129, 8))
def test_carry_and_its_planner_choose_the_same_envelope(levels, dv):
    call = f"levels={levels},d_v={dv},decay=0,tokens=1024"
    runs = [_plan("prefill", call, name) for name in ("carry", "carry_plan")]
    for run in runs:
        assert run.returncode == 0, run.stderr
    assert runs[0].stdout == runs[1].stdout
    arm = re.search(r"arm: levels=(\d+) share=(\d+) window=(\d+) stamp=(\d+)", runs[0].stdout)
    assert arm, runs[0].stdout
    row = list(map(int, arm.groups()))
    assert (row[0], row[1], row[3]) == (levels, 16 if dv <= 32 else 32 if dv <= 64 else 64, 0)
    assert row in _rows("carry")


@pytest.mark.parametrize("dv", [0, 7, 12, 36, 136])
def test_channel_groups_do_not_broaden_the_value_width_contract(dv):
    run = _plan("prefill", f"levels=2,d_v={dv},decay=0", "carry")
    assert run.returncode == 1 and "d_v" in run.stderr, run.stderr


@pytest.mark.parametrize("levels", range(1, 5))
@pytest.mark.parametrize("dv", range(8, 129, 8))
@pytest.mark.parametrize("serving", ["intra", "readout"])
def test_intra_and_readout_serve_every_depth_and_value_width(levels, dv, serving):
    run = _plan("prefill", f"levels={levels},d_v={dv},decay=0,tokens=1024", serving)
    assert run.returncode == 0 and "descriptor:" in run.stdout, run.stderr


def test_wrong_device_is_refused_even_for_an_individual_carry_call():
    run = _plan("prefill", "levels=2,d_v=64,decay=0", "carry", {**DEVICE, "cc": 900})
    assert run.returncode == 1 and "cc" in run.stderr, run.stderr


def _rows(family):
    """Read the rows artifact from the plan target in this test's inputs."""
    path, = ROOT.rglob(f"{family}_arm_rows.json")
    plan = json.loads(path.read_text())
    assert plan["key"] == ["levels", "share", "window", "stamp"]
    return plan["arms"]


def test_generated_carry_arms_cover_the_same_launch_keys():
    rows = _rows("carry")
    assert rows and rows == _rows("carry_plan")
    assert len(rows) == len(set(map(tuple, rows)))
    assert any(stamp for _, _, _, stamp in rows)


@pytest.mark.parametrize("dv", [8, 32, 40, 64, 72, 96, 128])
@pytest.mark.parametrize("bits", [(4,), (8,), (4, 4), (4, 5), (8, 8), (5, 6, 7), (8, 8, 8, 8)])
def test_box_volume_and_channel_slices_follow_true_width_and_topology(dv, bits):
    levels = len(bits)
    widths = ",".join(f"width_bits_{i + 1}={b}" for i, b in enumerate(bits))
    run = _plan("prefill", f"levels={levels},d_v={dv},decay=0,{widths}", "carry_plan")
    assert run.returncode == 0, run.stderr
    leaves = 1 << sum(bits)
    volume = min(leaves, 2048 if dv <= 32 else 1024 if dv <= 64 else 512)
    slices = 1
    count = 2 * (leaves // volume)
    assert f"box: volume={volume} slices={slices} blocks_per_writer={count} inner={levels - 1}" in run.stdout


def test_storage_order_must_be_a_permutation_and_ties_start_on_the_innermost_axis():
    call = "levels=2,d_v=64,decay=0,stored_level_1=2"
    invalid = _plan("prefill", call, "carry_plan")
    assert invalid.returncode == 1 and "stored_level" in invalid.stderr
    valid = _plan("prefill", f"{call},stored_level_2=1", "carry_plan")
    assert valid.returncode == 0 and "inner=0" in valid.stdout
