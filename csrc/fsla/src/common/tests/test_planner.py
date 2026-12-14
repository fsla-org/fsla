# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PLANNER ON ENVIRONMENTS THAT ARE NOT THIS MACHINE'S (`csrc/fsla/src/common/plan/planner.h`,
docs/specs/interface/descriptors.md): `plan_tool` is the library's own planner on device facts and a call given by hand. The
registry holds no descriptor (no kernel has an implementation for the built architectures' family), so every kernel's
contract is empty: the device part's own device is refused for each, by name, as outside the contract. No GPU."""
from __future__ import annotations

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


@pytest.mark.parametrize("kernel", ["decode", "prefill"])
def test_an_empty_contract_refuses_the_device_by_name(kernel):
    run = subprocess.run(
        [str(TOOL), "--kernel", kernel, "--device", ",".join(f"{k}={v}" for k, v in DEVICE.items()), "--call",
         _full("d_v=64,levels=2", kernel)],
        capture_output=True, text=True, timeout=120,
    )
    assert run.returncode == 1 and f"FSLA's {kernel} contract" in run.stderr, run.stderr
