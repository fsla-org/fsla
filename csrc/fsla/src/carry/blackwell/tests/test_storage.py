# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Host checks of the paired carry planner's storage contract."""
import subprocess
from pathlib import Path


def test_round_trip_of_paired_route_storage():
    """All three shares and four depths have disjoint stages within the minimum admitted capacity."""
    probe = Path(__file__).resolve().parents[6] / "tests" / "carry_storage_probe"
    run = subprocess.run([str(probe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
