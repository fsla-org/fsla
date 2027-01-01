# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Host-only coefficient, grid and memory checks for the intra pullback."""
import subprocess
from pathlib import Path


def test_round_trip_and_owner_layout():
    """Round-trip drain vectors, check routing swizzles and replay full and partial window ownership."""
    probe = Path(__file__).resolve().parents[5] / "tests" / "intra_backward_probe"
    subprocess.run([str(probe)], check=True, timeout=120)
