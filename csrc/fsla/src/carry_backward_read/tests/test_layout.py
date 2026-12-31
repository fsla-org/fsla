# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Replay the exact window clock and rectangle coordinates without a device."""
import subprocess
from pathlib import Path


def test_rectangle_round_trip():
    probe = Path(__file__).resolve().parents[5] / "tests" / "carry_storage_probe"
    subprocess.run([str(probe), "scan"], timeout=60, check=True)
