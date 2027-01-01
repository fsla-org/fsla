# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Replay the exact signed selector and adjoint coordinates without a device."""
import subprocess
from pathlib import Path


def test_adjoint_round_trip():
    probe = Path(__file__).resolve().parents[5] / "tests" / "carry_storage_probe"
    subprocess.run([str(probe), "adjoint"], timeout=60, check=True)
