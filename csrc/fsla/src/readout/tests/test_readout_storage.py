# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The Blackwell readout's layout and addresses on the host."""
import subprocess
from pathlib import Path


def test_round_trip_of_the_warp_walk_to_token_major_pieces():
    """At every width, check the banks, slot bounds, plane tails, CTA cuts and token-major addresses."""
    probe = Path(__file__).resolve().parents[5] / "tests" / "readout_storage_probe"
    subprocess.run([str(probe)], check=True, timeout=120)
