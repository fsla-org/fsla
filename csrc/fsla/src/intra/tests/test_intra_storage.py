# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The intra's storage (docs/guides/blackwell/intra.md#shared-memory), evaluated with the built card facts on the host."""
import subprocess
from pathlib import Path


def test_round_trip_of_the_values_and_their_ones():
    """Every arm's tenants disjoint in tensor and shared memory at every call's fit, the values and the ones read back
    from the copy's swizzle in the tensor step's order, and every tile pair one CTA's."""
    probe = Path(__file__).resolve().parents[5] / "tests" / "intra_storage_probe"
    run = subprocess.run([str(probe)], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "verified every arm"
