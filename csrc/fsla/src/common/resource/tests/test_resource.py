# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Host checks of shard ownership, stage reuse and tensor turns."""
import subprocess
from pathlib import Path


def test_resource_lifetime():
    """Independent cursors agree across uneven visits, wraps and early closes."""
    probe = Path(__file__).resolve().parents[6] / "tests" / "resource_probe"
    run = subprocess.run([str(probe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
