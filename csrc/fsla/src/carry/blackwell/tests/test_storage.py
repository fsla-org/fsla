# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Blackwell carry storage (docs/guides/blackwell/carry.md), evaluated with the built card facts on the host."""
import subprocess
from pathlib import Path


def test_round_trip_of_state_image_and_ring_placements():
    """Unique state and output rows, conflict-free image octets and disjoint allocation at every line count."""
    probe = Path(__file__).resolve().parents[6] / "tests" / "carry_storage_probe"
    run = subprocess.run([str(probe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "verified both shares"


def test_round_trip_of_planner_probabilities():
    """All nine lookup columns, all density bytes and distinct banks for all 32 publishing lanes."""
    probe = Path(__file__).resolve().parents[6] / "tests" / "carry_storage_probe"
    run = subprocess.run([str(probe), "--probabilities"], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr


def test_round_trip_of_fold_image_and_page_orders():
    """Check each permutation, the second state head, both slices and 32-bit leaf boundaries."""
    probe = Path(__file__).resolve().parents[6] / "tests" / "carry_storage_probe"
    run = subprocess.run([str(probe), "--orders"], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr


def test_round_trip_of_header_and_payload_reuse():
    """Different rates of header and payload wrap, zero records and unequal stream ends."""
    probe = Path(__file__).resolve().parents[6] / "tests" / "carry_storage_probe"
    run = subprocess.run([str(probe), "--queues"], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
