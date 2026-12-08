# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DEPTHS THE PREFILL'S DESCRIPTORS HOLD, for the oracle cells that go deeper (`hardware/kernels/prefill/descriptors`).

A call deeper than the active descriptors' deepest lies in an OWED descriptor (`descriptors/owed`): its call is refused by name
as the kernel it waits on not built, at the descriptor, before any kernel the test is of runs.
"""
from __future__ import annotations

import pytest

from hardware import registry

#: the deepest call the prefill's active descriptors hold
HELD_DEPTH = max(c.facts["levels"][1] for c in registry.contexts("prefill"))


def owed_depth(spec) -> list:
    """The marks of a parametrized cell deeper than the descriptors hold: its call is refused as the planning launch's kernel
    not built, whichever kernel the test is of; none for a held depth."""
    return [pytest.mark.requires_kernel("carry_plan")] if len(spec.routing.topology) > HELD_DEPTH else []
