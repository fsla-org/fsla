# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DEPTHS THE PREFILL'S DESCRIPTORS HOLD, for the op's oracle cells that go deeper
(`hardware/kernels/prefill/descriptors`).

A call deeper than the active descriptors' deepest lies in an OWED descriptor (`descriptors/owed`): the OP's call is refused by
name as the kernels the descriptor waits on, at the descriptor, before any kernel it launches runs. A test of one kernel makes
the descriptor for that kernel (`tests.descriptors.call_descriptor`'s `serving`), which an owed descriptor withholds only if it
waits on that kernel, so it takes no mark from here.
"""
from __future__ import annotations

import pytest

from hardware import registry

#: the deepest call the prefill's active descriptors hold
HELD_DEPTH = max(c.facts["levels"][1] for c in registry.contexts("prefill"))
#: the kernels the prefill's owed descriptors wait on
OWED_KERNELS = sorted({k for data in registry.owed_descriptors(kernel="prefill").values() for k in data["owed"]})


def owed_depth(spec) -> list:
    """The marks of a parametrized cell of the op deeper than the descriptors hold: the op's call is refused as the kernels
    the owed descriptors wait on, whichever kernel a test of the op is of; none for a held depth."""
    return [pytest.mark.requires_kernel(*OWED_KERNELS)] if len(spec.routing.topology) > HELD_DEPTH else []
