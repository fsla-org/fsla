# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE INTRA'S REFUSAL OF A WINDOW ITS CARRY DOES NOT SHARE (docs/specs/kernels/families.md#shared-facts): the carry adds
the pairs across its windows and the intra the pairs inside its own, so a dependent launch whose two kernels are compiled
for different windows would add some pairs twice. The op refuses it by name before it binds an operand."""
from __future__ import annotations

import pytest

from fsla.ops import intra as intra_ops


def test_a_dependent_launch_at_another_window_than_the_carrys_is_refused(monkeypatch):
    monkeypatch.setattr(intra_ops, "window", lambda: 4096)
    monkeypatch.setattr(intra_ops, "window_of", lambda: 1024)
    with pytest.raises(RuntimeError, match="would add some pairs twice"):
        intra_ops.intra(None, None, None, None, None, dependent=True)


def test_the_windows_are_compared_only_for_a_dependent_launch(monkeypatch):
    """Alone, the intra's window is its own: the launch goes on to bind its operands."""
    monkeypatch.setattr(intra_ops, "window", lambda: 4096)
    monkeypatch.setattr(intra_ops, "window_of", lambda: 1024)
    bound = []
    monkeypatch.setattr(intra_ops, "bind_intra", lambda *a, **k: bound.append(k["dependent"]) or (lambda: None))
    monkeypatch.setattr(intra_ops, "call_passes", lambda descriptor: [None])
    intra_ops.intra(None, None, None, None, None)
    assert bound == [False]
