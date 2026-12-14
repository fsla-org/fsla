"""THE PRODUCER'S CALL FACTS (fsla/ops/produce.py): the call refuses an activation the kernel does not solve, by name. The
producer's kernel is not built, so no kernel header binds the solve's codes.

Symbols: none.
"""
from __future__ import annotations

import pytest

from fsla.ops import produce


def test_the_call_refuses_an_activation_the_kernel_does_not_solve_by_name():
    from fsla.routing.types import OpaqueActivation, entmax, softmax, tied

    assert [produce._code(a) for a in (softmax(), entmax(1.5), entmax(2.0))] == [0, 1, 2]
    assert produce._code(tied()) == produce._TIED
    with pytest.raises(ValueError, match="solves softmax and entmax at alpha 1.5 and 2"):
        produce._code(OpaqueActivation())
