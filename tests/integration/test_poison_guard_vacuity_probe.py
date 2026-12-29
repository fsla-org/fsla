"""NON-VACUITY self-gate for `tests/conftest.py`'s NaN-poison guard.

The probe compiles a one-line `torch.empty` call with a code object whose frame
resolves into the `fsla` package (filename + globals of a real fsla module),
because that is the guard's own activation predicate (`_is_called_from_fla`):
plain test-frame calls are deliberately unguarded. If this fails, the guard is
dead tree-wide and every poison finding it would have produced is being missed.
"""

import torch

from fsla.ops import decode as probe_mod


def test_the_nan_poison_guard_engages_in_this_tier():
    code = compile(
        "def _poison_probe(torch):\n    return torch.empty(8, dtype=torch.float32)",
        probe_mod.__file__, "exec")
    exec(code, probe_mod.__dict__)
    try:
        out = probe_mod.__dict__["_poison_probe"](torch)
    finally:
        probe_mod.__dict__.pop("_poison_probe", None)
    assert torch.isnan(out).all(), (
        "torch.empty called from a fsla frame was NOT NaN-poisoned: the conftest "
        "guard is dead in tests/integration (it must cover tests/oracle/ and "
        "tests/integration/ -- see _POISON_TIERS)")
