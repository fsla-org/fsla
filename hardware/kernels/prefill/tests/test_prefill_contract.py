# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PREFILL'S CONTRACT AT ITS DESCRIPTOR (docs/specs/interface/decay.md), on a card: A DECAY IS DECODE'S. No
descriptor, guaranteed or owed, holds a prefill that decays, so its call is refused when its descriptor is made -- as a
call outside the contract, before any kernel could run. The op against the fp64 recurrence is its oracle
(`hardware/kernels/prefill/tests/oracle_pair.py`)."""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.cuda


def test_a_prefill_with_a_decay_is_outside_the_contract():
    from measure.cells import by_name, realize
    from measure.subjects import bundle_of
    from tests.descriptors import prefill_descriptor

    spec = by_name("carry-alt-k4-256x256-T1024-s26361")
    routes, values, _masks, _density = bundle_of(spec, realize(spec))
    with pytest.raises(RuntimeError, match="outside FSLA's prefill contract"):
        prefill_descriptor(
            routes.topology,
            d_v=values.shape[-1],
            decay=True,
            tokens=routes.tokens,
            batch_terms=routes.batch * routes.term_planes,
            stateful=False,
            device=routes.device,
        )
