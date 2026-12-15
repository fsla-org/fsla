# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The planning op against exact mask projections on central carry draws."""
from __future__ import annotations

import pytest

from csrc.fsla.src.carry_plan.tests.record import check_plan
from fsla.ops.carry_plan import plan_carry
from measure.cells import carry_cells, realize
from measure.subjects import bundle_of
from tests.descriptors import call_descriptor


@pytest.mark.cuda
@pytest.mark.parametrize("cell", carry_cells(tier="oracle"), ids=lambda cell: cell.name)
def test_published_plan_and_ranges(cell):
    routes, values, masks, density = bundle_of(cell, realize(cell))
    widths = routes.aligned_topology.widths
    heads = routes.batch * routes.term_planes, routes.batch * routes.write_heads
    call = call_descriptor(routes, values, serving="carry_plan")
    packed = plan_carry(masks, density, widths, heads, routes.tokens, values.shape[-1], call)
    check_plan(packed.cpu(), masks, widths, values.shape[-1], routes.tokens, heads[1])
