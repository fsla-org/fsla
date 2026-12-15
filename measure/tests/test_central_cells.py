# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""fsla's reading of the central cells (`measure/cells`): every central layer cell's routing is an FSLA declaration
the layer accepts. No GPU: nothing here draws a cell."""
from __future__ import annotations

from fsla_devtools.cells import build, central

from measure.cells import carry_cells
from measure.cells.layer import routing


def test_every_layer_cells_routing_is_a_declaration_the_layer_accepts():
    """A layer cell states its routing in `fsla.Routing`'s terms; the declaration it names constructs, and lays out at
    the cell's group (its read terms)."""
    layers = [c for c in map(build, central().cells.values()) if c.kind == "layer"]
    assert layers
    for cell in layers:
        declared = routing(cell)
        assert declared.topology.widths == cell.routing.topology, cell.name
        assert declared.layout().read_terms == cell.group, cell.name


def test_the_oracle_tier_is_a_selection_of_the_central_carry_cells():
    oracle = carry_cells(tier="oracle")
    assert oracle and all(c.tier in ("oracle", "both") for c in oracle)
    assert set(oracle) <= set(carry_cells())
