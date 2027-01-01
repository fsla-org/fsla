# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""fsla's reading of the central cells (`measure/cells`): every central layer cell's routing is an FSLA declaration
the layer accepts. Host checks use deterministic draws."""
from __future__ import annotations

import dataclasses

from fsla_devtools.cells import build, central

from measure.cells import carry_cells
from measure.cells.layer import PARTS, Fixture, routing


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


def test_a_dense_layer_cell_builds_the_layer_of_its_alternating_partner_of_one_seed():
    """The sweep's dense cell takes its alternating partner's seed: the pair's layers are built from the same random
    stream, so every parameter is the same tensor and the routing alone differs."""
    import torch

    cells = {c.name: c for c in map(build, central().cells.values()) if c.kind == "layer"}
    pairs = []
    for name, dense in cells.items():
        alt = cells.get(name.replace("layer-dense-softmax-", "layer-alt-entmax2-", 1)) if "-dense-" in name else None
        if alt is not None and alt.seed == dense.seed and 7400 < dense.seed < 7500:
            pairs.append((dense, alt))
    assert {d.routing.N for d, _ in pairs if not d.decode_steps} == {256, 4096, 65536, 1048576}
    assert all(d.seed == (7430 if d.decode_steps else 7401) for d, _ in pairs)
    for dense, alt in pairs:
        layers = [Fixture(PARTS, cell=dataclasses.replace(c, tokens=64), device="cpu")["layer"] for c in (dense, alt)]
        assert layers[0].state_dict().keys() == layers[1].state_dict().keys(), dense.name
        for key, value in layers[0].state_dict().items():
            assert torch.equal(value, layers[1].state_dict()[key]), (dense.name, key)


def test_shared_weights_survive_changes_to_router_geometry_and_prompt_shape():
    import torch
    from fsla_devtools.cells import cell

    from measure.cells.layer import seeded_layer

    root = cell("layer-alt-entmax2-16x16x16x16-T65536-w2048-q4-h4-g2-s7401")
    before = torch.random.get_rng_state()
    centre = seeded_layer(root, "cpu")
    for spec in (cell("layer-alt-entmax2-256x256-T65536-w2048-q4-h4-g2-s7401"),
                 cell("layer-alt-entmax2-16x16x16x16-T65536-w2048-q8-h4-g2-s7401"),
                 dataclasses.replace(root, B=4, tokens=128)):
        other = seeded_layer(spec, "cpu")
        assert torch.equal(centre.v_proj.weight, other.v_proj.weight)
        assert torch.equal(centre.o_proj.weight, other.o_proj.weight)
        if spec.routing == root.routing:
            assert torch.equal(centre.route_W, other.route_W)
    assert torch.equal(before, torch.random.get_rng_state())


def test_gain_sweep_scales_only_the_routing_projection():
    import torch
    from fsla_devtools.cells import cell

    def weights(suffix):
        spec = cell(f"layer-alt-entmax2-16x16x16x16-T65536-w2048-q4-h4{suffix}-s7401")
        return Fixture(PARTS, cell=spec, device="cpu")["layer"].state_dict()

    unit = weights("")
    assert "route_W" in unit
    for gain in (0.25, 0.5, 2, 4):
        scaled = weights(f"-g{gain}")
        assert scaled.keys() == unit.keys()
        for key, value in unit.items():
            expected = value * gain if key == "route_W" else value
            assert torch.equal(scaled[key], expected), (gain, key)


def test_sparsemax_gain_changes_live_digits_on_matched_inputs():
    import torch
    from fsla_devtools.cells import cell, layer

    from fsla.routing.composition import route_logits, routing_levels
    from measure.cells.layer import seeded_layer

    stem = "layer-alt-entmax2-16x16x16x16-T65536-w2048-q4-h4"
    spec = cell(f"{stem}-s7401")
    x = layer.realize(dataclasses.replace(spec, tokens=128), device="cpu").x
    counts = []
    with torch.no_grad():
        for suffix in ("-g0.25", "-g0.5", "", "-g2", "-g4"):
            model = seeded_layer(cell(f"{stem}{suffix}-s7401"), "cpu")
            logits, _ = route_logits(x, model.routing, model._weights(x))
            live = {}
            routing_levels(logits, model.routing.layout(), support=live)
            assert set(live) == {(0, 0), (0, 2)} | {(term, level) for term in range(1, 5) for level in (1, 3)}
            counts.append(torch.stack([mask.float().sum(-1).mean() for mask in live.values()]))
    support = torch.stack(counts)
    print("Mean live digits per sparse factor in gain order", support.tolist())
    assert (support[1:] < support[:-1]).all()


def test_a_cells_dense_levels_are_those_its_routing_states():
    """What `bundle_of` tells the masks' helper: a row a read term and the write's, a level dense where the cell says so,
    and no word at all where the cell states no pattern."""
    from measure.cells import carry_cells
    from measure.subjects import dense_levels

    named = {cell.name: cell for cell in carry_cells()}
    centre = named["carry-alt-k2-16x16x16x16-T65536-q4-h4-s30518"]
    assert dense_levels(centre, 4) == ((True, False, True, False),) * 4 + ((False, True, False, True),)
    corners = [cell for cell in named.values() if not cell.routing.write]
    assert corners and all(dense_levels(cell, 1) is None for cell in corners)
