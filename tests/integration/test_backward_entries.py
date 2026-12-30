# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Host checks of the isolated backward fixtures, comparison slots and reset behavior."""

from dataclasses import replace

import pytest
import torch
from fsla_devtools.cells.layer import realize

from csrc.fsla.src.carry_backward_plan.tests.oracle_pair import Span, carry_backward_plan, carry_backward_plan_write
from csrc.fsla.src.carry_backward_read.tests.oracle_pair import carry_backward_read, carry_backward_read_boundary
from csrc.fsla.src.carry_backward_write.tests.oracle_pair import carry_backward_write, carry_backward_write_boundary
from csrc.fsla.src.intra_backward.tests.oracle_pair import intra_backward
from csrc.fsla.src.produce_prefill_backward.tests.oracle_pair import produce_prefill_backward
from csrc.fsla.src.readout_backward.tests.oracle_pair import readout_backward
from fsla.ops import backward
from fsla.ops._ext import KernelNotBuilt, owed_descriptor
from fsla.ops.constants import READOUT_EPS
from fsla.ops.produce import Produced, produce_prefill
from measure.backward import prepare
from measure.cells import by_name
from measure.cells.layer import seeded_layer
from measure.subjects import SUBJECTS
from tests.oracle.backward_inputs import attention_inputs

PAIRS = (readout_backward, carry_backward_read, carry_backward_write, intra_backward, produce_prefill_backward)
CELL = "layer-w.entmax2.softmax-r.tied.entmax2-r.softmax.softmax-r.entmax2.tied-4x5-T40-w96-b3-q3-dv32-h2-s7"


def _uniform_saves(x, routing, weights, *, lo, whole_tiles):
    """Zero route weights and biases give uniform activations, exact unit digits and zero residual."""
    assert lo and whole_tiles
    routes, values, masks, density = produce_prefill(x, routing, weights, whole_tiles=True)
    residues = tuple(tuple(torch.zeros_like(b.data) for b in side) for side in (routes.read, routes.write))
    b, t, h, _ = values.shape
    gains = torch.zeros(b, h, routing.gain_columns, t)
    gains[..., :x.shape[1]] = torch.nn.functional.softplus(weights.gain_bias).unsqueeze(-1)
    maxima = torch.zeros(b, h, len(routing.layout().maximum_sides), t)
    maxima[..., :x.shape[1]] = 1.0 / routes.topology.widths[0]
    return Produced(routes, values, masks, density, residues, gains, maxima)


@pytest.fixture
@torch.no_grad()
def fixture(monkeypatch):
    cell = by_name(CELL)
    layer = seeded_layer(cell, "cpu", bias=True)
    layer.route_W.zero_()
    fx = dict(cell=cell, layer=layer, x=realize(cell, device="cpu").x)
    monkeypatch.setattr("measure.backward.launch_prefill", _uniform_saves)
    monkeypatch.setattr("tests.oracle.backward_inputs.window_of", lambda: 16)
    monkeypatch.setattr(backward, "device_index", lambda device: 0)
    monkeypatch.setattr(backward, "attention_descriptor", lambda *args: owed_descriptor(args[-1]))
    monkeypatch.setattr(backward, "projection_descriptor", lambda *args: owed_descriptor("produce_prefill_backward"))
    return fx


@pytest.mark.parametrize("pair", PAIRS, ids=lambda p: p.name)
@torch.no_grad()
def test_backward_subject_and_oracle_share_the_binding(fixture, pair):
    call = prepare(pair.name, fixture)
    expected, _ = pair.reference(call)
    assert expected.keys() == call.outputs.keys() <= pair.slots.keys()
    for slot, value in expected.items():
        assert value.dtype == torch.float64 and value.shape == call.outputs[slot].shape
        assert torch.isfinite(value).all()
    assert any(value.any() for value in expected.values())

    # Both clients select only this entry. An owed descriptor must propagate to the caller.
    with pytest.raises(KernelNotBuilt, match=pair.name):
        pair.subject(call)
    with pytest.raises(KernelNotBuilt, match=pair.name):
        SUBJECTS[f"kernel_{pair.name}"].build(fixture)

    # Use a write-only stand-in to verify that repeated trials restore every destination.
    def write():
        for tensor in call.outputs.values():
            tensor.fill_(1)

    trial = replace(call, bind=lambda: write).launch()
    trial.call()
    assert all((v == 1).all() for v in trial.outputs)
    trial.reset()
    assert all(not v.any() for v in trial.outputs)


@pytest.mark.parametrize("pair,slot", [(carry_backward_read_boundary, "state_out"),
                                       (carry_backward_write_boundary, "d_state_in")])
@torch.no_grad()
def test_partial_window_consumes_and_updates_scan_boundary(fixture, monkeypatch, pair, slot):
    # A single partial window isolates the boundary's contribution to every local derivative.
    monkeypatch.setattr("tests.oracle.backward_inputs.window_of", lambda: 64)
    monkeypatch.setattr("tests.oracle.backward_inputs.saved_fixture", lambda _: fixture)
    call = pair.prepare(fixture["cell"], {})
    initial = call.results()[slot].clone()
    if slot == "state_out":
        assert (initial[..., -1] > 0).all()
    else:
        mass = initial[..., -1]
        assert (mass > 0).any() and (mass < 0).any() and (mass == 0).any()  # Padding.
    expected, _ = pair.reference(call)
    assert expected.keys() == call.results().keys() <= pair.slots.keys()
    assert expected[slot].dtype == torch.float64 and expected[slot].shape == initial.shape
    assert torch.isfinite(expected[slot]).all() and (expected[slot] != initial).any()
    assert all(expected[name].any() for name in call.outputs)
    with pytest.raises(KernelNotBuilt, match=pair.name):
        pair.subject(call)

    # The comparison runs after the subject. Changing its destination must leave the oracle's seed intact.
    plane = call.inputs["replay"]._plane if slot == "state_out" else call.inputs["adjoint"]
    plane.zero_()
    assert not call.results()[slot].any()
    assert torch.equal(pair.reference(call)[0][slot], expected[slot])


@pytest.mark.parametrize("pair,consumer", [(carry_backward_plan, "read"), (carry_backward_plan_write, "write")])
@torch.no_grad()
def test_planner_coverage_and_consumer(fixture, monkeypatch, pair, consumer):
    from csrc.fsla.src.carry_backward_plan.tests.oracle_pair import Plan

    with pytest.raises(KernelNotBuilt, match="carry_backward_plan"):
        SUBJECTS[f"kernel_{pair.name}"].build(fixture)
    monkeypatch.setattr(backward, "plan_workspace", lambda *_args, **_kwargs: torch.empty(1, dtype=torch.uint8))
    call = prepare(pair.name, fixture)
    assert call.inputs["consumer"] == consumer
    with pytest.raises(KernelNotBuilt, match="carry_backward_plan"):
        pair.subject(Plan(call))

    # All logical digits are active on this draw. Split each projection at its padding boundary.
    r = call.made.routes
    # Hide the first writer's first active digit in both stored bytes. Projection still follows the masks.
    r.write[0].data[0, 0, 0, 0] = 0
    r.read[0].data[0, 0, 0, 0] = 0
    words = torch.tensor([-1, 255], dtype=torch.int32)
    spans = []
    for writer in range(r.batch * r.write_heads):
        for row in range(r.read_terms + 1):
            action = "deposit" if (row == r.read_terms) == (consumer == "read") else "contract"
            for level, width in enumerate(r.topology.widths):
                spans.append(Span(writer, row, level, action, 0, 1, words))
                spans.append(Span(writer, row, level, action, 1, width, words))
                spans.append(Span(writer, row, level, action, width, r.topology.padded_widths[level],
                                  torch.zeros_like(words)))
    expected, _ = pair.reference(Plan(call, tuple(spans)))
    assert torch.equal(expected["words"], torch.stack([span.words for span in spans]))
    with pytest.raises(AssertionError):
        pair.reference(Plan(call, tuple(spans[:-1])))
    with pytest.raises(AssertionError):
        pair.reference(Plan(call, (replace(spans[0], action="invalid"), *spans[1:])))


@torch.no_grad()
def test_readout_reciprocal_and_intra_inputs(fixture):
    readout = prepare("readout_backward", fixture)
    t = readout.tokens
    expected, _ = readout_backward.reference(readout)
    assert readout.outputs["r"].dtype == torch.float32
    assert readout.outputs["r"].shape == readout.inputs["den"].shape
    assert (expected["r"][:, :, 0] == 1 / READOUT_EPS).all()
    assert not expected["r"][:, :, t:].any()
    assert readout.bind.args[5] is readout.outputs["r"]

    intra = prepare("intra_backward", fixture)
    assert set(intra.inputs) == {"dy", "r", "d_den"}
    dy, r, dd = intra.bind.args[1:4]
    assert dy is intra.inputs["dy"] and r is intra.inputs["r"] and dd is intra.inputs["d_den"]
    assert dy.dtype == torch.bfloat16 and r.dtype == dd.dtype == torch.float32
    assert r.shape == dd.shape == dy.transpose(1, 2).shape[:-1]
    assert not dy[:, t:].any() and not r[:, :, t:].any() and not dd[:, :, t:].any()
    dn_ref, dd_ref = attention_inputs(intra)[-2:]
    scaled = dy[:, :t].double() * r[:, :, :t].transpose(1, 2).double().unsqueeze(-1)
    assert torch.equal(dn_ref, scaled) and torch.equal(dd_ref, dd[:, :, :t].transpose(1, 2))
