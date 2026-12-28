# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Graph edges, state and outputs on the same launch paths, bare and in the standard stopwatch."""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from fsla_devtools.compare import Cell, assert_slots_close
from fsla_devtools.timing.stopwatch import Replay

import fsla
from fsla.ops.carry import carry
from fsla.ops.produce import produce_decode, produce_prefill
from fsla.ops.window import window_of
from fsla.oracle.naive import naive_fsla
from fsla.routing.composition import compose
from fsla.state_format import bytes_equal
from tests.descriptors import call_descriptor
from tests.integration.graph_edges import driver_version, inspect_graph
from tests.integration.stream_discipline import production_allocations
from tests.oracle.cells import carry_rule_cells, prefill_readout_cell, prefill_state_cell, stored_step
from tests.oracle.chunked import recurrence
from tests.oracle.metrics import errors
from tests.oracle.tolerances import CARRY_STATE, DECODE_STATE, DECODE_Y, PREFILL_READOUT, PREFILL_STATE


def _fixture(width, sparse, device):
    """One-hot or uniform rows and signed permutations make routing and projection exact at their storage seams."""
    activation = fsla.entmax(1.5) if sparse else fsla.softmax()
    term = fsla.RoutingTerm((activation, activation), gain=False)
    routing = fsla.Routing(topology=(16, 16), write=term, read=(term,) * (2 if sparse else 1))
    layer = fsla.FSLA(routing, hidden_size=256, num_heads=2, d_v=width).to(device).eval()
    layer.route_W.zero_()
    if sparse:
        layer.route_W[:, ::16, 0] = 4
        layer.route_W[:, 1::16, 1] = 4
    layer.v_proj.weight.zero_()
    layer.o_proj.weight.zero_()
    i = torch.arange(2 * width, device=device)
    column = i + (i // width) * (layer.op_d_v - width)
    layer.v_proj.weight[column, i] = 1
    layer.o_proj.weight[255 - i, column] = -1
    tokens = torch.arange(4 * 256, device=device).view(4, 1, 1, 256).remainder(13).sub(6).bfloat16()
    tokens[..., :2] = 0
    tokens[::2, ..., 0] = 1
    tokens[1::2, ..., 1] = 1
    return layer, tokens


def _oracle(layer, x, before, allowance, scope, operands=None):
    if operands is None:
        x64 = x.double()
        _, v, read, write = compose(x64, layer.routing, layer.routing.layout(), layer._weights(x64))
    else:
        routes, v = operands
        read, write = routes.dequantized()
    topology = layer.routing.topology
    y, after = naive_fsla(v.double(), read, write, topology, None, initial_state=before, output_final_state=True)
    state, allowance = stored_step(after, before, topology.D, allowance)
    if scope == "layer":
        y = y[..., :layer.d_v].flatten(2) @ layer.state_dict()["o_proj.weight"].double().T
    return y, state, allowance


@pytest.mark.parametrize("sparse", [True, False])
@torch.no_grad()
def test_controlled_projection_and_reference_chain(sparse):
    layer, tokens = _fixture(45, sparse, "cpu")
    state, allowance = torch.zeros(1, 2, 256, 49, dtype=torch.float64), None
    for x in tokens:
        operands = produce_decode(x, layer.routing, layer._weights(x))
        op, op_state, _ = _oracle(layer, x, state, allowance, "op", operands)
        y, state, allowance = _oracle(layer, x, state, allowance, "layer")
        assert y.dtype == state.dtype == torch.float64
        assert torch.count_nonzero(y)
        assert_slots_close(op_state, state, rule=DECODE_STATE, what="control state")
        assert_slots_close(-op[..., :45].flatten(2), y.flip(-1)[..., :90], rule=DECODE_Y, what="control projection")
    expected_mass = torch.full((1, 2), len(tokens), dtype=torch.float64)
    torch.testing.assert_close(state[..., -1].sum(-1), expected_mass, rtol=0, atol=0)


@torch.no_grad()
def test_only_layer_decode_requests_dependent_launch(monkeypatch):
    from fsla.ops import decode as decode_ops

    layer, tokens = _fixture(64, False, "cpu")
    x = tokens[0]
    state = object()
    requested = []

    def record(routes, values, target, *, decay, dependent):
        assert target is state
        requested.append(dependent)
        return values, target

    monkeypatch.setattr(decode_ops, "run_step", record)
    monkeypatch.setattr("fsla.layer.run_step", record)
    fsla.decode_step(*produce_decode(x, layer.routing, layer._weights(x)), state)
    layer._decode(x, state, output="projected")
    layer(x, continuation=fsla.LayerContinuation(state=state))
    assert requested == [False, True, True]


@production_allocations()
def _capture(call, reset, timed):
    if timed:
        return Replay(call, reset).graph
    call()
    if reset:
        reset()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        call()
    graph.instantiate()
    return graph


@pytest.fixture
def evidence(request):
    """Keep the graph and observations even when an assertion fails."""
    row = {"case": request.node.nodeid, "driver": driver_version(), "toolkit": torch.version.cuda,
           "device": torch.cuda.get_device_name(), "overlap": None, "steps": []}
    yield row
    outputs = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
    if outputs:
        path = Path(outputs) / f"{request.node.name}.json"
        path.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


def _check_graph(graph, visits, timed, evidence, *, full=False):
    observed = inspect_graph(graph)
    evidence.update(graph=asdict(observed), order=observed.order(), expected_visits=visits, stopwatch=timed,
                    captured=False)
    try:
        observed.check(visits, timed=timed, projected_out=full)
    except AssertionError as error:
        evidence["edge_failure"] = str(error)
        raise
    evidence["captured"] = True


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.no_grad()
def test_projection_graph_keeps_strided_batches_and_writes_only_logical_rows(dtype):
    """A signed permutation makes the BF16 results exact, with gaps on both sides of each output."""
    layer, _ = _fixture(64, False, "cuda")
    vectors = torch.randn(3, 256, 128, dtype=torch.bfloat16, device="cuda")
    out = torch.full((3, 513, 256), 17, dtype=dtype, device="cuda")

    def project():
        return layer.o_proj.project(vectors[:, :255], dtype, out[:, 256:511])

    graph = _capture(project, None, False)
    if dtype == torch.bfloat16:
        for node in inspect_graph(graph).nodes:
            assert node.kind != "MEMCPY" and "direct_copy_kernel_cuda" not in node.kernel
    vectors.neg_()
    out.fill_(17)
    graph.replay()
    assert (out[:, :256] == 17).all() and (out[:, 511:] == 17).all()
    logical = out[:, 256:511].flip(-1)
    assert torch.equal(logical[..., :128], -vectors[:, :255].to(dtype))
    assert not logical[..., 128:].any()


@pytest.mark.cuda
@pytest.mark.parametrize("scope", ["op", "projected", "layer"])
@pytest.mark.parametrize(("width", "sparse"), [(45, True), (64, False), (71, True), (101, False), (128, True)])
@pytest.mark.parametrize("timed", [False, True], ids=["plain", "stopwatch"])
@torch.no_grad()
def test_decode_graph(scope, width, sparse, timed, evidence):
    layer, tokens = _fixture(width, sparse, "cuda")
    token = tokens[0].clone()
    state = layer.new_state(1, token.device)
    eager = state.clone()
    entry = state._plane.clone()
    operands = produce_decode(token, layer.routing, layer._weights(token)) if scope == "op" else None

    def call(target):
        if scope == "op":
            y, updated = fsla.decode_step(*operands, target)
        elif scope == "projected":
            return layer._decode(token, target, output="projected")
        else:
            y, continuation = layer(token, continuation=fsla.LayerContinuation(state=target))
            updated = continuation.state
        assert updated is target
        return y

    def launch():
        nonlocal output
        output = call(state)

    output = None
    graph = _capture(launch, lambda: state._plane.copy_(entry), timed)
    addresses = output.data_ptr(), state._plane.data_ptr()
    visits = ("decode",) if scope == "op" else ("produce_decode", "decode")
    _check_graph(graph, visits, timed, evidence, full=scope == "layer")
    evidence["configured"] = {"dependent": scope != "op", "test": "test_only_layer_decode_requests_dependent_launch"}
    # Repeat the first token alone from a clean state, then consume the chain with no intervening reset.
    for sequence in (tokens[:1], tokens):
        for target in (state, eager):
            target._plane.copy_(entry)
        reference = torch.zeros(state.shape, device=token.device, dtype=torch.float64)
        allowance = None
        for index, x in enumerate(sequence):
            token.copy_(x)
            if operands is not None:
                routes, v = produce_decode(token, layer.routing, layer._weights(token))
                for a, b in zip(operands[0].tensors(), routes.tensors(), strict=True):
                    a.copy_(b)
                operands[1].copy_(v)
            y, reference, allowance = _oracle(layer, x, reference, allowance, scope, operands)
            before = state._plane.clone()
            direct = call(eager)
            graph.replay()
            assert addresses == (output.data_ptr(), state._plane.data_ptr())
            assert bytes_equal(state._plane, eager._plane)
            assert not bytes_equal(before, state._plane)
            step = {"index": index, "reset": index == 0}
            evidence["steps"].append(step)
            for label, got, result in (("eager", direct, eager), ("replay", output, state)):
                logical = result.materialize()
                step[label] = {"y": errors(got, y), "state": errors(logical, reference)}
                assert_slots_close(got, y, rule=DECODE_Y, what=label + " y")
                assert_slots_close(logical, reference, rule=DECODE_STATE, what=label + " state",
                                   cell=Cell(upstream_atol=allowance))


@pytest.mark.cuda
@pytest.mark.parametrize("timed", [False, True], ids=["plain", "stopwatch"])
@torch.no_grad()
def test_carry_state_graph(timed, evidence):
    layer, tokens = _fixture(64, False, "cuda")
    x = tokens[0].repeat(1, 64, 1)
    routes, values, masks, density = produce_prefill(x, layer.routing, layer._weights(x))
    state = layer.new_state(1, x.device)
    descriptor = call_descriptor(routes, values, state, serving="carry")

    def launch():
        carry(routes, values, masks, density, descriptor, state_out=state._plane)

    read, write = routes.dequantized()
    _, reference = naive_fsla(values, read, write, routes.topology, None, output_final_state=True)
    cell = carry_rule_cells(routes, values, reference)[2]
    evidence["configured"] = {"dependent": True, "planned": False}
    launch()
    eager = state.materialize()
    graph = _capture(launch, state._plane.zero_, timed)
    _check_graph(graph, ("carry_plan", "carry"), timed, evidence)
    for label in ("eager", "replay", "reset"):
        if label != "eager":
            state._plane.zero_()
            graph.replay()
        logical = eager if label == "eager" else state.materialize()
        evidence["steps"].append({label: errors(logical, reference)})
        assert_slots_close(logical, reference, rule=CARRY_STATE, what=label + " state", cell=cell)


@pytest.mark.cuda
@pytest.mark.parametrize("intervening", [False, True])
@torch.no_grad()
def test_public_step_after_producer_is_an_ordinary_launch(intervening):
    """A producer on the stream does not turn a ready-input op into a layer decode."""
    layer, tokens = _fixture(64, False, "cuda")
    x = tokens[0]
    state = layer.new_state(1, x.device)

    def call():
        routes, v = produce_decode(x, layer.routing, layer._weights(x))
        if intervening:
            v.neg_()
        return fsla.decode_step(routes, v, state)

    graph = _capture(call, state._plane.zero_, False)
    observed = inspect_graph(graph)
    order = observed.order()
    producers = [j for j, i in enumerate(order) if observed.nodes[i].family == "produce_decode"]
    decoders = [j for j, i in enumerate(order) if observed.nodes[i].family == "decode"]
    assert len(producers) == len(decoders) == 1
    assert decoders[0] - producers[0] == 1 + int(intervening)
    assert all((e.dependency, e.from_port, e.to_port) == (0, 0, 0) for e in observed.edges)
    with pytest.raises(AssertionError):
        observed.check(("produce_decode", "decode"), timed=False)


@pytest.mark.cuda
@pytest.mark.parametrize(("scope", "order"), [
    ("op", None), ("projected", fsla.HeadFirst), ("projected", fsla.TokenFirst),
    ("layer", fsla.HeadFirst), ("layer", fsla.TokenFirst),
])
@pytest.mark.parametrize("mode", ["stateless", "retaining", "continued"])
@pytest.mark.parametrize("timed", [False, True], ids=["plain", "stopwatch"])
@torch.no_grad()
def test_prefill_graph(scope, order, mode, timed, evidence):
    """Both orders split heads and tokens. The op consumes a single ready bundle."""
    layer, tokens = _fixture(64, False, "cuda")
    window = window_of()
    selections = []

    def choose(context):
        selections.append(context)
        return order(max_tokens=window, max_heads=1)

    if order:
        layer.execution = choose
    length = {"stateless": 2 * window if order else 64, "retaining": 2 * window, "continued": 2 * window + 17}[mode]
    if scope == "op" and mode == "continued":
        length = window + 64
    x = tokens[:, 0].transpose(0, 1).repeat(1, (length + 3) // 4, 1)[:, :length].contiguous()
    state = None if mode == "stateless" else layer.new_state(1, x.device)
    if mode == "continued":
        layer._prefill(x[:, :64], state, output="projected")
    entry = None if state is None else state._plane.clone()
    initial = None if state is None else state.materialize().double()
    eager = None if state is None else state.clone()
    operands = produce_prefill(x, layer.routing, layer._weights(x)) if scope == "op" else None

    def call(target):
        if scope == "op":
            y, after = fsla.prefill(*operands, state=target)
        elif scope == "projected":
            y, after = layer._prefill(x, target, output="projected")
        else:
            continuation = None if target is None else fsla.LayerContinuation(state=target)
            y, updated = layer(x, continuation=continuation)
            after = updated.state
        assert after is target
        return y

    def launch():
        nonlocal output
        output = call(state)

    def reset():
        if state is not None:
            state._plane.copy_(entry)

    direct = call(eager)
    output = None
    graph = _capture(launch, reset, timed)
    body = ("carry_plan", "carry", "intra", "readout")
    if scope == "op":
        routes, v, _, _ = operands
        read, write = routes.dequantized()
        visits = body
    else:
        visits = (("produce_prefill",) + body) * (layer.num_heads * (-(-length // window)))
        x64 = x.double()
        routes, v, read, write = compose(x64, layer.routing, layer.routing.layout(), layer._weights(x64))
    _check_graph(graph, visits, timed, evidence, full=scope == "layer")
    selected = len(selections)
    ref = recurrence(v, read, write, routes.topology.widths, entry=initial)
    y = ref.y()
    cell = prefill_readout_cell(routes, v, y, initial)
    state_cell = prefill_state_cell(routes, v, ref.state, initial)
    for label in ("eager", "replay", "reset"):
        if label != "eager":
            reset()
            graph.replay()
        got = direct if label == "eager" else output
        if scope == "layer":
            # Invert the fixture's signed permutation to grade the result in the readout's logical slots.
            assert got.shape == x.shape and not got[..., :128].count_nonzero()
            got = -got.flip(-1)[..., :128].reshape(y.shape)
        stats = {"y": errors(got, y)}
        evidence["steps"].append({label: stats})
        assert_slots_close(got, y, rule=PREFILL_READOUT, what=label + " prefill", cell=cell)
        if state is not None:
            logical = (eager if label == "eager" else state).materialize()
            stats["state"] = errors(logical, ref.state)
            assert_slots_close(logical, ref.state, rule=PREFILL_STATE, what=label + " state", cell=state_cell)
    if state is not None and order:
        token = tokens[1]
        y_next, state_next, allowance = _oracle(layer, token, ref.state, None, "layer")
        value, after = layer(token, continuation=fsla.LayerContinuation(state))
        assert after.state is state
        assert_slots_close(value, y_next, rule=DECODE_Y, what="next token")
        assert_slots_close(state.materialize(), state_next, rule=DECODE_STATE, what="next state",
                           cell=Cell(upstream_atol=allowance))
    assert len(selections) == selected


_CARRY = "carry-alt-k4-16x16-T1024-s59245"
_LAYER = "layer-alt-entmax1.5-16x16-T128-h2-dec8-fp32-s4"
_PREFILL = ("carry_plan", "carry", "intra", "readout")
_SUBJECTS = (
    ("kernel_produce_prefill", _LAYER, ("produce_prefill",)),
    ("kernel_produce_decode", _LAYER, ("produce_decode",)),
    ("kernel_decode", "decode-alt-k4-64x64-q2-dv32-s7102", ("decode",)),
    ("kernel_carry_plan", _CARRY, ("carry_plan",)),
    ("kernel_carry", _CARRY, ("carry",)),
    ("kernel_intra", _CARRY, ("intra",)),
    ("kernel_readout", _CARRY, ("readout",)),
    ("op_prefill_synthetic_stateless", _CARRY, _PREFILL),
    ("op_prefill_synthetic_retaining", _CARRY, _PREFILL),
    ("op_prefill_continued", "layer-alt-entmax1.5-16x16x16x16-T1024-q4-h4-g4-ctx4096-s7431", _PREFILL),
)


def test_diagnostic_cases_name_registered_subjects():
    from measure.cells import by_name
    from measure.subjects import applicable

    for arm, name, _ in _SUBJECTS:
        assert arm in applicable(by_name(name))


@pytest.mark.cuda
@pytest.mark.parametrize(("arm", "name", "visits"), [
    pytest.param(arm, name, visits, id=arm)
    for arm, name, visits in _SUBJECTS
])
@pytest.mark.parametrize("timed", [False, True], ids=["plain", "stopwatch"])
@torch.no_grad()
def test_registered_launch_graph(arm, name, visits, timed, evidence):
    """Capture each real builder's launch with its prepared storage. Per-kernel oracle tests grade the numbers."""
    from measure.cells import by_name
    from measure.cells.layer import build
    from measure.subjects import SUBJECTS

    cell = by_name(name)
    fixture = build(cell) if cell.kind == "layer" else {"cell": cell}
    launch = SUBJECTS[arm].build(fixture)
    graph = _capture(launch.call, launch.reset, timed)
    evidence["cell"] = name
    _check_graph(graph, visits, timed, evidence)
    for _ in range(2):
        if launch.reset:
            launch.reset()
        graph.replay()
    torch.cuda.synchronize()


@pytest.mark.cuda
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("offset", [0, 1])
@torch.no_grad()
def test_hidden_slice_graph_reloads_each_sequence(decode, offset):
    """Replay after changing both sequences. The offset case captures the alignment copy too."""
    layer, _ = _fixture(64, True, "cuda")
    length = 1 if decode else 65
    source = torch.full((2, length + 2, 256), torch.nan, dtype=torch.bfloat16, device="cuda")
    x = source.flatten(1)[:, 256 + offset:256 * (length + 1) + offset].view(2, length, 256).normal_()
    weights = layer._weights(x)
    produce = produce_decode if decode else produce_prefill

    def planes(part):
        routes, values, *extra = produce(part, layer.routing, weights)
        blocks = routes.read + routes.write
        masks = [] if decode else [*extra[0].tensors(), extra[1]]
        return [values, *(b.data for b in blocks), *(b.scale for b in blocks), *masks]

    def launch():
        nonlocal captured
        captured = planes(x)

    captured = None
    graph = _capture(launch, None, False)
    for _ in range(2):
        x.normal_()
        graph.replay()
        for got, want in zip(captured, planes(x.contiguous()), strict=True):
            assert torch.equal(got, want)
