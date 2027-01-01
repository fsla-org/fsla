# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Complete boundaries over one deterministic layer fixture.

The CPU tests exercise the timing setup with a recording operation. The device tests grade the production call
against independent double precision, including logical output-map columns and the state left behind.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import pytest
import torch
from fsla_devtools.compare import Cell, assert_slots_close

from fsla.ops import decode as decode_ops
from fsla.ops.produce import _admitted, produce_prefill
from fsla.routing.composition import compose
from fsla.routing.projection import ProducerWeights
from measure import forward_facts as facts
from measure.cells import by_name
from measure.cells.layer import build
from measure.subjects import SUBJECTS
from tests.oracle.cells import stored_step
from tests.oracle.chunked import recurrence
from tests.oracle.forward import prefill_cells
from tests.oracle.metrics import errors
from tests.oracle.tolerances import BF16_RTOL, DECODE_STATE, DECODE_Y, PREFILL_READOUT, PREFILL_STATE

#: Subject names in op, projected and layer order.
CASES = {
    "stateless": ("op_prefill_stateless", "projected_prefill_stateless", "layer_prefill_stateless"),
    "retaining": ("op_prefill_retaining", "projected_prefill_retaining", "layer_prefill_retaining"),
    "continued": ("op_prefill_continued", "projected_prefill_continued", "layer_prefill_continued"),
    "populated": ("op_decode_populated", "projected_decode_populated", "layer_decode_populated"),
    "empty": ("op_decode_empty", "projected_decode_empty", "layer_decode_empty"),
}

PREFILL_CASES = (("stateless", 1), ("stateless", 4), ("retaining", 4), ("continued", 4), ("populated", 4))
NUMERICAL_CASES = ({f"{name}-{terms}-64" for mode, terms in PREFILL_CASES for name in CASES[mode]}
                   | {f"{name}-{terms}-{dv}" for name in CASES["empty"] for terms, dv in [(1, 64), (4, 45)]})


def _fixture(case, *, terms=4, dv=45, device="cpu", batch=1):
    base = by_name("layer-alt-entmax1.5-16x16-T128-w128-b2-h2-dec8-fp32-s4")
    routing = dataclasses.replace(base.routing, read=(base.routing.read[0],) * terms)
    spec = dataclasses.replace(base, B=batch, tokens=4, hidden=256, dv=dv, dtype="bf16", group=terms, routing=routing,
                               context=3 if case == "continued" else 0, decode_steps=int(case in ("empty", "populated")))
    fx = build(spec)
    fx["device"] = device
    total = spec.context + spec.tokens + spec.decode_steps
    fx["x"] = torch.arange(1, batch * total + 1, device=device).reshape(batch, total, 1).expand(
        batch, total, spec.hidden_size).bfloat16().contiguous()
    layer = fx["layer"]
    #: Uniform logits and large positive side-gain logits give exactly representable feature products in these
    #: power-of-two widths. A distinct value per head and a reversed output permutation expose flattening errors.
    with torch.no_grad():
        layer.route_W.zero_()
        layer.gain_bias.fill_(32)
        layer.v_proj.weight.zero_()
        layer.o_proj.weight.zero_()
        for head in range(spec.H):
            layer.v_proj.weight[head * layer.op_d_v:head * layer.op_d_v + dv, head] = head + 1
            layer.o_proj.weight[spec.hidden_size - 1 - head, head * layer.op_d_v + dv - 1] = 2
    return fx


def _floating(layer, x):
    w = layer._weights(x)
    weights = ProducerWeights(w.route_W.double(), None if w.route_bias is None else w.route_bias.double(),
                              w.gain_bias.double(), w.v_W.double())
    x = x.double()
    _, v, read, write = compose(x, layer.routing, _admitted(x, layer.routing, weights), weights)
    return v, read, write


def _stored(routes, v, *_):
    def side(name):
        return tuple(routes.rows(d, name).double() / 255 * scale.transpose(1, 2).double().unsqueeze(-1)
                     for d, scale in enumerate(routes.scales(name)))

    return v.double(), side("read"), side("write")


def _reference(layer, inputs, scope, entry=None, *, grade_prefill=False, tokens=None):
    v, read, write = _stored(*inputs) if scope == "op" else _floating(layer, inputs[0])
    if scope == "op" and tokens is not None:
        v = v[:, :tokens]
        read = tuple(x[:, :tokens] for x in read)
        write = tuple(x[:, :tokens] for x in write)
    rec = recurrence(v, read, write, layer.routing.widths, entry=entry)
    y = rec.y()
    cells = prefill_cells(read, write, v, y, rec.state, entry, layer.read_terms) if grade_prefill else None
    if scope == "layer":
        logical = y[..., :layer.d_v].flatten(2)
        y = logical @ layer.state_dict()["o_proj.weight"].double().T
    return y, rec.state, cells


@pytest.mark.parametrize("terms", [1, 4])
def test_logical_output_map_and_stored_operands_are_independent_references(terms):
    fx = _fixture("stateless", terms=terms)
    layer, x = fx["layer"], fx["x"]
    y, state, _ = _reference(layer, (x,), "projected")
    full, final, _ = _reference(layer, (x,), "layer")
    torch.testing.assert_close(final, state)
    torch.testing.assert_close(full[..., -1], 2 * y[..., 0, 44])
    torch.testing.assert_close(full[..., -2], 2 * y[..., 1, 44])
    assert full[..., :-2].count_nonzero() == 0
    assert y.shape == (1, 4, 2, 48)
    assert torch.all(state[..., -1] > 0)
    assert y[..., 45:].count_nonzero() == 0
    assert torch.all(y[:, 1:, :, :45] > y[:, :-1, :, :45])
    op_y, op_state, _ = _reference(layer, produce_prefill(x, layer.routing, layer._weights(x)), "op")
    torch.testing.assert_close(op_y, y, rtol=BF16_RTOL, atol=0)
    torch.testing.assert_close(op_state, state, rtol=BF16_RTOL, atol=0)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("batch", [1, 2])
def test_boundaries_and_metadata(monkeypatch, case, batch):
    import fsla.layer

    monkeypatch.setattr("fsla.execution.memory.step_bytes", lambda context, tokens: (384, 1024))
    events = []
    monkeypatch.setattr(decode_ops, "descriptor_of", lambda *a, **k: "step")
    monkeypatch.setattr(decode_ops, "scratch", lambda *a: None)

    def observe(route, v, state, kind):
        #: Each real token in this fixture has positive first-channel values. A layer prefill may add zero tile rows.
        lengths = v[..., 0, 0].count_nonzero(dim=1)
        assert (lengths == lengths[0]).all()
        events.append((kind, int(lengths[0]), state))
        if state is not None:
            state._plane.add_(1)
        return v, state

    def prefill(route, v, masks, density, *, state=None):
        return observe(route, v, state, "prefill")

    def into(route, v, masks, density, *, state, out, order=None):
        observe(route, v, state, "prefill")
        return out.copy_(v[:, :out.shape[1]])

    def step(route, v, state, **kwargs):
        return observe(route, v, state, "decode")

    monkeypatch.setattr(fsla, "prefill", prefill)
    monkeypatch.setattr("fsla.execution.prefill._prefill_into", into)
    monkeypatch.setattr(fsla, "decode_step", step)
    monkeypatch.setattr(fsla.layer, "run_step", step)
    actual, launches = {}, []
    for name in CASES[case]:
        fx = _fixture(case, batch=batch)
        layer, spec = fx["layer"], fx["cell"]
        maps = []
        project = layer.o_proj.project

        def output_map(*args, project=project, maps=maps):
            maps.append("map")
            return project(*args)

        monkeypatch.setattr(layer.o_proj, "project", output_map)
        events.clear()
        launch, built = facts.prepare(SUBJECTS[name], fx)
        launches.append(launch)
        json.dumps(built)
        assert built["scope"] == name.split("_")[0]
        prefix = {"continued": 3, "populated": 4}.get(case, 0)
        steps = 1 if case in ("empty", "populated") else 4
        assert (built["context"], built["tokens"], built["segments"]) == (prefix, steps, [steps])
        assert (built["prefix_plan"] is not None) == bool(prefix)
        if prefix:
            assert built["prefix_plan"]["segments"] == [prefix]
            assert built["prefix_plan"]["working_memory_bytes"] > 0
        if built["scope"] != "op" and steps > 1:
            assert built["strategy"] == "HeadFirst"
            assert built["working_memory_bytes"] > 0
        else:
            assert built["strategy"] is None and built["working_memory_bytes"] is None
        assert built["prefix_source"] == ("production" if prefix else ("none" if case == "stateless" else "empty"))
        assert built["retained"] == (case != "stateless")
        inventory = built["inventory"]
        sizes = inventory["physical_bytes"]
        assert inventory["total_bytes"] == sum(sizes.values())
        assert sizes["inputs"] > 0 and (sizes["parameters"] > 0) == (built["scope"] != "op")
        assert sizes["state"] == built["state_bytes"]
        assert built["state_bytes"] == built["logical_state_bytes"] + built["state_padding_bytes"]
        assert (built["state_padding_bytes"] > 0) == built["retained"]
        assert built["op_d_v"] == 48 and built["d_v"] == 45
        assert built["output_projection"] == (built["scope"] == "layer")
        assert built["inventory"]["physical_bytes"]["benchmark_only"] == (built["state_bytes"] if prefix else 0)
        assert all(record["samples"] == steps * batch for record in built["support"])
        assert len(events) == 1 + bool(prefix)
        if prefix:
            assert events[0][:2] == ("prefill", prefix)
        if built["scope"] != "op":
            x = launch.inputs[0]
            start = 4 if case == "empty" else prefix
            assert torch.equal(x, fx["x"][:, start:start + steps])
            assert x.untyped_storage().nbytes() == x.nbytes
        if launch.reset:
            original = launch.plane.clone()
            address = launch.plane.data_ptr()
        maps.clear()
        events.clear()
        actual[built["scope"]] = launch.call()
        assert [e[:2] for e in events] == [(built["backend"], steps)]
        assert maps == (["map"] if built["scope"] == "layer" else [])
        if launch.reset:
            assert not torch.equal(launch.plane, original)
            launch.reset()
            assert launch.plane.data_ptr() == address and torch.equal(launch.plane, original)
    if case != "stateless":
        assert len({launch.plane.data_ptr() for launch in launches}) == len(launches)
    if "op" in actual:
        torch.testing.assert_close(actual["op"], actual["projected"])
    weight = layer.state_dict()["o_proj.weight"]
    torch.testing.assert_close(actual["layer"], actual["projected"][..., :spec.dv].flatten(2) @ weight.T)


@pytest.mark.parametrize("arm", ["projected_prefill_continued", "layer_prefill_continued"])
def test_selection_is_observed_once_per_real_call_and_bound_to_the_record(monkeypatch, arm):
    import fsla

    fx = _fixture("continued", batch=2)
    spec = fx["cell"]
    calls = []

    def select(context):
        calls.append((context.length, context.output, context.stateful))
        if context.length == spec.context or len(calls) > 3:
            return fsla.HeadFirst()
        return fsla.TokenFirst(max_tokens=2, max_heads=1)

    def prefill(routes, v, masks, density, *, state, out, order=None):
        state._plane.add_(1)
        return out.copy_(v[:, :out.shape[1]])

    layer = fsla.FSLA(fx["layer"].routing, hidden_size=spec.hidden_size, num_heads=spec.H, d_v=spec.dv,
                      execution=select).bfloat16().eval()
    layer.load_state_dict(fx["layer"].state_dict())
    fx["layer"] = layer
    monkeypatch.setattr("fsla.execution.prefill._prefill_into", prefill)
    from fsla.execution.context import context_of

    def with_window(*args, **kwargs):
        return dataclasses.replace(context_of(*args, **kwargs), window=2)

    monkeypatch.setattr("fsla.layer.context_of", with_window)
    monkeypatch.setattr("fsla.execution.memory.step_bytes", lambda context, tokens: (384, 1024))
    launch, info = facts.prepare(SUBJECTS[arm], fx)
    output = "full" if info["scope"] == "layer" else "projected"
    assert calls == [(spec.context, "projected", True), (spec.tokens, output, True)]
    assert info["prefix_plan"]["strategy"] == "HeadFirst"
    assert info["prefix_plan"]["strategy_limits"] == {"max_tokens": None, "max_heads": None}
    assert info["strategy"] == "TokenFirst" and info["strategy_limits"] == {"max_tokens": 2, "max_heads": 1}
    assert info["segments"] == [2, 2] and len(info["head_blocks"]) == 4
    assert {(d["token"], d["batch"], d["head"]) for d in info["writer_density"]} == {
        (t, b, h) for t in (0, 2) for b in range(spec.B) for h in range(spec.H)}
    assert all(len(d["bytes"]) == len(d["bytes"][0]) == 1 for d in info["writer_density"])
    assert all(row["samples"] == spec.tokens * spec.B for row in info["support"])
    assert info["working_memory_bytes"] > 0
    assert info["prefix_plan"]["working_memory_bytes"] > 0
    launch.call()
    launch.reset()
    assert len(calls) == 3 and torch.equal(launch.plane, launch.snapshot)
    with pytest.raises(ValueError, match="execution changed"):
        launch.call()
    assert len(calls) == 4


def test_one_token_public_forward_dispatches_by_live_state(monkeypatch):
    fx = _fixture("empty")
    fx["cell"] = dataclasses.replace(fx["cell"], tokens=1)
    layer = fx["layer"]
    calls = []

    def prefill(x, state, *, output):
        calls.append(("prefill", state is not None, output))
        return x, state

    def decode(x, state, *, output):
        calls.append(("decode", state is not None, output))
        return x

    monkeypatch.setattr(layer, "_prefill", prefill)
    monkeypatch.setattr(layer, "_decode", decode)
    monkeypatch.setattr(decode_ops, "descriptor_of", lambda *a, **k: "step")
    monkeypatch.setattr(decode_ops, "scratch", lambda *a: None)
    for name, backend in (("layer_prefill_stateless", "prefill"), ("layer_decode_empty", "decode")):
        launch = SUBJECTS[name].build(fx)
        launch.call()
        assert calls == [(backend, backend == "decode", "full")]
        calls.clear()
    with pytest.raises(ValueError, match="dispatches to decode"):
        SUBJECTS["layer_prefill_retaining"].build(fx)


def test_metadata_deduplicates_storage_and_merges_segment_histograms():
    x = torch.arange(40)
    assert facts.inventory(inputs=(x[:5], x[6:]), scratch=x[-2:], snapshot=x.clone())["physical_bytes"] == {
        "inputs": x.nbytes, "scratch": 0, "snapshot": x.nbytes}
    fx = _fixture("stateless")
    support = facts.Support()
    layer = fx["layer"]
    weights = layer._weights(fx["x"])
    for begin, end in ((0, 3), (3, 4)):
        routes = produce_prefill(fx["x"][:, begin:end], layer.routing, weights, whole_tiles=True)[0]
        support.add(routes, end - begin, 0)
    rows = support.report(2)
    assert len(rows) == 2 * 5 * 3
    assert all(row["samples"] == 4 and row["p99"] == (256 if row["level"] == "product" else 16) for row in rows)


@pytest.mark.parametrize("name", ["op_decode_synthetic", "kernel_decode"])
@pytest.mark.parametrize("carried", [False, True])
@pytest.mark.parametrize("draw", ["decode-alt-k4-64x64-q2-dv32-s7102", "decode-dense-16x16-s7101"])
def test_synthetic_decode_boundary(monkeypatch, name, carried, draw):
    import fsla

    spec = dataclasses.replace(by_name(draw), state="carried" if carried else "fresh")
    monkeypatch.setattr(decode_ops, "descriptor_of", lambda *a, **k: "step")
    monkeypatch.setattr(decode_ops, "scratch", lambda *a: None)
    calls = []

    def execute(routes, values, state):
        calls.append("op")
        state._plane.add_(1)
        return values, state

    def prepared(launch):
        calls.append("kernel")
        launch.state_plane.add_(1)
        return launch.v

    monkeypatch.setattr(fsla, "decode_step", execute)
    monkeypatch.setattr(decode_ops, "step", prepared)
    fx = {"cell": spec, "device": "cpu"}
    launch, built = facts.prepare(SUBJECTS[name], fx)
    before = launch.plane.clone()
    assert built["prefix_source"] == ("synthetic" if carried else "empty")
    assert bool(built["inventory"]["physical_bytes"]["benchmark_only"]) == carried
    assert torch.equal(launch.plane, before)
    calls.clear()
    launch.call()
    assert calls == [built["scope"]]
    launch.reset()
    assert torch.equal(launch.plane, before)


def test_oracle_plan_never_claims_a_pass(monkeypatch):
    spec = _fixture("empty")["cell"]
    assert set(facts.ORACLES) == set(SUBJECTS)
    for subject in SUBJECTS.values():
        assert facts.oracle_requirement(subject, spec)["status"] == "unverified"
    monkeypatch.delitem(facts.ORACLES, "layer_decode_empty")
    assert facts.oracle_requirement(SUBJECTS["layer_decode_empty"], spec)["status"] == "unmapped"


def _replay(launch):
    """Warm up and capture, then replay from the fixture's own reset point."""
    launch.call()
    if launch.reset is not None:
        launch.reset()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = launch.call()
    if launch.reset is not None:
        launch.reset()
    graph.replay()
    return result


def _validate_on_stream(case, terms, dv):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _validate(case, terms, dv)
    stream.synchronize()


@torch.no_grad()
def _validate(case, terms, dv):
    """Run the timed callable from its own start, separately from the stopwatch, against FP64."""
    for name in CASES[case]:
        fx = _fixture(case, terms=terms, dv=dv, device="cuda")
        layer, subject = fx["layer"], SUBJECTS[name]
        states = []
        make = layer.new_state

        def new_state(*args, make=make, states=states):
            state = make(*args)
            states.append(state)
            return state

        layer.new_state = new_state
        launch, observed = facts.prepare(subject, fx)
        boundary = subject.level
        entry = states[0].materialize().double() if states else None
        y, state, cells = _reference(layer, launch.inputs, boundary, entry, grade_prefill=not subject.decodes,
                                     tokens=1 if subject.decodes else fx["cell"].tokens)
        prefix = fx["cell"].tokens if case == "populated" else fx["cell"].context
        if prefix:
            _, wanted, prefix_cells = _reference(layer, (fx["x"][:, :prefix],), "projected", grade_prefill=True)
            assert_slots_close(entry, wanted, rule=PREFILL_STATE, what=f"{name} prefix", cell=prefix_cells["state"])
        elif entry is not None:
            assert not entry.any()
        actual = _replay(launch)
        raw = {"output": errors(actual, y)}
        rules = {"output": {"rtol": BF16_RTOL, "atol": 0} if boundary == "layer" else
                 "DECODE_Y" if subject.decodes else "PREFILL_READOUT"}
        if states:
            got = states[0].materialize().double()
            if subject.decodes:
                state, allowance = stored_step(state, entry, len(layer.routing.widths))
                rule, magnitudes = DECODE_STATE, None
            else:
                rule = PREFILL_STATE
                allowance, magnitudes = cells["state"].upstream_atol, cells["state"].magnitudes
            raw.update(state=errors(got, state), numerator=errors(got[..., :-1], state[..., :-1]),
                       running_keys=errors(got[..., -1], state[..., -1]))
            rules["state"] = "DECODE_STATE" if subject.decodes else "PREFILL_STATE"
        failures = []

        def check(component, actual, expected, rule, cell):
            try:
                if rule is None:
                    torch.testing.assert_close(actual.double(), expected, rtol=BF16_RTOL, atol=0)
                else:
                    assert_slots_close(actual, expected, rule=rule, what=f"{name} {component}", cell=cell)
            except AssertionError as error:
                failures.append(str(error))
                raw[component]["passed"] = False
            else:
                raw[component]["passed"] = True

        if boundary == "layer":
            check("output", actual, y, None, None)
        elif subject.decodes:
            check("output", actual, y, DECODE_Y, None)
        else:
            check("output", actual, y, PREFILL_READOUT, cells["y"])
        if states:
            for component, part in (("numerator", slice(None, -1)), ("running_keys", slice(-1, None))):
                budget = Cell(upstream_atol=allowance[..., part],
                              magnitudes=None if magnitudes is None else magnitudes[..., part])
                check(component, got[..., part], state[..., part], rule, budget)
            raw["state"]["passed"] = raw["numerator"]["passed"] and raw["running_keys"]["passed"]
        if folder := os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR"):
            key = f"{name}-{terms}-{dv}"
            assert key in NUMERICAL_CASES
            record = {"built": {**observed, "subject": name, "case": case, "fixture": "controlled",
                                "execution": "graph", "cell": observed["cell_fields"]},
                      "rule": rules, "status": "failed" if failures else "passed", "exact_checks": not failures,
                      "errors": raw}
            path = Path(folder) / f"{key}.json"
            path.write_text(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")
        assert not failures, "\n".join(failures)


@pytest.mark.cuda
@pytest.mark.parametrize("terms,dv", [(1, 64), (4, 45)])
def test_empty_decode_timing_paths(terms, dv):
    _validate_on_stream("empty", terms, dv)


@pytest.mark.cuda
@pytest.mark.parametrize("case,terms", PREFILL_CASES)
def test_production_prefill_timing_paths(case, terms):
    _validate_on_stream(case, terms, 64)


@pytest.mark.cuda
@pytest.mark.parametrize("draw", [
    "layer-alt-entmax2-16x16x16x16-T65536-w2048-q4-h4-g2-s7401",
    "layer-alt-entmax2-32x32x32x32-T65536-w2048-q4-h4-g2-s7401",
    "layer-alt-entmax2-16x16x16x16-T1048576-w2048-q4-h4-g2-s7401",
])
def test_default_policy_on_benchmark_shapes(draw, capsys):
    """Check the matcher’s storage estimates without allocating the full prompt."""
    import fsla
    from fsla.execution.context import context_of
    from fsla.execution.geometry import _shape

    spec = by_name(draw)
    fx = build(spec)
    fx["device"] = "cuda"
    layer = fx["layer"]
    x = torch.empty(1, 1, spec.hidden_size, dtype=torch.bfloat16, device="cuda")
    c = dataclasses.replace(context_of(layer, x, stateful=False, output="full"), length=spec.tokens, batch=spec.B,
                            input_strides=(spec.tokens * spec.hidden_size, spec.hidden_size, 1))
    heads, tokens = fsla.heads_for_full_grid(c), fsla.minimum_efficient_tokens(c)
    selected = layer.execution(c)
    sizes = _shape(c, selected)
    assert sizes.tokens >= tokens and sizes.block_sequences * sizes.block_heads >= heads
    assert selected == fsla.minimize_working_memory(min_heads=heads, min_tokens=tokens)(c)
    fixed = fsla.HeadFirst(max_tokens=65536)
    bound = fsla.working_memory_bytes(c, fixed)
    peak = fsla.working_memory_bytes(c, selected)
    if _shape(c, fixed).tokens >= tokens:
        assert peak <= bound
    with capsys.disabled():
        print(f"\n{draw} W={c.window} SMs={c.multiprocessors} minimum=({heads}, {tokens}) "
              f"choice={selected} peak={peak} fixed_65536={bound}")


def test_seeded_suite_cells_and_coverage():
    from measure.tests import forward_sizes, forward_variations

    sizes = forward_sizes.NUMERICAL_CASES
    variants = forward_variations.NUMERICAL_CASES
    assert sizes.keys().isdisjoint(variants)
    cells = []
    for subject, name in (sizes | variants).values():
        spec = by_name(name)
        assert spec.name == name and subject in SUBJECTS
        if subject == "layer_prefill_stateless":
            cells.append(spec)
        elif subject == "layer_prefill_continued":
            assert spec.context == 1048576
    assert {c.tokens for c in cells if c.group == 1} == {1 << i for i in range(12, 21)}
    assert {c.gain for c in cells if c.tokens == 65536 and c.group == 4} == {0.25, 0.5, 1, 2, 4}


@pytest.mark.parametrize("terms", [1, 4])
def test_sampled_causal_rows_match_stored_recurrence(terms):
    from measure.tests.forward_sizes import _late_rows, _sampled

    assert _late_rows(4096, 65536) == [4096, 4097, 32768, 65534, 65535]
    assert _late_rows(128, 65536) == [128, 4095, 4096, 4097, 32768, 65534, 65535]
    fx = _fixture("stateless", terms=terms)
    layer, x = fx["layer"], fx["x"]
    y, _, _ = _reference(layer, produce_prefill(x, layer.routing, layer._weights(x)), "op", tokens=x.size(1))
    expected = y[..., :layer.d_v].flatten(2) @ layer.state_dict()["o_proj.weight"].double().T
    rows = [0, 2, 3]
    torch.testing.assert_close(_sampled(layer, x, rows, block=3), expected[:, rows])
