"""fsla's runner (measure/provider.py): it reads central cells, offers
the arms this binary carries at the cell's shape, and refuses a cell by a fact -- an iteration build of a declared arm
family, a cell of another kind -- and offers the composed `prefill` where the intra reads the cell; a layer arm's fixture
builds only the parts the arm reads. Host tests supply the arm tables. Device tests check the launches and stamped rows."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "measure", ROOT / "tools"):
    sys.path.insert(0, str(path))

from measure import provider, subjects  # noqa: E402
from measure.cells import by_name  # noqa: E402
from measure.subjects import SUBJECTS  # noqa: E402

#: a layer cell that takes decode steps, and a decode cell (one step's input)
LAYER_DECODE = "layer-alt-entmax1.5-16x16-T128-w128-b2-h2-dec8-fp32-s4"
DECODE_CELL = "decode-alt-k4-64x64-q2-dv32-s7102"


@pytest.fixture
def binary(monkeypatch):
    """A binary carrying every decode arm (the intra reads its widths by rule)."""
    import fsla.ops.decode as decode

    tables = SimpleNamespace(decode=[(channels, depth, level) for channels in (32, 64, 96, 128)
                                     for depth in (1, 2, 3, 4) for level in ((0, 1) if depth in (2, 4) else (0,))])
    declared_decode = tuple(tables.decode)
    monkeypatch.setattr(decode, "arms", lambda: tuple(tables.decode))
    monkeypatch.setattr(provider, "_carried", lambda family: tuple(tables.decode))
    monkeypatch.setattr(provider, "_declared_families", lambda: ["decode"])
    monkeypatch.setattr(provider, "_declared", lambda family: declared_decode)
    #: a full-contract build's record, planted as the tables are
    monkeypatch.setattr(provider, "_build_config", lambda: {"iteration": False, "ptxas": "x"})
    return tables


def test_a_cells_arms_are_the_subjects_it_takes(binary):
    names = set(provider.arms(by_name("carry-alt-k4-256x256-T1024-s26361")))
    assert all(name in SUBJECTS for name in names)
    #: the prefill and its individual launches are offered on every carry cell the intra reads
    assert {"op_prefill_synthetic_stateless", "kernel_carry_plan", "kernel_intra", "kernel_readout"} <= names


def test_a_layer_cells_arms_are_the_layer_subjects_its_facts_take(binary):
    names = set(provider.arms(by_name(LAYER_DECODE)))
    assert names == {
        "layer_training_forward_stateless", "layer_training_backward_stateless", "layer_training_step_stateless",
        "kernel_readout_backward", "kernel_carry_backward_read", "kernel_carry_backward_write",
        "kernel_carry_backward_plan", "kernel_carry_backward_plan_write",
        "kernel_intra_backward", "kernel_produce_prefill_backward",
        "kernel_produce_prefill", "kernel_produce_decode", "projected_decode_empty", "projected_decode_populated",
        "projected_prefill_stateless", "projected_prefill_retaining",
        "op_prefill_stateless", "op_prefill_retaining", "op_decode_empty", "op_decode_populated", "layer_decode_populated",
        "layer_decode_empty", "layer_prefill_stateless", "layer_prefill_retaining"}
    #: a prefill-only layer cell takes no decoded token: its decode steps are none (a fact of the cell)
    assert "projected_decode_empty" not in provider.arms(by_name("layer-alt-entmax1.5-64x64-T2048-w512-b2-s0"))


def test_a_decode_cell_has_prepared_and_public_steps(binary):
    assert set(provider.arms(by_name(DECODE_CELL))) == {"kernel_decode", "op_decode_synthetic"}


@pytest.mark.parametrize("level", [0, 1])
def test_decode_timing_uses_the_requested_descriptor_and_resets_the_plane(monkeypatch, level):
    import torch

    from fsla.ops import decode as decode_ops

    routes, values, state = object(), object(), object()
    plane = torch.zeros(4, dtype=torch.uint8)
    selected = []
    monkeypatch.setattr("measure.cells.decode.step", lambda cell, device: (routes, values, state))
    monkeypatch.setattr(decode_ops, "validate_context", lambda *args: None)
    monkeypatch.setattr(decode_ops, "prepare", lambda *args, stamp: (stamp, None, plane))
    monkeypatch.setattr(decode_ops, "build_launch", lambda descriptor, *args: descriptor)

    def execute(descriptor):
        selected.append(descriptor)
        plane.fill_(1)

    monkeypatch.setattr(decode_ops, "step", execute)
    launch = SUBJECTS["kernel_decode"].build({"cell": by_name(DECODE_CELL), "stamp_level": level})
    assert not selected
    launch.call()
    assert selected == [level] and plane.all()
    launch.reset()
    assert not plane.any() and launch.snapshot is None


def test_an_arm_is_offered_only_where_the_binary_carries_its_kernel(binary):
    assert "kernel_decode" in provider.arms(by_name(DECODE_CELL))
    binary.decode = []
    with pytest.raises(RuntimeError, match="lacks the declared arms.*rebuild it"):
        provider.arms(by_name(DECODE_CELL))


def test_a_binary_built_under_a_narrowed_contract_is_refused_though_its_own_table_is_complete(binary, monkeypatch):
    #: a narrowed build's generated table is its own subset, so declared == built: only the record names it
    monkeypatch.setattr(provider, "_build_config", lambda: {"iteration": True})
    with pytest.raises(RuntimeError, match="iteration build.*--//:contract"):
        provider.arms(by_name(DECODE_CELL))
    monkeypatch.setattr(provider, "_build_config", lambda: {})
    with pytest.raises(RuntimeError, match="no build record"):
        provider.arms(by_name(DECODE_CELL))


def test_stamped_entries_require_a_kernel(binary, monkeypatch):
    import dataclasses

    tables = {"carry": [(2, 32, 4096, 0)], "carry_plan": [(2, 32, 4096, 1)], "decode": binary.decode}
    monkeypatch.setattr(provider, "_carried", lambda family: tables[family])
    tables["produce_decode"] = [(0,), (1,)]
    assert set(provider.arms(by_name(LAYER_DECODE), stamp_level=1)) == {"kernel_produce_decode"}
    tables["produce_decode"] = [(0,)]
    assert not provider.arms(by_name(LAYER_DECODE), stamp_level=1)
    assert set(provider.arms(by_name(DECODE_CELL), stamp_level=1)) == {"kernel_decode"}
    assert not provider.arms(by_name(DECODE_CELL), stamp_level=2)
    cell = by_name("carry-alt-k4-256x256-T1024-s26361")
    assert set(provider.arms(cell, stamp_level=1)) == {"kernel_carry_plan"}
    assert not provider.arms(dataclasses.replace(cell, dv=32), stamp_level=1)


def test_a_subject_applies_by_the_cells_facts_never_its_name():
    import dataclasses

    layer = by_name(LAYER_DECODE)
    assert {"projected_decode_empty", "projected_decode_populated"} <= set(subjects.applicable(layer))
    prefill_only = set(subjects.applicable(dataclasses.replace(layer, decode_steps=0)))
    assert not {"projected_decode_empty", "projected_decode_populated"} & prefill_only
    #: a cell with a context takes the continued prefill and no other layer subject, and a cell without one never takes it
    continued = set(subjects.applicable(dataclasses.replace(layer, context=64)))
    assert "projected_prefill_continued" in continued
    assert not continued & {"projected_prefill_stateless", "projected_prefill_retaining",
                            "projected_decode_empty", "kernel_produce_prefill"}
    assert "projected_prefill_continued" not in prefill_only
    assert set(subjects.applicable(by_name(DECODE_CELL))) == {"kernel_decode", "op_decode_synthetic"}
    assert not subjects.applicable(dataclasses.replace(by_name("carry-alt-k4-256x256-T1024-s26361"), backing="paged"))
    #: the intra reads one to four levels, each a power of two from 16 to 256, at the caller's d_v of whole 8-channel
    #: pieces up to 128, never padded: a cell outside its law takes no prefill
    cell = by_name("carry-alt-k4-256x256-T1024-s26361")
    assert "op_prefill_synthetic_stateless" in subjects.applicable(by_name("carry-alt-k4-16x16x16-T256-s18771"))
    assert "op_prefill_synthetic_stateless" in subjects.applicable(dataclasses.replace(cell, dv=40))
    assert "op_prefill_synthetic_stateless" not in subjects.applicable(dataclasses.replace(cell, dv=36))
    assert "op_prefill_synthetic_stateless" not in subjects.applicable(dataclasses.replace(cell, dv=136))


def test_a_cell_is_refused_by_its_facts(binary):
    import dataclasses

    cell = by_name("carry-alt-k4-256x256-T1024-s26361")
    assert "op_prefill_synthetic_stateless" not in provider.arms(dataclasses.replace(cell, dv=136))
    with pytest.raises(TypeError, match="fsla's runner takes a central carry, layer or decode cell, got a qkv cell"):
        provider.arms(by_name("qkv-L1024-dv64"))
    binary.decode = []
    with pytest.raises(RuntimeError, match="lacks the declared arms"):
        provider.arms(by_name("carry-alt-k4-256x256-T1024-s26361"))


def test_the_declared_arms_are_the_graphs_generated_table_and_its_absence_names_the_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(provider, "CHECKOUT", tmp_path)
    with pytest.raises(RuntimeError, match="a timing bundle lays out"):
        provider._declared("decode")
    generated = tmp_path / "build" / "generated"
    generated.mkdir(parents=True)
    (generated / "decode_arms.py").write_text('KEY = ("a", "b")\nARMS = (\n    (1, 2),\n)\n')
    assert provider._declared("decode") == ((1, 2),)


def test_the_declared_families_are_the_registry_not_a_directory(tmp_path, monkeypatch):
    (tmp_path / "bazel").mkdir()
    (tmp_path / "bazel" / "arms.bzl").write_text('KERNELS = ["decode"]\n')
    (tmp_path / "build" / "generated").mkdir(parents=True)
    (tmp_path / "build" / "generated" / "stale_arms.py").write_text("ARMS = ()\n")
    monkeypatch.setattr(provider, "CHECKOUT", tmp_path)
    assert provider._declared_families() == ["decode"]


def test_a_layer_fixture_builds_only_the_parts_an_arm_reads_so_the_solve_never_runs_the_producer(monkeypatch):
    """The solve reads the cell and the layer's routing; only an arm that reads the produced routes runs the producer,
    whose kernel this line does not build. The parts are planted: nothing here touches a device."""
    from measure.cells import layer

    built = []

    def part(name, value):
        def make(fx):
            built.append(name)
            return value(fx)
        return make

    monkeypatch.setitem(layer.PARTS, "layer", part("layer", lambda fx: SimpleNamespace(routing="R")))
    monkeypatch.setitem(layer.PARTS, "drawn", part("drawn", lambda fx: SimpleNamespace(x="X", v="V")))
    monkeypatch.setitem(layer.PARTS, "routes", part("routes", lambda fx: (fx["layer"], fx["x"])))
    cell = by_name("layer-alt-entmax1.5-64x64-T2048-w512-b2-s0")
    fx = layer.build(cell)
    assert built == []
    assert (fx["cell"], fx["layer"].routing) == (cell, "R")
    assert built == ["layer"]
    fx["layer"]
    assert built == ["layer"], "a part is built once"
    fx["routes"]
    assert built == ["layer", "routes", "drawn"]
    with pytest.raises(KeyError):
        fx["v_prefill"]
    with pytest.raises(TypeError, match="a layer is built on a layer cell"):
        layer.build(by_name("carry-alt-k4-256x256-T1024-s26361"))


def test_a_layer_cells_routing_is_the_fsla_routing_its_entries_name():
    """The cell states its routing in FSLA's own terms; the layer is built with exactly that declaration."""
    from fsla import Routing, RoutingTerm, entmax, softmax
    from measure.cells.layer import routing

    assert routing(by_name("layer-alt-entmax1.5-64x64-T2048-w512-b2-s0")) == Routing(
        widths=(64, 64), write=RoutingTerm((entmax(1.5), softmax())),
        read=(RoutingTerm((softmax(), entmax(1.5))),))
    assert routing(by_name("layer-dense-softmax-256-T128-w128-b2-h2-dec8-fp32-s10")) == Routing(
        widths=(256,), write=RoutingTerm((softmax(),)), read=(RoutingTerm((softmax(),)),))


@pytest.mark.parametrize("arm", ["kernel_carry_plan", "kernel_carry"])
def test_timing_entry_hands_the_launch_and_reset_to_devtools(binary, monkeypatch, arm):
    """Exercise the installed Timed interface without creating a CUDA stopwatch or running a launch."""
    from dataclasses import replace

    import torch

    launch = subjects.Launch(call=lambda: None, reset=lambda: None, outside_allocator=lambda: 0)
    monkeypatch.setitem(SUBJECTS, arm, replace(SUBJECTS[arm], build=lambda _fixture: launch))
    monkeypatch.setattr("fsla.ops._ext.extension", lambda: SimpleNamespace(csrc_build_stamp=lambda: 42))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: SimpleNamespace(major=10, minor=0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device: "B200")
    timed = provider.timed(by_name("carry-alt-k4-256x256-T65536-s6276"), {"arm": arm})
    assert timed.launch is launch.call
    assert timed.reset is launch.reset
    assert timed.outside_allocator is launch.outside_allocator
    assert timed.built["subject"] == arm


@pytest.mark.cuda
def test_planner_stamp_rows(monkeypatch, tmp_path):
    """The standalone planner records one geometry, grid publication and range phase per warp."""
    import json
    from collections import defaultdict

    from fsla_devtools.timing.reps import run_reps

    monkeypatch.setattr(provider, "_refuse_a_partial_binary", lambda: None)
    monkeypatch.setattr(provider, "_build_config", lambda: {"iteration": False, "ptxas": "x"})
    monkeypatch.setenv("WARPLINE_RECORD_DIR", str(tmp_path))
    cell = by_name("carry-alt-k4-256x256-T1024-s26361")
    timed = provider.timed(cell, {"arm": "kernel_carry_plan", "stamp_level": 1})
    run_reps(timed, reps=1, warmup=1, out=str(tmp_path))
    record, = tmp_path.glob("*.record.json")
    data = json.loads(record.read_text())
    assert data["source"]["kernel"] == "carry_plan_kernel" and not data["dropped"]
    rows = defaultdict(list)
    for lane, event, *_ in data["stamps"]:
        rows[lane].append(data["names"][str(event)])
    assert rows and set(rows) == {lane["id"] for lane in data["lanes"]}
    for events in rows.values():
        assert events == ["launch.begin", "phase.geometry.begin", "phase.geometry.end",
                          "phase.publication.begin", "phase.publication.end",
                          "phase.ranges.begin", "phase.ranges.end", "launch.end"]


@pytest.mark.cuda
@pytest.mark.parametrize("width", [32, 64, 96, 128])
def test_decode_stamp_rows(monkeypatch, tmp_path, width):
    """Each rep gets one launch record with both joins per warp on a single-visit decode cell."""
    import json
    from collections import defaultdict
    from dataclasses import replace

    from fsla_devtools.timing.reps import run_reps

    monkeypatch.setattr(provider, "_refuse_a_partial_binary", lambda: None)
    monkeypatch.setattr(provider, "_build_config", lambda: {"iteration": False, "ptxas": "x"})
    monkeypatch.setenv("WARPLINE_RECORD_DIR", str(tmp_path))
    cell = replace(by_name("decode-alt-k2-16x16x16x16-q4-carried-h4-s7433"), dv=width)
    timed = provider.timed(cell, {"arm": "kernel_decode", "stamp_level": 1})
    run_reps(timed, reps=2, warmup=1, out=str(tmp_path))
    records = sorted(tmp_path.glob("*.record.json"))
    assert [path.name for path in records] == ["rep000.launch0.record.json", "rep001.launch0.record.json"]
    for record in records:
        data = json.loads(record.read_text())
        assert data["source"]["kernel"] == "decode_kernel"
        assert not data["dropped"]
        rows = defaultdict(list)
        for lane, event, *_ in data["stamps"]:
            rows[lane].append(data["names"][str(event)])
        assert rows and set(rows) == {lane["id"] for lane in data["lanes"]}
        for events in rows.values():
            assert events == ["launch.begin", "phase.mask_join.begin", "phase.mask_join.end",
                              "phase.list_join.begin", "phase.list_join.end", "launch.end"]


@pytest.mark.cuda
@pytest.mark.parametrize(("arm", "kernel"), [("kernel_carry_plan", "carry_plan_kernel"),
                                              ("kernel_carry", "carry_kernel")])
def test_kernel_entry_times_just_its_launch(monkeypatch, arm, kernel):
    """Each kernel session must contain exactly its own CUDA launch inside the measured window."""
    import torch
    from fsla_devtools.cells import build, central
    from fsla_devtools.timing.stopwatch import stopwatch

    #: the bundle's checks of the binary (its generated arm tables, its build record) are the timing bundle's, not this test's
    monkeypatch.setattr(provider, "_refuse_a_partial_binary", lambda: None)
    monkeypatch.setattr(provider, "_build_config", lambda: {"iteration": False, "ptxas": "x"})
    timed = provider.timed(build(central().cell("carry-alt-k4-256x256-T65536-s6276")), {"arm": arm})
    replay, _instrument = stopwatch(timed.launch)
    # as the session's worker does after a member's set-up: the build's own blocks released to the device
    import gc

    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    times = []
    for _ in range(100):
        times.append(replay())
        if timed.reset is not None:
            timed.reset()
    torch.cuda.synchronize()
    assert all(gpu_ms > 0 for gpu_ms, _clock, _after_s in times)
    span_ms, ran = replay.traced()
    assert len(ran) == 1 and kernel in ran[0][0]
    assert -1.0 <= ran[0][1] < ran[0][2] <= span_ms * 1000.0 + 1e-6
