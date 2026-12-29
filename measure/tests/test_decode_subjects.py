"""The decode subjects' set-up (measure/subjects.py's `kernel_decode` on a decode cell and `projected_decode_empty` on a
layer cell) calls the library's decode path as the library defines it: they prepare a
sequence by the step's own `prepare` (`fsla.ops.decode`), whose calls into `descriptor_of` and `scratch` are bound
here against the real functions' signatures, as are their calls into `decode_ops.step` and into the layer (`new_state`,
`_decode`), on the CPU, so a set-up that would fail on the card the moment a session sets it up fails here first. Their
reset restores the plane the step updates in place to what the cell's state put there, and nothing else; a carried
decode cell's state is its drawn entry."""
from __future__ import annotations

import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "measure"):
    sys.path.insert(0, str(path))

import fsla  # noqa: E402
import fsla.ops.decode as decode_ops  # noqa: E402
import fsla.ops.produce as produce  # noqa: E402
from fsla.layer import FSLA  # noqa: E402
from fsla.state_format import bytes_equal  # noqa: E402
from measure import subjects  # noqa: E402
from measure.cells import by_name  # noqa: E402
from measure.cells import decode as decode_cells  # noqa: E402

B, TOKENS, HEADS, WRITE_HEADS, D_V = 1, 4, 2, 1, 16


def bound(real, answer):
    """A stand-in for `real` that binds its call against `real`'s own signature, then answers `answer(*args)`."""
    signature = inspect.signature(real)

    def call(*args, **kwargs):
        signature.bind(*args, **kwargs)
        return answer(*args, **kwargs)

    return call


class Plane:
    def __init__(self) -> None:
        self.zeroed = 0

    def zero_(self):
        self.zeroed += 1
        return self

    def numel(self) -> int:
        return 4

    def element_size(self) -> int:
        return 4


class State:
    """A decode state as the subjects use one: the plane its `_entry` hands the step."""

    def __init__(self) -> None:
        self.plane, self.entries = Plane(), []

    def _entry(self, routes, *, d_v: int):
        self.entries.append(d_v)
        return self.plane


@pytest.fixture
def fixture(monkeypatch):
    routes = SimpleNamespace(batch=B, term_planes=HEADS, write_heads=WRITE_HEADS, device=torch.device("cpu"))
    values = torch.zeros(B, 1, WRITE_HEADS, D_V, dtype=torch.bfloat16)
    calls: dict[str, list] = {"scratch": [], "layer": [], "prefill": []}
    monkeypatch.setattr(produce, "produce_decode", bound(produce.produce_decode, lambda *a, **k: (routes, values)))
    monkeypatch.setattr(decode_ops, "descriptor_of", bound(decode_ops.descriptor_of, lambda *a, stamp: "descriptor"))
    monkeypatch.setattr(decode_ops, "scratch", bound(decode_ops.scratch, lambda *a: calls["scratch"].append(a)))
    states: list[State] = []

    def new_state(batch, device):
        states.append(State())
        return states[-1]

    layer = SimpleNamespace(
        routing="routing",
        _weights=bound(FSLA._weights, lambda *a: "weights").__get__(object()),
        new_state=bound(FSLA.new_state.__get__(object()), new_state),
        _decode=bound(FSLA._decode.__get__(object()), lambda x, state, *, output: calls["layer"].append(state) or "y"),
        _prefill=bound(FSLA._prefill.__get__(object()),
                       lambda x, state, *, output: calls["prefill"].append((x, state)) or ("y", state)),
    )
    fx = {"cell": SimpleNamespace(B=B, tokens=TOKENS), "layer": layer,
          "x": torch.zeros(B, TOKENS + 1, 8), "v": torch.zeros(B, TOKENS + 1, WRITE_HEADS, D_V)}
    return fx, calls, states


def test_the_layers_set_up_calls_the_decode_path_as_the_library_defines_it_and_the_reset_zeroes_only_the_plane(fixture):
    fx, calls, states = fixture
    launch = subjects.SUBJECTS["projected_decode_empty"].build(fx)
    (state,) = states
    #: the scratch is made once, by the step's own preparation, and held for every call
    (made,) = calls["scratch"]
    assert made[0] is state and made[1] == "descriptor"
    assert state.entries == [D_V]
    for _ in range(3):
        launch.call()
        launch.reset()
    assert state.plane.zeroed == 3
    assert len(calls["scratch"]) == 1 and len(states) == 1
    assert len(calls["layer"]) == 3


@pytest.mark.parametrize("state", ["fresh", "carried"])
def test_the_steps_set_up_on_a_decode_cell_and_its_reset_restores_the_plane_the_cell_states(monkeypatch, state):
    """The decode step's entry on a decode cell: the cell's draw as the step's bundle and a dense state over its routing,
    prepared by the step's own `prepare`; each reset puts back the bytes the cell's state put in the plane."""
    import dataclasses

    cell = dataclasses.replace(by_name("decode-alt-k4-64x64-q2-dv32-s7102"), state=state)
    calls: dict[str, list] = {"scratch": [], "step": []}
    monkeypatch.setattr(decode_ops, "descriptor_of", bound(decode_ops.descriptor_of, lambda *a, stamp: "descriptor"))
    monkeypatch.setattr(decode_ops, "scratch", bound(decode_ops.scratch, lambda *a: calls["scratch"].append(a)))

    def step(launch):
        calls["step"].append(launch)
        launch.state_plane.add_(1)
        return "y"

    monkeypatch.setattr(decode_ops, "step", bound(decode_ops.step, step))
    launch = subjects.SUBJECTS["kernel_decode"].build({"cell": cell, "device": "cpu"})
    (made,) = calls["scratch"]
    held = made[0]
    seeded = held._plane.clone()
    assert bool((seeded != 0).any()) == (state == "carried")
    for _ in range(3):
        launch.call()
        assert not bytes_equal(held._plane, seeded)
        launch.reset()
        assert bytes_equal(held._plane, seeded)
    first, second, third = calls["step"]
    assert first is second is third
    assert first.state_plane is held._plane
    assert first.read[0].shape[:2] == (1, 2)
    assert first.write[0].shape[:2] == (1, 1)


def test_batched_decode_chain_supplies_contiguous_values_in_token_order():
    import dataclasses

    from fsla_devtools.cells.decode import realize

    cell = dataclasses.replace(by_name("decode-alt-k4-64x64-T64-carried-h2-s7241"), B=2, tokens=3)
    chain, _ = decode_cells.steps(cell, device="cpu")
    values = [v for _, v in chain]
    assert all(v.is_contiguous() for v in values)
    assert torch.equal(torch.cat(values, dim=1), realize(cell, device="cpu").v)


def test_a_carried_decode_cells_state_is_its_entry():
    """`seed` is `materialize`'s inverse: the carried cell's entry, canonical leaf order, comes back from the plane within
    the store's quantum (an s24 mantissa of each 32-channel group's largest: under ``2^-22`` of the entry's largest)."""
    import dataclasses

    from fsla_devtools.cells.decode import realize

    cell = dataclasses.replace(by_name("decode-alt-k4-64x64-q2-dv32-s7102"), state="carried")
    _routes, _values, state = decode_cells.step(cell, device="cpu")
    entry = realize(cell, device="cpu").entry.reshape(state.shape)
    torch.testing.assert_close(state.materialize(), entry, rtol=0.0, atol=float(entry.abs().max()) * 2.0 ** -22)
    #: the level order the cell's density gives: level 1, read dense by the write side alone, is outermost
    assert state.format.order == (1, 0)


def test_the_populated_layer_decode_prefills_once_and_its_reset_restores_the_plane_the_prefill_left(fixture):
    """The layer's decode from a populated state: the prefill of the cell's tokens runs once, untimed, into the state the
    decode then steps from; each reset puts back the bytes the prefill left, and the state's size is recorded."""
    fx, calls, states = fixture
    plane = torch.arange(4, dtype=torch.float32)
    states_plane = plane.clone()

    class Held(State):
        def __init__(self) -> None:
            super().__init__()
            self.plane = states_plane

        def _entry(self, routes, *, d_v: int):
            return self.plane

    fx["layer"].new_state = lambda batch, device: states.append(Held()) or states[-1]
    launch = subjects.SUBJECTS["projected_decode_populated"].build(fx)
    (state,) = states
    (prefix, prefilled) = calls["prefill"][0]
    assert prefilled is state and prefix.shape[1] == TOKENS
    assert launch.state_bytes == plane.numel() * plane.element_size()
    for _ in range(3):
        launch.call()
        states_plane.add_(7)
        launch.reset()
        assert torch.equal(states_plane, plane)
    assert len(calls["prefill"]) == 1 and len(calls["layer"]) == 3


def test_the_continued_prefill_prefills_the_context_once_and_its_reset_restores_the_plane_the_context_left(fixture):
    """The layer's prefill from a populated state: the context's prefill runs once, untimed, into the state; the call then
    takes the new tokens after it, and each reset puts back the bytes the context left."""
    fx, calls, states = fixture
    plane = torch.arange(4, dtype=torch.float32)
    held = plane.clone()
    context = 3

    class Held:
        _plane = held

    fx["layer"].new_state = lambda batch, device: states.append(Held()) or states[-1]
    fx["cell"] = SimpleNamespace(B=B, tokens=2, context=context)
    fx["x"] = torch.zeros(B, context + 2, 8)
    launch = subjects.SUBJECTS["projected_prefill_continued"].build(fx)
    (state,) = states
    assert calls["prefill"][0][1] is state and calls["prefill"][0][0].shape[1] == context
    assert launch.state_bytes == plane.numel() * plane.element_size()
    for _ in range(3):
        launch.call()
        held.add_(7)
        launch.reset()
        assert torch.equal(held, plane)
    assert [x.shape[1] for x, _ in calls["prefill"]] == [context, 2, 2, 2]


def test_the_stateful_layer_prefill_runs_from_one_fresh_state_and_its_reset_zeroes_the_plane_it_stored():
    """The layer's prefill with its final state stored: the state is made once, every call prefills the cell's tokens into
    it, each reset zeroes the plane the call left, and the state's size is recorded; the stateless prefill passes none."""
    plane = torch.arange(4, dtype=torch.float32)
    held = plane.clone()
    prefills = []

    class Held:
        _plane = held

    state = Held()
    layer = SimpleNamespace(
        new_state=lambda batch, device: state,
        _prefill=lambda x, given, *, output: prefills.append((x, given)) or (x, given))
    fx = {"cell": SimpleNamespace(B=B, tokens=2), "layer": layer, "x": torch.zeros(B, 3, 8)}
    launch = subjects.SUBJECTS["projected_prefill_retaining"].build(fx)
    assert launch.state_bytes == plane.numel() * plane.element_size()
    for _ in range(3):
        launch.call()
        held.add_(7)
        launch.reset()
        assert not held.any()
    assert [(x.shape[1], given) for x, given in prefills] == [(2, state)] * 3
    stateless = SimpleNamespace(new_state=layer.new_state, _prefill=layer._prefill)
    subjects.SUBJECTS["projected_prefill_stateless"].build({**fx, "layer": stateless}).call()
    assert prefills[-1][1] is None


def test_the_stateful_op_prefill_runs_from_the_cells_state_and_its_reset_restores_the_plane_it_stored(monkeypatch):
    """The op's prefill with its final state stored: the state is built once at the bundle's shape and seeded from a carried
    cell's drawn entry (a fresh cell's stays empty), every call prefills into it, each reset puts back the bytes the cell
    put there, and the state's size is recorded; the stateless prefill passes none."""
    import measure.cells as cells

    routes = SimpleNamespace(batch=B, term_planes=HEADS, write_heads=WRITE_HEADS, topology="topology")
    values = torch.zeros(B, 1, WRITE_HEADS, D_V, dtype=torch.bfloat16)
    plane = torch.zeros(4)
    state = SimpleNamespace(_plane=plane)
    seeded, calls = [], []
    monkeypatch.setattr(subjects, "bundle_of", lambda spec, drawn: (routes, values, "masks", "density"))
    monkeypatch.setattr(fsla, "dense_state", bound(fsla.dense_state, lambda *a, **k: state))
    monkeypatch.setattr(decode_cells, "seed", lambda given, entry: seeded.append(entry) or given._plane.copy_(entry))

    def prefill(*a, **k):
        calls.append((a, k))
        plane.add_(7)
        return "y", k["state"]

    monkeypatch.setattr(fsla, "prefill", prefill)
    fx = {"cell": SimpleNamespace()}
    for entry in (None, torch.arange(4, dtype=torch.float32)):
        plane.zero_()
        seeded.clear()
        calls.clear()
        monkeypatch.setattr(cells, "realize", lambda spec, entry=entry: SimpleNamespace(entry=entry))
        launch = subjects.SUBJECTS["op_prefill_synthetic_retaining"].build(fx)
        held = plane.clone()
        assert len(seeded) == (entry is not None) and launch.state_bytes == plane.numel() * plane.element_size()
        for _ in range(3):
            assert launch.call() == "y"
            assert not torch.equal(plane, held)
            launch.reset()
            assert torch.equal(plane, held)
        assert len(calls) == 4 and all(k == {"state": state} for _, k in calls)
        assert all(a == (routes, values, "masks", "density") for a, _ in calls)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("subject,start,count", [
    (subjects.SUBJECTS["kernel_produce_decode"].build, 0, 1), (subjects.SUBJECTS["projected_decode_empty"].build, TOKENS, 1),
    (subjects.SUBJECTS["projected_decode_populated"].build, TOKENS, 1),
    (subjects.SUBJECTS["projected_prefill_continued"].build, 3, TOKENS),
])
def test_timed_slice_owns_only_the_selected_tokens(fixture, batch, subject, start, count):
    fx, _, _ = fixture
    fx["cell"] = SimpleNamespace(B=batch, tokens=TOKENS, context=3)
    x = torch.arange(batch * (TOKENS + 3) * 8).reshape(batch, TOKENS + 3, 8).bfloat16()
    fx["x"] = x
    state = State()
    state.plane = state._plane = torch.zeros(4)
    fx["layer"].new_state = lambda batch, device: state
    launch = subject(fx)
    held = inspect.getclosurevars(launch.call).nonlocals
    assert all(t is not fx for t in held.values())
    (timed,) = [t for t in held.values() if torch.is_tensor(t)]
    assert torch.equal(timed, x[:, start:start + count])
    assert timed.is_contiguous() and timed.untyped_storage().nbytes() == timed.nbytes
    assert timed.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
