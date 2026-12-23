# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A STAMPED CALL'S ROWS BOUND BEFORE ITS FIRST LAUNCH (docs/specs/measurement/stamps.md#bound-before-the-first-launch): a
stamped arm binds its launch's rows with a copy on its stream (`common/stamp_rows.cuh`), so a call of several launches runs
its host halves twice (`fsla.ops._ext.call_passes`): the first pass binds every launch's rows and launches none, the second
launches each on the rows the first bound. No stream operation of the call sits between two of its launches, and its dependent
launches overlap as an unstamped call's do.

No device: the composed prefill (`fsla.ops.prefill.prefill`) runs on CPU operands over a stand-in extension whose launch sites
ask the library's own host half (`stamp_rows::launch_site`, `hold`, `play`, `done`, in `tests/stamp_passes_probe`) what
each issues on its stream, and every torch operation the call dispatches is recorded beside them.

Symbols: ``B`` batch, ``T`` tokens, ``H`` term planes.
"""
from __future__ import annotations

import pathlib
import subprocess

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import fsla
from fsla.engine.plan import PrefillLaunch, PrefillOperands, PrefillWorkspace
from fsla.ops.descriptor import Descriptor

PROBE = pathlib.Path(__file__).resolve().parents[5] / "tests" / "stamp_passes_probe"
#: the composed call's launch sites, each `(kernel, CTAs, unit)`: the planning launch's and the carry's in the carry's one
#: extension call, the intra's and the readout's each in its own
CARRY = (("carry_plan_kernel", 9, 0), ("carry_kernel", 128, 1))
INTRA = (("intra_kernel", 64, 2),)
READOUT = (("readout_kernel", 4, 3),)


class Probe:
    """The library's host half of the binding, a line a question (`tests/integration/fixtures/stamp_passes_probe.cpp`)."""

    def __init__(self):
        self.visits: list[str] = []
        self.run = subprocess.Popen([str(PROBE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def ask(self, line: str) -> str:
        self.run.stdin.write(line + "\n")
        reply = self.run.stdout.readline().strip()
        if reply.startswith("refused "):
            raise RuntimeError(reply.removeprefix("refused "))
        return reply

    def close(self):
        self.run.stdin.close()
        self.run.wait(timeout=60)


class Stamped:
    """The tree's own library's extension as a stamped call reaches it: its trace ops the probe's, and each launch site's
    answer what it puts on the call's stream -- a copy of its rows' base (`copy`) and its launch (`launch`) -- in `stream`."""

    def __init__(self, probe: Probe, stream: list):
        self.probe, self.stream = probe, stream

    def fsla_trace_hold(self) -> bool:
        return self.probe.ask("hold") == "hold 1"

    def fsla_trace_play(self) -> None:
        self.probe.ask("play")

    def fsla_trace_done(self) -> None:
        self.probe.ask("done")

    def fsla_trace_reset(self) -> None:
        self.probe.ask("reset")

    def sites(self, sites, cap=8) -> None:
        for kernel, blocks, unit in sites:
            self.probe.visits.append(kernel)
            _site, copy, launch, first = self.probe.ask(f"site {kernel} {blocks} 4 {cap} {unit}").split()
            self.stream += [("copy", kernel, int(first))] * int(copy) + [("launch", kernel, int(first))] * int(launch)

    def carry(self, *_operands) -> None:
        self.sites(CARRY)

    def intra(self, *_operands) -> None:
        self.sites(INTRA, cap=0)

    def readout(self, *_operands) -> None:
        self.sites(READOUT, cap=0)


class Operations(TorchDispatchMode):
    """Every torch operation the call dispatches, in `stream` beside the launch sites' answers."""

    def __init__(self, stream: list):
        super().__init__()
        self.stream = stream

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.stream.append(("op", str(func), None))
        return func(*args, **(kwargs or {}))


@pytest.fixture
def probe():
    probe = Probe()
    probe.ask("bind 1000000")
    yield probe
    probe.close()


def _launch() -> PrefillLaunch:
    """A prefill launch's operands on the CPU: a layer's producer over random tokens, 64 value channels."""
    torch.manual_seed(0)
    routing = fsla.Routing(topology=(16, 16), write=fsla.RoutingTerm((fsla.softmax(),) * 2),
                           read=(fsla.RoutingTerm((fsla.softmax(),) * 2),))
    layer = fsla.FSLA(routing, hidden_size=32, num_heads=2, d_v=64)
    routes, values, masks, density = layer._produce(torch.randn(1, 64, 32))
    operands = PrefillOperands(routes=routes, values=values, masks=masks, density=density, decay=None, state_in=None,
                               state_out=None)
    workspace = PrefillWorkspace(buffer=torch.zeros(1, dtype=torch.uint8))
    #: the stamped extension stands in for the ops, so the call's descriptor is only carried to them: its words are none,
    #: and its stamp level, coarse, is what makes the call a stamped one
    descriptor = Descriptor(kernel="prefill", device=-1, call=(("stamp", 1),), words=())
    return PrefillLaunch(descriptor=descriptor, operands=operands, workspace=workspace)


def _stamped(monkeypatch, probe) -> list:
    """The call's stream, empty, and the stamped extension reached by the call's ops."""
    stream: list = []
    ext = Stamped(probe, stream)
    for where in ("fsla.ops._ext", "fsla.ops.carry", "fsla.ops.intra", "fsla.ops.readout"):
        monkeypatch.setattr(f"{where}.extension", lambda: ext, raising=False)
    return stream


def between_launches(stream: list) -> list:
    """The stream's entries after the call's first launch and before its last that are not launches."""
    at = [i for i, entry in enumerate(stream) if entry[0] == "launch"]
    return [entry for entry in stream[at[0]:at[-1]] if entry[0] != "launch"]


def test_the_composed_call_binds_only_stamped_rows_before_any_launch(monkeypatch, probe):
    """Stand in for the unfinished carry read. Intra and readout use their unstamped arms."""
    from fsla.ops.carry import output_planes
    from fsla.ops.prefill import prefill

    launch = _launch()
    stream = _stamped(monkeypatch, probe)
    ext = Stamped(probe, stream)
    planes = output_planes(launch.operands.routes, launch.operands.values)

    def carry(*args, **kwargs):
        ext.carry()
        return planes

    monkeypatch.setattr("fsla.ops.prefill.carry", carry)
    with Operations(stream):
        prefill(launch)
    launches = [entry for entry in stream if entry[0] == "launch"]
    copies = [entry for entry in stream if entry[0] == "copy"]
    order = ["carry_plan_kernel", "carry_kernel", "intra_kernel", "readout_kernel"]
    assert probe.visits == order * 2
    assert [kernel for _, kernel, _ in launches] == order
    assert [row for _, _, row in launches[2:]] == [-1, -1]
    assert [(k, row) for _, k, row in copies] == [(k, row) for _, k, row in launches[:2]]
    assert stream.index(copies[-1]) < stream.index(launches[0])
    assert between_launches(stream) == []
    assert any(entry[0] == "op" for entry in stream)


def test_standalone_intra_launches_once_without_rows(monkeypatch, probe):
    from fsla.ops.carry import output_planes
    from fsla.ops.intra import intra

    launch = _launch()
    ops = launch.operands
    stream = _stamped(monkeypatch, probe)
    probe.ask("reset")
    num, den = output_planes(ops.routes, ops.values)
    intra(ops.routes, ops.values, num, den, launch.descriptor)
    assert stream == [("launch", "intra_kernel", -1)]


def test_standalone_readout_launches_once_without_rows(monkeypatch, probe):
    from fsla.ops.carry import output_planes
    from fsla.ops.readout import readout

    launch = _launch()
    ops = launch.operands
    stream = _stamped(monkeypatch, probe)
    probe.ask("reset")
    num, den = output_planes(ops.routes, ops.values)
    readout(num, den, torch.empty_like(ops.values), launch.descriptor)
    assert probe.visits == ["readout_kernel"] * 2
    assert stream == [("launch", "readout_kernel", -1)]


def test_nested_calls_return_the_play_result_and_keep_other_threads_live(monkeypatch, probe):
    from fsla.ops._ext import call_passes

    descriptor = _launch().descriptor
    stream = _stamped(monkeypatch, probe)
    ext = Stamped(probe, stream)

    def run():
        ext.carry()
        call_passes(descriptor, ext.intra)
        assert probe.ask("thread") == "thread 1 1"
        return len(stream)

    assert call_passes(descriptor, run) == 5
    assert [kind for kind, _, _ in stream] == ["copy", "copy", "launch", "launch", "launch"]
    ext.sites(CARRY[:1])
    assert [kind for kind, _, _ in stream[-2:]] == ["copy", "launch"]


@pytest.mark.parametrize("failure", ["hold", "play", "done"])
def test_failed_pass_discards_the_recording_and_restores_live_launches(monkeypatch, probe, failure):
    from fsla.ops._ext import call_passes

    descriptor = _launch().descriptor
    stream = _stamped(monkeypatch, probe)
    ext = Stamped(probe, stream)
    passes = iter(("hold", "play"))

    def run():
        phase = next(passes)
        if failure != "done" or phase == "hold":
            ext.carry()
        if failure == phase:
            raise ValueError("launch failed")

    with pytest.raises((ValueError, RuntimeError), match="0 launched" if failure == "done" else "launch failed"):
        call_passes(descriptor, lambda: call_passes(descriptor, run))
    ext.intra()
    assert stream[-1] == ("launch", "intra_kernel", -1)
    with pytest.raises(RuntimeError, match="no stamp rows bound"):
        ext.carry()
    probe.ask("bind 1000000")
    call_passes(descriptor, lambda: ext.sites(CARRY[:1]))
    assert stream[-2:] == [("copy", "carry_plan_kernel", 0), ("launch", "carry_plan_kernel", 0)]


def test_a_call_at_the_stamp_level_none_runs_once(monkeypatch):
    """A call whose descriptor states no stamps runs one pass and asks the extension nothing: its arms bind no rows, in the
    tree's own library (which has the trace ops) as in a wheel's (which has none)."""
    from fsla.ops import _ext

    def refused():
        raise AssertionError("an unstamped call reaches no trace op")

    monkeypatch.setattr("fsla.ops._ext.extension", refused)
    unstamped = Descriptor(kernel="prefill", device=-1, call=(("stamp", 0),), words=())
    calls = []
    _ext.call_passes(unstamped, lambda: calls.append(1))
    assert calls == [1]


def test_a_held_call_refuses_what_would_move_or_drop_its_rows(probe):
    """A unit launched twice in one held call (its row base is one constant: its second copy would move the first launch's
    rows), a second pass that is not the first's call, and a call done before its second pass launched all are refused by
    name; a call inside a held call's passes runs in them."""
    assert probe.ask("hold") == "hold 1"
    assert probe.ask("hold") == "hold 0"
    probe.ask("site carry_kernel 128 4 8 1")
    with pytest.raises(RuntimeError, match="unit twice"):
        probe.ask("site carry_kernel 128 4 8 1")
    probe.ask("site readout_kernel 64 4 8 2")
    probe.ask("play")
    with pytest.raises(RuntimeError, match="not one call's"):
        probe.ask("site readout_kernel 64 4 8 2")
    probe.ask("bind 1000000")
    probe.ask("hold")
    probe.ask("site carry_kernel 128 4 8 1")
    probe.ask("site readout_kernel 64 4 8 2")
    probe.ask("play")
    assert probe.ask("site carry_kernel 128 4 8 1") == "site 0 1 0"
    with pytest.raises(RuntimeError, match="1 launched"):
        probe.ask("done")
    probe.ask("site readout_kernel 64 4 8 2")
    with pytest.raises(RuntimeError, match="past the 2 launches"):
        probe.ask("site readout_kernel 64 4 8 2")
    probe.ask("done")
