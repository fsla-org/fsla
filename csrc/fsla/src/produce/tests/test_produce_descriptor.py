# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Check the producer's memoized call facts and the planner's compiled key on CPU.

Symbols: ``G`` read terms per write head, ``H_w`` write heads, ``d_v`` value channels.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

from fsla.ops import produce  # noqa: E402
from hardware import registry  # noqa: E402

TOOL = ROOT / "csrc" / "fsla" / "plan_tool"
DEVICE = registry.device_point()
ENV = (ROOT / "csrc" / "fsla" / "src" / "common" / "plan" / "environment.cu").read_text()


def _facts(widths=(16, 64), **override) -> dict[str, int]:
    base = dict(widths=tuple(widths), read_terms=2, write_heads=4, hidden=256, d_v=64, tokens=1024, batch_terms=16,
                write=[0, 1], read=[0, 1, -1, 2])
    base.update(override)
    return produce.producer_call_facts(**base)


def _plan(facts: dict[str, int]):
    return subprocess.run(
        [str(TOOL), "--kernel", "produce", "--device", ",".join(f"{k}={v}" for k, v in DEVICE.items()), "--call",
         ",".join(f"{k}={v}" for k, v in facts.items())], capture_output=True, text=True, timeout=120)


def test_the_call_facts_state_the_logical_widths_the_depth_and_the_solves():
    facts = _facts((1, 13, 256))
    assert [facts[f"width_{k}"] for k in (1, 2, 3, 4)] == [1, 13, 256, 0]
    assert facts["levels"] == 3 and facts["read_terms"] == 2 and facts["write_heads"] == 4 and facts["batch_terms"] == 16
    assert (facts["solve_softmax"], facts["solve_entmax_15"], facts["solve_entmax_2"], facts["copy_tied"]) == (1, 1, 1, 1)
    plain = _facts(write=[0, 0], read=[0, 0, 0, 0])
    assert (plain["solve_softmax"], plain["solve_entmax_15"], plain["solve_entmax_2"], plain["copy_tied"]) == (1, 0, 0, 0)


@pytest.mark.parametrize("override, text", [
    ({"widths": (16, 257)}, "level 2 is 257 wide: a level's logical width is 1 to 256"),
    ({"widths": (0, 16)}, "level 1 is 0 wide: a level's logical width is 1 to 256"),
    ({"widths": ()}, "the producer takes 1 to 4 levels, got 0"),
    ({"widths": (16,) * 5}, "the producer takes 1 to 4 levels, got 5"),
    ({"read_terms": 17}, "the producer takes 1 to 16 read terms per write head, got 17"),
    ({"hidden": 12}, "hidden width is a multiple of 8"),
    ({"d_v": 3}, "the producer's value channels are even and at most 256, got 3"),
    ({"d_v": 258}, "the producer's value channels are even and at most 256, got 258"),
    ({"tokens": 0}, "the producer takes a token, a write head and a batch-head or more"),
    ({"tokens": 1, "mode": 1, "residues": 1}, "a decode call of the producer writes no lo plane"),
    ({"residues": 2}, "residues must be 0 or 1"),
    ({"tokens": 2, "mode": 1}, "a decode call of the producer is one token a sequence, got 2"),
])
def test_a_context_no_descriptor_allows_is_refused_by_name(override, text):
    with pytest.raises(ValueError, match=text):
        _facts(**override)


@pytest.mark.parametrize("depth", range(1, 5))
@pytest.mark.parametrize("residues", [0, 1])
def test_prefill_at_each_depth_selects_the_requested_residues(depth, residues):
    facts = _facts((16,) * depth, residues=residues, write=[0] * depth, read=[1, 2] * depth)
    run = _plan(facts)
    assert run.returncode == 0 and f"arm: residues={residues} decode=0 stamp=0" in run.stdout, run.stderr


def test_alternating_residual_requests_cache_distinct_descriptors(monkeypatch):
    from fsla.routing.producer import Routing, RoutingTerm
    from fsla.routing.types import softmax

    term = RoutingTerm((softmax(),))
    routing = Routing(topology=(16,), write=term, read=(term,))
    x = torch.empty(1, 1, 64)
    from fsla.routing.projection import ProducerWeights

    weights = ProducerWeights(torch.empty(1, 34, 64), None, torch.empty(1, 2), torch.empty(8, 64))
    calls = []

    def describe(*, kernel, device, **facts):
        calls.append((kernel, facts["mode"], facts["residues"], facts["stamp"]))
        return produce.Descriptor(kernel, device, tuple(facts.items()), ())

    monkeypatch.setattr(produce, "descriptor", describe)
    monkeypatch.setattr(produce, "device_index", lambda device: 0)
    produce._produce_descriptor.cache_clear()
    try:
        plain, saved, again, repeated = [produce.producer_descriptor(x, routing, weights, lo=lo)
                                         for lo in (False, True, False, True)]
        assert plain is again and saved is repeated and plain is not saved
        assert plain["residues"] == 0 and saved["residues"] == 1
        produce.producer_descriptor(x, routing, weights, decode=True)
        with pytest.raises(ValueError, match="writes no lo plane"):
            produce.producer_descriptor(x, routing, weights, decode=True, lo=True)
        assert calls == [("produce", 0, 0, 0), ("produce", 0, 1, 0), ("produce", 1, 0, 0)]
    finally:
        produce._produce_descriptor.cache_clear()


@pytest.mark.parametrize("stamp", [0, 1])
def test_decode_selects_the_requested_stamp_level_in_the_full_build(stamp):
    run = _plan(_facts(tokens=1, mode=1, stamp=stamp))
    assert run.returncode == 0 and f"arm: residues=0 decode=1 stamp={stamp}" in run.stdout, run.stderr


@pytest.mark.parametrize("mode, residues, stamp", [(1, 1, 0), (1, 1, 1), (0, 0, 1), (0, 1, 1), (0, 2, 0), (1, 0, 2)])
def test_direct_planner_requests_reject_unsupported_combinations(mode, residues, stamp):
    facts = _facts(tokens=1, mode=mode, stamp=stamp)
    run = _plan(dict(facts, residues=residues))
    assert run.returncode == 1, run.stdout
    assert "residues" in run.stderr or "stamp" in run.stderr, run.stderr


def test_the_planner_checks_the_descriptor_and_picks_its_matchers_arm():
    assert "checked_descriptor<produce::Kernel>(words, device)" in ENV and "produce_arm(d)" in ENV
    assert "(the operands are not the descriptor's form)" in ENV
