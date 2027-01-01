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
    base = dict(widths=tuple(widths), read_terms=2, write_heads=4, hidden=256, d_v=64, batch_terms=16,
                write=[0, 1], read=[0, 1, -1, 2])
    base.update(override)
    return produce.producer_call_facts(**base)


def _plan(kernel: str, facts: dict[str, int]):
    return subprocess.run(
        [str(TOOL), "--kernel", kernel, "--device", ",".join(f"{k}={v}" for k, v in DEVICE.items()), "--call",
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
    ({"write_heads": 0}, "positive write heads"),
])
def test_a_context_no_descriptor_allows_is_refused_by_name(override, text):
    with pytest.raises(ValueError, match=text):
        _facts(**override)


@pytest.mark.parametrize("depth", range(1, 5))
@pytest.mark.parametrize("save_for_backward", [0, 1])
def test_prefill_at_each_depth_selects_the_requested_save_for_backward(depth, save_for_backward):
    facts = _facts((16,) * depth, write=[0] * depth, read=[1, 2] * depth)
    run = _plan("produce_prefill", dict(facts, tokens=1024, save_for_backward=save_for_backward))
    assert run.returncode == 0 and f"arm: save_for_backward={save_for_backward}" in run.stdout, run.stderr


def test_alternating_training_requests_cache_distinct_descriptors(monkeypatch):
    from fsla.routing.producer import Routing, RoutingTerm
    from fsla.routing.types import softmax

    term = RoutingTerm((softmax(),))
    routing = Routing(widths=(16,), write=term, read=(term,))
    x = torch.empty(1, 1, 64, dtype=torch.bfloat16)
    from fsla.routing.projection import ProducerWeights

    weights = ProducerWeights(torch.empty(1, 34, 64), None, torch.empty(1, 2), torch.empty(8, 64))
    calls = []

    def describe(*, kernel, device, **facts):
        calls.append((kernel, facts.get("tokens"), facts.get("save_for_backward"), facts.get("stamp")))
        return produce.Descriptor(kernel, device, tuple(facts.items()), ())

    monkeypatch.setattr(produce, "descriptor", describe)
    monkeypatch.setattr(produce, "device_index", lambda device: 0)
    produce._cached_produce_prefill.cache_clear()
    produce._cached_produce_decode.cache_clear()
    try:
        plain, saved, again, repeated = [produce.prefill_descriptor(x, routing, weights, save_for_backward=save)
                                         for save in (False, True, False, True)]
        assert plain is again and saved is repeated and plain is not saved
        assert plain["save_for_backward"] == 0 and saved["save_for_backward"] == 1
        token = produce.decode_descriptor(x, routing, weights)
        assert token is produce.decode_descriptor(x, routing, weights)
        assert token is not produce.decode_descriptor(x, routing, weights, stamp=1)
        assert calls == [("produce_prefill", 1, 0, None), ("produce_prefill", 1, 1, None),
                         ("produce_decode", None, None, 0), ("produce_decode", None, None, 1)]
        with pytest.raises(ValueError, match="one token"):
            produce.decode_descriptor(x.expand(-1, 2, -1), routing, weights)
    finally:
        produce._cached_produce_prefill.cache_clear()
        produce._cached_produce_decode.cache_clear()


@pytest.mark.parametrize("depth", range(1, 5))
@pytest.mark.parametrize("stamp", [0, 1])
def test_decode_selects_only_the_stamp_level(depth, stamp):
    facts = _facts((16,) * depth, write=[0] * depth, read=[1, 2] * depth)
    run = _plan("produce_decode", dict(facts, stamp=stamp))
    assert run.returncode == 0 and f"arm: stamp={stamp}" in run.stdout, run.stderr


@pytest.mark.parametrize("extra", [{"save_for_backward": 1}, {"stamp": 2}, {"tokens": 2}, {"mode": 1}])
def test_decode_refuses_unsupported_facts(extra):
    run = _plan("produce_decode", {**_facts(), "stamp": 0, **extra})
    assert run.returncode == 1 and next(iter(extra)) in run.stderr, run.stderr


@pytest.mark.parametrize("extra", [{"save_for_backward": 2}, {"stamp": 1}, {"tokens": 0}, {"mode": 0}])
def test_prefill_refuses_unsupported_facts(extra):
    run = _plan("produce_prefill", {**_facts(), "tokens": 1, "save_for_backward": 0, **extra})
    assert run.returncode == 1 and next(iter(extra)) in run.stderr, run.stderr


@pytest.mark.parametrize("kernel", ["produce_decode", "produce_prefill"])
def test_the_planner_checks_the_descriptor_and_picks_its_matchers_arm(kernel):
    assert f"checked_descriptor<{kernel}::Kernel>(words, device)" in ENV and f"{kernel}_arm(d)" in ENV
    assert "(the operands are not the descriptor's form)" in ENV
