# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S RUN-TIME DESCRIPTOR CHECK (fsla/ops/produce.py `producer_call_facts`, `producer_descriptor`;
docs/specs/interface/descriptors.md): the producer builds its descriptor from its run-time context -- the forward's
(`produce`), or the backward profile's (`produce_backward`) with a gradient on -- and refuses by name a context no
descriptor allows; the planner checks the descriptor and picks its matcher's arm (`lo` 0 for the forward, 1 for the
backward profile), refusing operands of another form. No device: the Python builder's refusals, the planner (`plan_tool
--kernel produce|produce_backward`) on a call by hand -- the registry holds no descriptor of either profile, so it refuses
every call -- and the planner's refusals read off its source. The producer's kernel is not built.

Symbols: ``G`` read terms per write head, ``H_w`` write heads, ``d_v`` value channels.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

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


def _plan(profile: str, facts: dict[str, int]):
    return subprocess.run(
        [str(TOOL), "--kernel", profile, "--device", ",".join(f"{k}={v}" for k, v in DEVICE.items()), "--call",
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
])
def test_a_context_no_descriptor_allows_is_refused_by_name(override, text):
    with pytest.raises(ValueError, match=text):
        _facts(**override)


@pytest.mark.parametrize("profile", ["produce", "produce_backward"])
def test_the_empty_contract_refuses_every_call_by_name(profile):
    """The registry holds no descriptor of either profile: the planner refuses the device part's device, naming the
    profile's contract."""
    run = _plan(profile, _facts())
    assert run.returncode == 1 and f"FSLA's {profile} contract" in run.stderr, run.stderr


def test_the_planner_checks_the_descriptor_and_picks_its_matchers_arm():
    assert "checked_descriptor<K>(words, device)" in ENV and "produce_arm(d).lo" in ENV


@pytest.mark.parametrize("text", [
    "(the forward) or '",
    "(the operands are not the descriptor's form)",
])
def test_the_planners_refusals_are_named(text):
    assert text in ENV
