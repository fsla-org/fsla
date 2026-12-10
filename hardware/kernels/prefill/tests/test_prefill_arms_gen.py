# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PREFILL FAMILIES' MATCHERS OVER THE CONTRACT (`csrc/fsla/src/common/plan/prefill_arms.h`, `arms_gen.cpp --family`,
docs/specs/interface/descriptors.md): the planning launch's, the carry's, the intra's and the readout's arms are what
their matchers reach over the prefill's descriptors, written by the build as each family's rows file
(`//csrc/fsla:<family>_arm_plan`), which its units are compiled from: a descriptor no arm covers fails the generator."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bazel"))
sys.path.insert(0, str(ROOT / "tools"))


from hardware import registry  # noqa: E402

TOOL = ROOT / "csrc" / "fsla" / "arms_gen"

#: every arm the contexts of the prefill's DISTRIBUTED descriptors reach, a family each, in canonical order (the planning
#: launch's at the stamp level none: a level above it is an internal descriptor's, docs/specs/measurement/stamps.md). The
#: depth-4 descriptors are owed, waiting on the planning launch alone: its matcher skips them and every other family's reaches
#: their arms
REACHED = {
    "carry_plan": [[levels, 0] for levels in (1, 2, 3)],
    "carry": [[levels, share, 1024, state, 0] for levels in (1, 2, 3, 4) for share in (32, 64) for state in (0, 1)],
    "intra": [[channels, 1024] for channels in (32, 64, 96, 128)],
    "readout": [[levels] for levels in (1, 2, 3, 4)],
}


def _run(contexts: str, tmp_path: Path, *args: str):
    path = tmp_path / "contexts.txt"
    path.write_text(contexts)
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return subprocess.run([str(TOOL), *args, "--contexts", str(path), "--out-dir", str(out)], capture_output=True,
                          text=True, timeout=120), out


def _contract_with(tmp_path: Path, part: str, family: str, **facts) -> str:
    """The prefill contexts `family`'s matcher reads, with the facts of the part `part` (`call_wide`) replaced."""
    root = tmp_path / "registry"
    shutil.copytree(registry.ROOT, root, ignore=shutil.ignore_patterns("__pycache__", "*.py", "BUILD.bazel"))
    (root / "parts" / "device" / "hopper_sm90a.json").write_text(json.dumps(registry.part("device/hopper_sm90a")))
    file = root / "kernels" / "prefill" / "parts" / f"{part}.json"
    data = json.loads(file.read_text())
    for fact, value in facts.items():
        data["facts"][fact]["value"] = value
    file.write_text(json.dumps(data))
    return registry.contexts_text("prefill", registry.contexts("prefill", root, serving=family))


@pytest.mark.parametrize("family", sorted(REACHED))
def test_each_familys_matcher_over_the_prefill_contract_reaches_its_arms_and_the_graph_holds_them(family, tmp_path):
    run, out = _run(registry.contexts_text("prefill", registry.contexts("prefill", serving=family)), tmp_path, "--family",
                    family, "--sample", "64", "--seed", "7")
    assert run.returncode == 0, run.stderr
    assert json.loads((out / f"{family}_arm_rows.json").read_text())["arms"] == REACHED[family]
    #: the graph's rows are the tree's own: every descriptor's, the internal ones among them, of which the distributed
    #: descriptors' arms are a part (the distributed library links that part, bazel/arm_subset.py)
    (tmp_path / "own").mkdir()
    own = registry.contexts("prefill", internal=True, serving=family)
    run, out = _run(registry.contexts_text("prefill", own), tmp_path / "own", "--family", family, "--sample", "64",
                    "--seed", "7")
    assert run.returncode == 0, run.stderr
    graph = json.loads((ROOT / "csrc" / "fsla" / f"{family}_plan" / f"{family}_arm_rows.json").read_text())
    assert graph["family"] == family and graph["arms"] == json.loads((out / f"{family}_arm_rows.json").read_text())["arms"]
    assert all(row in graph["arms"] for row in REACHED[family])


def test_the_carry_reaches_the_share_of_32_only_from_a_value_width_up_to_32():
    record = (ROOT / "csrc" / "fsla" / "carry_plan" / "carry_selection_record.txt").read_text().splitlines()[1:]
    shares = {}  # (descriptor, d_v) -> the shares its context reaches: one context a listed width
    for line in record:
        context = line.split("\t")[0]
        descriptor, _, d_v = context.partition(" d_v=")  # the one width of the base part (64) is no alternative
        d_v = d_v or "64"
        shares[(descriptor, int(d_v))] = {int(share) for share in re.findall(r"share=(\d+)", line)}
    #: the distributed descriptors' contexts: the record is the tree's own, the internal descriptors' among them
    internal = set(registry.descriptors(kernel="prefill", folder=registry.INTERNAL))
    shares = {key: reached for key, reached in shares.items() if key[0] not in internal}
    assert len(shares) == 64
    for (descriptor, d_v), reached in shares.items():
        assert reached == ({32} if d_v <= 32 else {64}), (descriptor, d_v, reached)
        side = "narrow_" if d_v < 64 else "" if d_v == 64 else "wide_"
        assert descriptor.startswith(f"hopper_prefill_{side}d")


def test_a_descriptor_past_the_widest_stored_width_fails_the_carrys_generator_naming_a_point(tmp_path):
    run, out = _run(_contract_with(tmp_path, "call_wide", "carry", d_v={"lo": 65, "hi": 200}), tmp_path, "--family", "carry")
    assert run.returncode == 1
    assert "context 'hopper_prefill_wide_d" in run.stderr and "the point" in run.stderr and "d_v=129" in run.stderr
    assert "prefill_arms.h" in run.stderr and "to NONE" in run.stderr
    assert not list(out.iterdir()), "a refused contract writes no arm list"


def test_an_owed_descriptor_withholds_only_the_kernels_it_waits_on_from_their_matchers():
    """The depth-4 descriptors wait on the planning launch: its contexts are the active descriptors', every other family's add
    the owed ones', and the arms follow (`REACHED`)."""
    waiting = {name for name, data in registry.owed_descriptors(kernel="prefill").items() if "carry_plan" in data["owed"]}
    assert waiting == {f"hopper_prefill_{side}d4" for side in ("", "narrow_", "wide_")}
    for family in REACHED:
        read = {c.descriptor for c in registry.contexts("prefill", serving=family)}
        assert (waiting <= read) == (family != "carry_plan"), family
        assert read >= {c.descriptor for c in registry.contexts("prefill")}
    assert registry.contexts("prefill", serving="carry_plan") == registry.contexts("prefill")


def test_a_family_reads_its_own_kernels_contexts_and_the_prefill_names_no_family_of_its_own(tmp_path):
    prefill = registry.contexts_text("prefill", registry.contexts("prefill"))
    run, _ = _run(registry.contexts_text("decode", registry.contexts("decode")), tmp_path, "--family", "carry")
    assert run.returncode == 1 and "the family carry reads no decode contract" in run.stderr
    run, _ = _run(prefill, tmp_path)
    assert run.returncode == 1 and "no family 'prefill'" in run.stderr
