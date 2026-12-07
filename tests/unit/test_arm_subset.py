"""THE DISTRIBUTED LIBRARY'S ARMS (bazel/arm_subset.py, docs/guides/build-graph.md#arms): of the directories compiled for every
descriptor's rows, the files of the arms the distributed descriptors' rows name, under the names the tree's own library gave
them."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bazel"))

import arm_subset  # noqa: E402

ALL = [[1, 0], [1, 1], [2, 0], [2, 1]]


def test_an_arm_keeps_its_index_among_every_descriptors_rows():
    assert arm_subset.kept(ALL, [[1, 0], [2, 0]], "carry_plan") == ["carry_plan_arm_0", "carry_plan_arm_2"]
    assert arm_subset.kept(ALL, ALL, "carry_plan") == [f"carry_plan_arm_{i}" for i in range(4)]


def test_a_distributed_row_that_is_no_compiled_arm_is_refused():
    with pytest.raises(SystemExit, match="none of the arms compiled for every descriptor"):
        arm_subset.kept(ALL, [[3, 0]], "carry_plan")


def _run(tmp_path: Path, rows: list[list[int]], held: Path) -> Path:
    for name, arms in (("all.json", ALL), ("rows.json", rows)):
        (tmp_path / name).write_text(json.dumps({"key": ["levels", "stamp"], "arms": arms}))
    out = tmp_path / "part"
    sys.argv = ["arm_subset.py", "--all-rows", str(tmp_path / "all.json"), "--rows", str(tmp_path / "rows.json"),
                "--family", "carry_plan", "--directory", f"{held}={out}"]
    assert arm_subset.main() == 0
    return out


def test_the_part_is_the_named_arms_files_and_no_other(tmp_path):
    held = tmp_path / "objects"
    held.mkdir()
    for i in range(4):
        (held / f"carry_plan_arm_{i}.pic.o").write_text(f"arm {i}")
    out = _run(tmp_path, [[1, 0], [2, 0]], held)
    assert sorted(f.name for f in out.iterdir()) == ["carry_plan_arm_0.pic.o", "carry_plan_arm_2.pic.o"]
    assert (out / "carry_plan_arm_2.pic.o").read_text() == "arm 2"


def test_a_directory_that_lacks_a_named_arm_is_refused(tmp_path):
    held = tmp_path / "objects"
    held.mkdir()
    (held / "carry_plan_arm_0.pic.o").write_text("arm 0")
    with pytest.raises(SystemExit, match="holds no file of"):
        _run(tmp_path, [[1, 0], [2, 0]], held)
