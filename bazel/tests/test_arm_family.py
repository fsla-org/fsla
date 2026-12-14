"""The arm macro (`bazel/arms.bzl`'s `kernel_arms`) on the fixture kernel (tests/integration/fixtures/fixture_arm_rows.json),
which is not a shipped family: the graph made the Python table, the selection header and one unit an arm for each built
architecture, each with the kernel its arm names and no other. The generated files are the graph's
(tests/BUILD.bazel's `fixture`), read
here as data; the objects are the units' own compiles, whose kernels are warpline's static manifest of them
(tests/BUILD.bazel's `fixture_arms_check_sm_<arch>`)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "bazel"))

import arms  # noqa: E402

from hardware import registry  # noqa: E402

GENERATED = ROOT / "tests" / "generated"
#: the rows of tests/integration/fixtures/fixture_arm_rows.json, as the table must carry them
EXPECTED_ROWS = ((32, 1, 0), (32, 1, 1), (64, 2, 1))


@pytest.fixture(scope="module")
def table():
    return arms.Table(GENERATED / "fixture_arms.py")


def test_the_table_is_the_declared_rows_on_the_decode_key(table):
    assert table.key == ("d_v", "levels", "decay")
    assert table.arms == EXPECTED_ROWS


def test_the_selection_header_carries_every_row_of_the_list(table):
    text = (GENERATED / "fixture_selection.inc").read_text()
    assert arms.check_built_arm_table(text, list(range(len(table.arms))), table, "fixture") == []
    assert "#define FSLA_FIXTURE_ARM_COUNT 3" in text and "#define FSLA_FIXTURE_ARM_DECLARED 3" in text
    assert "  F(2, 64, 2, 1)" in text


def test_a_narrowed_contract_or_an_unbuilt_architecture_makes_an_iteration_build():
    built = registry.built()
    archs = [x.removeprefix("sm_") for x in built]
    assert not arms.is_iteration("full", archs, built)
    assert arms.is_iteration("decode_d32_l2", archs, built)
    assert arms.is_iteration("full", archs[:-1], built)


@pytest.mark.parametrize("arch", [a.removeprefix("sm_") for a in registry.built()])
@pytest.mark.parametrize("arm", range(len(EXPECTED_ROWS)))
def test_each_arm_has_a_unit_for_each_built_architecture_defining_its_own_kernel(arch, arm):
    #: an architecture's arms are one directory of objects, a file an arm (bazel/cuda.bzl's `cuda_arm_units`), and the
    #: architecture's kernels the static manifest of them warpline wrote, every arm's kernel once and no other
    assert (GENERATED.parent / f"fixture_arms_sm_{arch}.objects" / f"fixture_arm_{arm}.pic.o").is_file()
    manifest = json.loads((GENERATED.parent / f"fixture_arms_check_sm_{arch}.manifest.json").read_text())
    found = sorted(p["name"] for p in manifest["places"] if p["kernel"])
    assert len(found) == len(EXPECTED_ROWS), found
    assert len([name for name in found if re.search(rf"arm_kernelILi{arm}E(?:Li\d+E){{3}}E", name)]) == 1, found
