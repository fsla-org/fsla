"""The coverage gate (`tools/lint/coverage.py`): a kernel no declaration names, and a pointer to nothing, are findings.

See docs/guides/tools/coverage.md.
"""
from __future__ import annotations

import re
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "lint"))

import coverage  # noqa: E402
import kernels  # noqa: E402
from fsla_devtools import cells  # noqa: E402
from fsla_devtools.cells import carry  # noqa: E402


def test_an_undeclared_kernel_is_a_finding(monkeypatch):
    real = kernels.kernels()
    ghost = replace(real[0], name="ghost_kernel")
    monkeypatch.setattr(kernels, "kernels", lambda src=kernels.SRC: [*real, ghost])
    assert any("`ghost_kernel`" in f and "is not declared" in f for f in coverage.findings())


def test_a_test_node_that_is_gone_does_not_resolve():
    here = "tools/lint/tests/test_coverage_gate.py"
    assert coverage.test_node_exists(f"{here}::test_a_test_node_that_is_gone_does_not_resolve[param]")
    assert not coverage.test_node_exists(f"{here}::test_that_was_renamed")
    assert not coverage.test_node_exists("tests/integration/no_such_file.py")


#: A KERNEL'S PACKAGE in a made tree: its checks and its measurements declared, and a unit test named for it
FAMILY = """kernel_checks(
    name = "check",
)

kernel_time(
    name = "time",
)

kernel_floor(
    name = "floor",
)

kernel_sanitize(
    name = "sanitize",
)
"""


def _made_tree(monkeypatch, tmp_path: Path) -> None:
    """The coverage gate over a made tree whose one kernel package, `fam`, declares every measurement."""
    package = tmp_path / coverage.SOURCES / "fam"
    (package / "tests").mkdir(parents=True)
    (package / "BUILD.bazel").write_text(FAMILY)
    (package / "tests" / "test_fam.py").write_text("")
    monkeypatch.setattr(coverage, "ROOT", tmp_path)


def test_a_floor_pointer_is_a_kernels_floor_next_to_it(monkeypatch, tmp_path):
    _made_tree(monkeypatch, tmp_path)
    assert coverage.measured("//csrc/fsla/src/fam:floor", "floor")  # the package's (kernel_floor)
    assert not coverage.measured("//csrc/fsla/src/fam:bound", "floor")
    assert not coverage.measured("//csrc/fsla/src/common:floor", "floor")    # a package that declares no measurements
    assert coverage._check("k", "floor", "//csrc/fsla/src/fam:floor", "at") == []
    assert coverage._check("k", "floor", "//csrc/fsla/src/common:floor", "at") != []


def test_the_obligations_are_the_macros_parameters_and_every_kernel_declares_each():
    wanted = coverage.obligations()
    assert wanted[:3] == ("oracle", "sanitizer", "phases") and "floor" in wanted
    for name, (entry, at) in coverage.declarations().items():
        assert set(entry) == set(wanted), (name, at)


def test_every_sanitizer_test_a_kernel_declares_exists():
    """A `:sanitize` of a package names tests that exist: the lane would launch nothing otherwise."""
    for build in sorted((ROOT / coverage.SOURCES).glob("*/BUILD.bazel")):
        text = build.read_text()
        call = text.find("kernel_sanitize(")
        if call < 0:
            continue
        start = text.find("tests = [", call)
        for node in re.findall(r'"(tests/[^"]+::[^"]+)"', text[start:text.index("]", start)]):
            assert coverage.test_node_exists(node), node


def _declared(monkeypatch, kernel: str, **entries) -> None:
    """The tree's declarations with `kernel`'s entries changed."""
    real = coverage.declarations()
    changed = {**real, kernel: (real[kernel][0] | entries, real[kernel][1])}
    monkeypatch.setattr(coverage, "declarations", lambda sources=None: changed)


def test_an_owed_obligation_is_backlog_and_not_a_finding(monkeypatch):
    assert not any("owes" in f for f in coverage.findings())
    _declared(monkeypatch, "csrc_stamp_kernel", phases={"owed": "a ledger not yet read"})
    assert not any("owes" in f for f in coverage.findings())
    assert any("phases" in line for line in coverage.owed())


def test_the_check_and_the_stamps_are_never_owed(monkeypatch, tmp_path):
    """A kernel lands with its `:check` and its stamps: an `owed` entry of either is a finding, an exemption is not; its
    manifest is its own package's `:check`, a package that declares `kernel_checks`."""
    for obligation in coverage.NEVER_OWED:
        assert coverage._check("k", obligation, {"owed": "later"}, "at") != []
        assert coverage._check("k", obligation, {"exempt": "a stamp kernel"}, "at") == []
    assert coverage._check("k", "runs", {"owed": "one H100 hold"}, "at") == []
    _made_tree(monkeypatch, tmp_path)
    assert coverage._check("k", "manifest", "//csrc/fsla/src/fam:check", "at", "fam") == []
    assert coverage._check("k", "manifest", "//csrc/fsla/src/common:check", "at", "fam") != []
    assert coverage._check("k", "manifest", "//csrc/fsla/src/decode:check", "at", "decode") != []
    assert coverage._check("k", "manifest", "//:static_manifest", "at") != []


def test_a_kernels_stamps_are_its_familys_stamped_arms_declarations(monkeypatch):
    monkeypatch.setattr(coverage, "stamped_families", lambda sources=None: ("decode",))
    assert coverage._check("decode_step_kernel", "stamps", "//:library", "at", "decode") == []
    assert coverage._check("csrc_stamp_kernel", "stamps", "//:library", "at", "common") != []
    assert coverage._check("decode_step_kernel", "stamps", "//:library_distributed", "at", "decode") != []
    #: a kernel of a family that declares a stamped arm is refused when the declaration does not point at the tree's own
    #: library, and so is a pointer at it from a kernel whose family declares none
    monkeypatch.setattr(coverage, "stamped_families", lambda sources=None: ("common",))
    found = coverage.findings()
    assert any("`csrc_stamp_kernel` is a kernel of common, whose declarations declare its stamped arm's stamps" in f
               for f in found)
    monkeypatch.setattr(coverage, "stamped_families", lambda sources=None: ())
    _declared(monkeypatch, "csrc_stamp_kernel", stamps="//:library")
    assert any("`csrc_stamp_kernel`'s stamps point at the tree's own library" in f for f in coverage.findings())


def test_the_stamped_families_are_those_whose_checks_allow_the_clocks_reads_on_a_stamp_level(tmp_path):
    for family, text in (
        ("stamped", 'kernel_checks(kernel = "stamped", allow = [allow("clock_read", 64, "its stamps", '
                    'where = {"stamp": [1]})])\n'),
        ("other_rule", 'kernel_checks(kernel = "other_rule", allow = [allow("expansion_wide_integer", 12, "counts", '
                       'where = {"stamp": [1]})])\n'),
        ("every_arm", 'kernel_checks(kernel = "every_arm", allow = [allow("clock_read", 4, "on no stamp level")])\n'),
        ("other_field", 'kernel_checks(kernel = "other_field", allow = [allow("clock_read", 4, "by depth", '
                        'where = {"levels": [2]})])\n'),
    ):
        (tmp_path / family).mkdir()
        (tmp_path / family / "BUILD.bazel").write_text(text)
    assert coverage.stamped_families(tmp_path) == ("stamped",)


def test_the_stamped_families_kernels_are_the_declarations_stamped_kernels():
    declared = coverage.declarations()
    pointed = {name for name, (entry, _) in declared.items() if entry["stamps"] == coverage.STAMPED_ARMS}
    stamped = coverage.stamped_families()
    assert pointed == {k.name for k in kernels.kernels() if k.family in stamped}


def test_a_time_pointer_is_a_kernels_time_and_a_stored_pointer_its_records_label(monkeypatch, tmp_path):
    _made_tree(monkeypatch, tmp_path)
    assert coverage._check("k", "time", "//csrc/fsla/src/fam:time", "at") == []
    assert coverage._check("k", "time", "//csrc/fsla/src/common:time", "at") != []
    assert coverage._check("k", "time", "//csrc/fsla/src/fam", "at") != []
    assert coverage._check("k", "stored", "@fsla//csrc/fsla/src/fam:time", "at") == []
    assert coverage._check("k", "stored", "//csrc/fsla/src/fam:time", "at") != []


def test_an_owed_obligation_whose_artifact_exists_is_stale_and_a_finding(monkeypatch, tmp_path):
    """A package's `:sanitize` exists: `owed` is refused; a family whose package declares none may owe it."""
    _made_tree(monkeypatch, tmp_path)
    stale = coverage._check("fam_kernel", "sanitizer", {"owed": "later"}, "at", "fam")
    assert stale != [] and "//csrc/fsla/src/fam:sanitize exists" in stale[0]
    assert coverage._check("csrc_stamp_kernel", "sanitizer", {"owed": "later"}, "at", "common") == []
    assert coverage._check("fam_kernel", "sanitizer", "//csrc/fsla/src/fam:sanitize", "at") == []
    assert coverage._check("csrc_stamp_kernel", "sanitizer", "//csrc/fsla/src/common:sanitize", "at") != []
    #: test_fam.py exists
    assert coverage._check("fam_kernel", "unit", {"owed": "later"}, "at", "fam") != []
    assert coverage._check("csrc_stamp_kernel", "unit", {"owed": "later"}, "at", "common") == []


def test_the_unit_integration_layout_and_first_run_pointers_are_of_their_kind():
    here = "tools/lint/tests/test_coverage_gate.py"
    assert coverage._check("k", "unit", here, "at") == []
    assert coverage._check("k", "unit", "tests/oracle/test_oracle_masks.py", "at") != []   # an oracle test is no unit test
    assert coverage._check("k", "unit", "tests/integration/test_layer.py", "at") != []   # an integration test is no unit test
    assert coverage._check("k", "integration", here, "at") != []  # a unit test is no integration test
    assert coverage._check("k", "integration", "tests/integration/test_layer.py", "at") == []
    assert coverage._check("k", "integration", "tests/integration/test_gone.py", "at") != []
    round_trip = ("csrc/fsla/src/common/tests/test_state_page_layout.py::"
                  "test_the_codec_places_each_field_where_the_accessor_says_and_round_trips")
    assert coverage._check("k", "layout", round_trip, "at") == []
    assert coverage._check("k", "layout", here, "at") != []                               # a file, not a round-trip test
    assert coverage._check("k", "first_run", "oracle", "at") == []
    assert coverage._check("k", "first_run", "unit", "at") == []
    assert coverage._check("k", "first_run", "no_such_tier", "at") != []
    assert coverage._check("k", "first_run", "//tests:oracle", "at") != []
    assert coverage._check("k", "first_run", "tests/oracle", "at") != []
    assert coverage._check("k", "layout", {"owed": "no test"}, "at") == []


def _all_corner_arms() -> list[str]:
    """One central carry cell of every corner draw."""
    central = cells.central().cells
    return [next(n for n, c in central.items() if cells.build(c).kind == "carry" and cells.build(c).draw == draw)
            for draw in carry.CORNERS]


def test_a_kernel_oracle_whose_carry_arms_leave_a_corner_out_is_a_finding(monkeypatch, tmp_path):
    arms = _all_corner_arms()
    assert coverage.missing_corners(arms) == []
    assert coverage.missing_corners(arms[1:]) == [carry.CORNERS[0]]
    assert coverage.missing_corners([]) == []  # no carry cell among the arms: no carry corner to draw
    _made_tree(monkeypatch, tmp_path)
    build = tmp_path / coverage.SOURCES / "fam" / "BUILD.bazel"
    call = "kernel_oracle(\n    name = \"oracle\",\n    arms = [{}],\n)\n"
    build.write_text(FAMILY + call.format(", ".join(f'arm("{a}")' for a in arms[1:])))
    found = coverage.corner_findings()
    assert len(found) == 1 and carry.CORNERS[0] in found[0] and "`fam`" in found[0]
    build.write_text(FAMILY + call.format(", ".join(f'arm("{a}")' for a in arms)))
    assert coverage.corner_findings() == []


def test_the_trees_kernel_oracles_draw_every_corner():
    assert coverage.corner_findings() == []


def test_a_family_whose_kernel_is_not_built_and_declares_no_oracle_is_a_named_backlog_line(monkeypatch, tmp_path):
    _made_tree(monkeypatch, tmp_path)
    monkeypatch.setattr(coverage, "unbuilt_kernels", lambda: ["fam"])
    lines = [line for line in coverage.owed() if "(family, kernel not built): oracle" in line]
    assert [line.split(" ")[0] for line in lines] == ["fam"]
    build = tmp_path / coverage.SOURCES / "fam" / "BUILD.bazel"
    build.write_text(FAMILY + 'kernel_oracle(\n    name = "oracle",\n    arms = [],\n)\n')
    assert not [line for line in coverage.owed() if "(family, kernel not built): oracle" in line]
