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


def test_a_floor_pointer_is_a_kernels_floor_next_to_it():
    assert coverage.measured("//csrc/fsla/src/carry_plan:floor", "floor")  # the planning launch's (kernel_floor)
    assert not coverage.measured("//csrc/fsla/src/carry_plan:bound", "floor")
    assert not coverage.measured("//csrc/fsla/src/common:floor", "floor")    # a package that declares no measurements
    assert not coverage.measured("//measure/floors:carry_plan_floor", "floor")
    assert coverage._check("k", "floor", "//csrc/fsla/src/carry_plan:floor", "at") == []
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
    _declared(monkeypatch, "sm_clock_kernel", phases={"owed": "a ledger not yet read"})
    assert not any("owes" in f for f in coverage.findings())
    assert any("phases" in line for line in coverage.owed())


def test_the_check_and_the_stamps_are_never_owed():
    """A kernel lands with its `:check` and its stamps: an `owed` entry of either is a finding, an exemption is not; its
    manifest is its own package's `:check`, a package that declares `kernel_checks`."""
    for obligation in coverage.NEVER_OWED:
        assert coverage._check("k", obligation, {"owed": "later"}, "at") != []
        assert coverage._check("k", obligation, {"exempt": "a stamp kernel"}, "at") == []
    assert coverage._check("k", "runs", {"owed": "one H100 hold"}, "at") == []
    assert coverage._check("k", "manifest", "//csrc/fsla/src/carry_plan:check", "at", "carry_plan") == []
    assert coverage._check("k", "manifest", "//csrc/fsla/src/common:check", "at", "carry_plan") != []
    assert coverage._check("k", "manifest", "//csrc/fsla/src/decode:check", "at", "decode") != []
    assert coverage._check("k", "manifest", "//:static_manifest", "at") != []


def test_a_kernels_stamps_are_its_familys_stamped_arms_declarations(monkeypatch):
    monkeypatch.setattr(coverage, "stamped_families", lambda sources=None: ("decode",))
    assert coverage._check("decode_step_kernel", "stamps", "//:library", "at", "decode") == []
    assert coverage._check("sm_clock_kernel", "stamps", "//:library", "at", "common") != []
    assert coverage._check("decode_step_kernel", "stamps", "//:library_distributed", "at", "decode") != []
    #: a kernel of a family that declares a stamped arm is refused when the declaration does not point at the tree's own
    #: library, and so is a pointer at it from a kernel whose family declares none
    monkeypatch.setattr(coverage, "stamped_families", lambda sources=None: ("common",))
    found = coverage.findings()
    assert any("`sm_clock_kernel` is a kernel of common, whose declarations declare its stamped arm's stamps" in f
               for f in found)
    monkeypatch.setattr(coverage, "stamped_families", lambda sources=None: ())
    _declared(monkeypatch, "sm_clock_kernel", stamps="//:library")
    assert any("`sm_clock_kernel`'s stamps point at the tree's own library" in f for f in coverage.findings())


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


def test_a_time_pointer_is_a_kernels_time_and_a_stored_pointer_its_records_label():
    assert coverage._check("k", "time", "//csrc/fsla/src/carry_plan:time", "at") == []
    assert coverage._check("k", "time", "//csrc/fsla/src/common:time", "at") != []
    assert coverage._check("k", "time", "//csrc/fsla/src/carry_plan", "at") != []
    assert coverage._check("k", "stored", "@fsla//csrc/fsla/src/carry_plan:time", "at") == []
    assert coverage._check("k", "stored", "//csrc/fsla/src/carry_plan:time", "at") != []


def test_an_owed_obligation_whose_artifact_exists_is_stale_and_a_finding():
    """The planning launch's `:sanitize` exists: `owed` is refused; a family whose package declares none may owe it."""
    stale = coverage._check("carry_plan_kernel", "sanitizer", {"owed": "later"}, "at", "carry_plan")
    assert stale != [] and "//csrc/fsla/src/carry_plan:sanitize exists" in stale[0]
    assert coverage._check("sm_clock_kernel", "sanitizer", {"owed": "later"}, "at", "common") == []
    assert coverage._check("carry_plan_kernel", "sanitizer", "//csrc/fsla/src/carry_plan:sanitize", "at") == []
    assert coverage._check("sm_clock_kernel", "sanitizer", "//csrc/fsla/src/common:sanitize", "at") != []
    #: test_carry_plan.py exists
    assert coverage._check("carry_plan_kernel", "unit", {"owed": "later"}, "at", "carry_plan") != []
    assert coverage._check("sm_clock_kernel", "unit", {"owed": "later"}, "at", "common") == []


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


def test_an_oracle_test_over_a_hand_list_is_a_finding_and_the_corners_derivation_is_not():
    here = "tools/lint/tests/test_coverage_gate.py"
    assert coverage.takes_corners("csrc/fsla/src/carry_plan/tests/test_carry_plan.py", "prefill")
    assert not coverage.takes_corners("csrc/fsla/src/carry_plan/tests/test_carry_plan.py", "decode")  # another op's corners
    assert not coverage.takes_corners(here, "prefill")  # a module that names the derivation is not one that imports it
    assert not coverage.takes_corners("tests/integration/no_such_file.py", "prefill")
    declared = coverage.declarations()
    entry, at = declared["carry_plan_kernel"]
    assert coverage.findings() == []
    bad = {**declared, "carry_plan_kernel": ({**entry, "oracle": here}, at)}
    assert any("`carry_plan_kernel`'s oracle test" in f and "corners' derivation" in f
               for f in _findings_over(bad))


def _findings_over(declared):
    import pytest

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(coverage, "declarations", lambda: declared)
        return coverage.findings()


def test_a_family_whose_kernel_is_not_built_is_a_named_backlog_line_of_its_oracle_over_the_corners():
    lines = [line for line in coverage.owed() if "(family, kernel not built): oracle" in line]
    families = sorted(line.split(" ")[0] for line in lines)
    built = {k.family for k in kernels.kernels()}
    assert families == sorted(p.parent.name for p in (ROOT / coverage.SOURCES).glob("*/arms.bzl")
                              if p.parent.name not in built)
    assert all("corner_cells(" in line for line in lines) and lines
