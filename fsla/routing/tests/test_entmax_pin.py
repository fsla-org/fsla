"""The oracle checks the installed entmax version and source digest before importing the solver."""
from __future__ import annotations

import pytest

from tests.oracle import entmax_pin as pin


def test_pin_records_every_field_the_gate_relies_on():
    recorded = pin.load_pin()
    for key in ("name", "upstream", "version", "package_sha256", "file_count"):
        assert recorded.get(key), f"entmax_pin.json is missing `{key}`"
    assert recorded["distribution"] == "PyPI"


def test_installed_entmax_matches_its_pin():
    """The installed reference must match the pin before the oracle can run."""
    recorded = pin.load_pin()
    root = pin.installed_package_root()
    here, count = pin.package_sha256(root)
    assert count == recorded["file_count"], (
        f"installed entmax file count moved: {count} on disk, "
        f"{recorded['file_count']} pinned")
    assert here == recorded["package_sha256"], (
        "the installed entmax package does not match its pin -- gate() would refuse "
        "this install")
    # gate() must therefore not raise, which is the claim these two asserts predict.
    pin.gate()


def test_a_version_drift_is_refused_and_both_versions_are_named(monkeypatch):
    ratified = pin.load_pin()["version"]
    monkeypatch.setattr(pin.metadata, "version", lambda name: "9.9.9")
    with pytest.raises(RuntimeError, match=r"installed entmax==9\.9\.9") as excinfo:
        pin.gate()
    assert ratified in str(excinfo.value), (
        "the refusal names the drifted version but not the ratified one -- a reader "
        "would have to open entmax_pin.json to know what to roll back to")


def test_a_digest_drift_under_the_same_version_is_refused(monkeypatch, tmp_path):
    """The check the version string alone cannot make: same `version`, different
    bytes on disk (an editable or re-published install moved under the pin)."""
    fake_root = tmp_path / "entmax"
    fake_root.mkdir()
    (fake_root / "__init__.py").write_text("# not the ratified entmax\n")
    monkeypatch.setattr(pin, "installed_package_root", lambda: fake_root)
    with pytest.raises(RuntimeError, match="does not match its pinned digest"):
        pin.gate()


def test_a_missing_pin_file_is_not_silently_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(pin, "PIN_PATH", tmp_path / "does_not_exist.json")
    with pytest.raises(FileNotFoundError):
        pin.gate()
