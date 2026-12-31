"""Exercise the release artifacts with a small stand-in for the distributed library."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import release  # noqa: E402
import wheels  # noqa: E402


def test_matched_wheels(tmp_path, monkeypatch):
    project = (wheels.ROOT / "pyproject.toml").read_bytes()
    monkeypatch.setattr(wheels, "ROOT", tmp_path)
    (tmp_path / "pyproject.toml").write_bytes(project)
    (tmp_path / "README.md").write_text("[Guide](docs/README.md)")
    for name in ("LICENSE", "NOTICE", "fsla/__init__.py", "fsla/oracle/naive.py", "fsla/tests/test_op.py",
                 "fsla/BUILD.bazel", "fsla_cu13/__init__.py", "fsla_cu13/BUILD.bazel"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(name)

    def tracked(*args):
        return "\n".join(str(p.relative_to(tmp_path)) for p in (tmp_path / args[-1]).rglob("*") if p.is_file())

    monkeypatch.setattr(wheels, "_git", tracked)
    library = tmp_path / "library.so"
    library.write_bytes(b"distributed")
    config = tmp_path / "config.py"
    version = "1.2.3"
    record = dict(version=version, toolchain="cu13", iteration=False, distributed=True)
    config.write_text(wheels.build_record.render(record))
    first, second = tmp_path / "first", tmp_path / "second"
    for out in (first, second):
        pair = wheels.build(library, config, out, version)
        wheels._manifest(pair, "abc", version, library)
    assert {p.name: p.read_bytes() for p in first.iterdir()} == {p.name: p.read_bytes() for p in second.iterdir()}
    assert json.loads((first / "build.json").read_text())["commit"] == "abc"
    req = second / "b200.txt"
    urls = [f"https://github.com/fsla-org/fsla/releases/download/v{version}/{w.name}"
            f"#sha256={hashlib.sha256(w.read_bytes()).hexdigest()}" for w in pair]
    assert req.read_text().splitlines() == urls
    for line in (second / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((second / name).read_bytes()).hexdigest() == digest
    req.write_text("wrong")
    with pytest.raises(ValueError, match="inventory"):
        wheels._check_manifest(pair, "abc", version)
    req.write_bytes((first / "b200.txt").read_bytes())
    with zipfile.ZipFile(pair[0]) as core:
        assert sorted(p for p in core.namelist() if p.startswith("fsla/")) == ["fsla/__init__.py", "fsla/oracle/naive.py"]
        assert b"/blob/v1.2.3/docs/README.md" in core.read("fsla-1.2.3.dist-info/METADATA")
    with zipfile.ZipFile(pair[1]) as plugin:
        assert plugin.read("fsla_cu13/_C.abi3.so") == library.read_bytes()
        assert all(not p.endswith(".bazel") for p in plugin.namelist())
    with pytest.raises(SystemExit, match="version"):
        wheels.build(library, config, tmp_path / "wrong", "1.2.4")
    wheels._check_manifest(pair, "abc", version)
    with pytest.raises(ValueError, match="inventory"):
        wheels._check_manifest(pair, "another", version)
    library.write_bytes(b"different")
    with pytest.raises(ValueError, match="differs"):
        wheels._manifest(pair, "abc", version, library)
    replacement = wheels.build(library, config, tmp_path / "other", version)
    pair[1].write_bytes(replacement[1].read_bytes())
    with pytest.raises(ValueError, match="inventory"):
        wheels._check_manifest(pair, "abc", version)
    with zipfile.ZipFile(pair[0]) as original, zipfile.ZipFile(tmp_path / "changed.whl", "w") as changed:
        for name in original.namelist():
            changed.writestr(name, original.read(name) + (b"x" if name.endswith("/WHEEL") else b""))
    with pytest.raises(ValueError, match="incorrect RECORD"):
        wheels._inspect(tmp_path / "changed.whl", "fsla", version)


def test_release_runs_one_device_action_with_parallel_verdicts(tmp_path, monkeypatch):
    query = b"""<query>
        <rule name="//kernel:a"><label name="batch" value="//kernel:first"/></rule>
        <rule name="//kernel:b"><label name="batch" value="//kernel:second"/></rule>
        <rule name="//kernel:c"><label name="batch" value="//kernel:first"/></rule>
        <rule name="//kernel:sanitize"><label name="venv" value="//env:venv"/></rule>
    </query>"""
    monkeypatch.setattr(release.subprocess, "run", lambda *args, **kwargs: release.subprocess.CompletedProcess(
        args, 0, stdout=query))
    monkeypatch.setattr(wheels, "verify", lambda path: None)
    calls, checked = [], []
    monkeypatch.setattr(release, "bazel", lambda *args: calls.append(args))
    monkeypatch.setattr(release, "check_results", lambda path, labels: checked.append(labels))
    release.device(tmp_path)
    assert checked == [["//kernel:a", "//kernel:c"], ["//kernel:sanitize"], ["//kernel:b"]]
    for args, labels in zip(calls, checked, strict=True):
        assert f"--jobs={len(labels)}" in args
        assert list(args[-len(labels):]) == labels


def test_every_selected_release_test_must_pass(tmp_path):
    events = tmp_path / "events.jsonl"

    def result(target, status):
        return json.dumps({"id": {"testSummary": {"label": target}}, "testSummary": {"overallStatus": status}}) + "\n"

    selected = ["//a:test", "//b:test"]
    events.write_text(result(selected[0], "PASSED"))
    with pytest.raises(ValueError, match="coverage"):
        release.check_results(events, selected)
    for status in ("FAILED", "INCOMPLETE", "FLAKY"):
        events.write_text(result(selected[0], "PASSED") + result(selected[1], status))
        with pytest.raises(ValueError, match="did not pass"):
            release.check_results(events, selected)
    events.write_text("".join(result(t, "PASSED") for t in reversed(selected)))
    release.check_results(events, selected)
