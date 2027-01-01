"""Build and verify the FSLA core and CUDA plugin wheels. See docs/guides/tools/wheels.md."""
from __future__ import annotations

import argparse
import ast
import base64
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_record  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOOLCHAIN = "cu13"
PLUGIN = f"fsla_{TOOLCHAIN}"
PLUGIN_TAG = "cp310-abi3-linux_x86_64"  #: the limited API torch builds against (3.10), and the host's platform
EPOCH = (1980, 1, 1, 0, 0, 0)  #: every member's timestamp, so one commit's wheels are the same bytes
RUNTIME = ("fsla", "fsla/execution", "fsla/operands", "fsla/ops", "fsla/oracle", "fsla/routing")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def clean_commit() -> str:
    dirty = _git("status", "--porcelain")
    if dirty.strip():
        raise SystemExit(f"refusing: a wheel is a commit, and this tree has changes:\n{dirty}")
    return _git("rev-parse", "HEAD").strip()


def _record(data: bytes) -> dict:
    for node in ast.parse(data).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "BUILD_CONFIG" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("missing BUILD_CONFIG")


def _verify(record: dict, version: str) -> None:
    """The record is this version's build under this toolchain, and no iteration build (an arm or architecture set other
    than the declared one is never a wheel) and the distributed library (the tree's own carries the internal descriptors'
    arms)."""
    wrong = {"version": (record["version"], version), "toolchain": (record["toolchain"], TOOLCHAIN),
             "iteration": (record["iteration"], False), "distributed": (record["distributed"], True)}
    wrong = {k: v for k, v in wrong.items() if v[0] != v[1]}
    if wrong:
        raise SystemExit(f"refusing: the build's record is not a shippable {TOOLCHAIN} build of fsla {version} "
                         f"(field: recorded, required): {wrong}")


def _package(name: str) -> dict[str, bytes]:
    """Only direct Python modules in declared runtime packages ship."""
    dirs = RUNTIME if name == "fsla" else (PLUGIN,)
    return {path: (ROOT / path).read_bytes() for path in _git("ls-files", "--", name).splitlines()
            if Path(path).parent.as_posix() in dirs and path.endswith(".py") and not Path(path).name.startswith("test_")}


def _wheel_file(members: dict[str, bytes], dist_info: str, out: Path) -> Path:
    """`members` plus a RECORD, stored in name order with fixed timestamps."""
    rows = [[name, "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode(),
             str(len(data))] for name, data in sorted(members.items())]
    table = io.StringIO()
    csv.writer(table, lineterminator="\n").writerows([*rows, [f"{dist_info}/RECORD", "", ""]])
    members = {**members, f"{dist_info}/RECORD": table.getvalue().encode()}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as whl:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, EPOCH)
            info.external_attr = (0o755 if name.endswith(".so") else 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            whl.writestr(info, members[name])
    return out


def _wheel_meta(tag: str, purelib: bool) -> bytes:
    return (f"Wheel-Version: 1.0\nGenerator: fsla tools/wheels.py\nRoot-Is-Purelib: {str(purelib).lower()}\n"
            f"Tag: {tag}\n").encode()


def _description(project: dict, version: str) -> str:
    """Relative README destinations need a base when read from wheel metadata."""
    base = f"{project['urls']['Repository']}/blob/v{version}/"
    return re.sub(r"(\]\()(?![a-zA-Z]+:|/|#)(?:\./)?", lambda m: m[1] + base, (ROOT / project["readme"]).read_text())


def metadata(project: dict, version: str) -> tuple[str, list[str]]:
    """`fsla`'s METADATA from `[project]` (core metadata 2.4, as setuptools writes it: the licence's text folded under
    `License`, the README its body), with its one extra, `cu13`, pinned to this version; and the licence files it
    names."""
    licences = [project["license"]["file"], "NOTICE"]
    extras = {TOOLCHAIN: [f"{PLUGIN.replace('_', '-')}=={version}"]}
    licence = (ROOT / project["license"]["file"]).read_text().replace("\n", "\n" + " " * 8)
    lines = ["Metadata-Version: 2.4", f"Name: {project['name']}", f"Version: {version}",
             f"Summary: {project['description']}", *(f"Author: {a['name']}" for a in project["authors"]),
             f"License: {licence}", f"Keywords: {','.join(project['keywords'])}",
             *(f"Classifier: {c}" for c in project["classifiers"]), f"Requires-Python: {project['requires-python']}",
             "Description-Content-Type: text/markdown", *(f"License-File: {name}" for name in licences),
             *(f"Project-URL: {k}, {v}" for k, v in project["urls"].items()),
             *(f"Requires-Dist: {d}" for d in project["dependencies"])]
    for extra, requirements in extras.items():
        lines += [f"Provides-Extra: {extra}", *(f'Requires-Dist: {r}; extra == "{extra}"' for r in requirements)]
    lines += ["", _description(project, version)]
    return "\n".join(lines), licences


def build(library: Path, record_path: Path, out: Path, version: str) -> list[Path]:
    """`fsla` takes the `fsla` package and the project's metadata; `fsla-cu13` takes the plugin package, the graph's
    library and record, and metadata of its own."""
    record = _record(record_path.read_bytes())
    _verify(record, version)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    text, licence_files = metadata(project, version)

    info = f"fsla-{version}.dist-info"
    core = _package("fsla")
    core.update({f"{info}/licenses/{name}": (ROOT / name).read_bytes() for name in licence_files})
    core[f"{info}/METADATA"] = text.encode()
    core[f"{info}/WHEEL"] = _wheel_meta("py3-none-any", purelib=True)
    core[f"{info}/top_level.txt"] = b"fsla\n"

    plugin_info = f"{PLUGIN}-{version}.dist-info"
    plugin = _package(PLUGIN)
    plugin[f"{PLUGIN}/_C.abi3.so"] = library.read_bytes()
    plugin[f"{PLUGIN}/_build_config.py"] = record_path.read_bytes()
    plugin.update({f"{plugin_info}/licenses/{name}": (ROOT / name).read_bytes() for name in licence_files})
    #: the core's single-line fields that describe the plugin as well, in the core's order; `License` is not one (it
    #: holds the licence's whole text), the License-File entries name the same files
    lines = text.split("\n\n", 1)[0].splitlines()
    header = [line for line in lines if line.split(":", 1)[0] in ("Author", "Author-email", "License-File", "Classifier",
                                                                   "Requires-Python", "Project-URL")]
    torch = next(line for line in lines if re.match(r"Requires-Dist: torch\b", line))
    plugin[f"{plugin_info}/METADATA"] = "\n".join([
        "Metadata-Version: 2.4", f"Name: fsla-{TOOLCHAIN}", f"Version: {version}",
        f"Summary: FSLA kernels for {TOOLCHAIN}", *header, f"Requires-Dist: fsla=={version}", torch, ""]).encode()
    plugin[f"{plugin_info}/WHEEL"] = _wheel_meta(PLUGIN_TAG, purelib=False)
    plugin[f"{plugin_info}/top_level.txt"] = f"{PLUGIN}\n".encode()

    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"refusing to mix release artifacts in non-empty {out}")
    return [_wheel_file(core, info, out / f"fsla-{version}-py3-none-any.whl"),
            _wheel_file(plugin, plugin_info, out / f"{PLUGIN}-{version}-{PLUGIN_TAG}.whl")]


def _inspect(path: Path, name: str, version: str) -> dict:
    """Check the archived bytes against the inventory, metadata, and RECORD."""
    info = f"{name}-{version}.dist-info"
    record = f"{info}/RECORD"
    with zipfile.ZipFile(path) as whl:
        contents = {item: whl.read(item) for item in whl.namelist()}
        if len(contents) != len(whl.namelist()):
            raise ValueError(f"duplicate member in {path}")
    expected = _package(name)
    for license_file in ("LICENSE", "NOTICE"):
        expected[f"{info}/licenses/{license_file}"] = (ROOT / license_file).read_bytes()
    details = {}
    if name == PLUGIN:
        config = contents[f"{PLUGIN}/_build_config.py"]
        build_config = _record(config)
        _verify(build_config, version)
        binary = contents[f"{PLUGIN}/_C.abi3.so"]
        expected.update({f"{PLUGIN}/_build_config.py": config, f"{PLUGIN}/_C.abi3.so": binary})
        details = {"build": build_config, "binary_sha256": hashlib.sha256(binary).hexdigest()}
    for leaf in ("METADATA", "WHEEL", "top_level.txt", "RECORD"):
        expected[f"{info}/{leaf}"] = contents[f"{info}/{leaf}"]
    if contents != expected:
        raise ValueError(f"wrong package contents in {path}")
    meta = BytesParser().parsebytes(contents[f"{info}/METADATA"])
    requirement = f"fsla=={version}" if name == PLUGIN else f'fsla-cu13=={version}; extra == "cu13"'
    if (meta["Name"] != name.replace("_", "-") or meta["Version"] != version or not meta["Project-URL"]
            or requirement not in meta.get_all("Requires-Dist", [])):
        raise ValueError(f"incorrect package metadata in {path}")
    rows = list(csv.reader(io.StringIO(contents[record].decode())))
    if len(rows) != len(contents) or {r[0] for r in rows} != contents.keys():
        raise ValueError(f"incomplete RECORD in {path}")
    for member, digest, size in rows:
        data = contents[member]
        actual = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        if (digest, size) != (("", "") if member == record else (f"sha256={actual}", str(len(data)))):
            raise ValueError(f"incorrect RECORD in {path} for {member}")
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "members": len(contents), **details}


def _inventory(wheels: list[Path], sha: str, version: str) -> tuple[dict, str]:
    assets = {path.name: _inspect(path, name, version) for path, name in zip(wheels, ("fsla", PLUGIN), strict=True)}
    checksums = "".join(f"{entry['sha256']}  {name}\n" for name, entry in assets.items())
    return {"commit": sha, "tag": f"v{version}", "assets": assets}, checksums


def _requirements(manifest: dict, base: str) -> str:
    return "".join(f"{base}/{name}#sha256={info['sha256']}\n" for name, info in sorted(manifest["assets"].items()))


def _release_files(manifest: dict, checksums: str) -> dict[str, str]:
    base = f"https://github.com/fsla-org/fsla/releases/download/{manifest['tag']}"
    files = {"build.json": json.dumps(manifest, indent=2, sort_keys=True) + "\n",
             "b200.txt": _requirements(manifest, base)}
    checksums += "".join(f"{hashlib.sha256(text.encode()).hexdigest()}  {name}\n" for name, text in files.items())
    return {**files, "SHA256SUMS": checksums}


def _manifest(wheels: list[Path], sha: str, version: str, library: Path) -> None:
    manifest, checksums = _inventory(wheels, sha, version)
    if manifest["assets"][wheels[1].name]["binary_sha256"] != hashlib.sha256(library.read_bytes()).hexdigest():
        raise ValueError("packaged library differs from the distributed build")
    out = wheels[0].parent
    for name, text in _release_files(manifest, checksums).items():
        (out / name).write_text(text)


def _check_manifest(wheels: list[Path], sha: str, version: str) -> None:
    out = wheels[0].parent
    manifest, checksums = _inventory(wheels, sha, version)
    expected = _release_files(manifest, checksums)
    validation = out / "validation.json"
    if validation.exists():
        expected["SHA256SUMS"] += f"{hashlib.sha256(validation.read_bytes()).hexdigest()}  validation.json\n"
    if any((out / name).read_bytes() != text.encode() for name, text in expected.items()):
        raise ValueError("release inventory does not match the checkout and both wheels")


_PROBE = """
import hashlib
import zipfile
import importlib.metadata as md
import importlib.util
import platform
import sys
from pathlib import Path

import fsla
import torch
from fsla.ops import _ext

assert Path(fsla.__file__).is_relative_to(sys.prefix)
site = Path(fsla.__file__).parent.parent
for archive in sys.argv[4:]:
    with zipfile.ZipFile(archive) as wheel:
        for member in wheel.namelist():
            if member.startswith(("fsla/", "fsla_cu13/")):
                installed = site / member
                assert installed.read_bytes() == wheel.read(member), member
                if member.endswith((".so", "_build_config.py")):
                    print("Verified", member, hashlib.sha256(installed.read_bytes()).hexdigest())
assert md.version("fsla") == fsla.__version__
for public in fsla.__all__:
    getattr(fsla, public)
print(platform.python_version(), platform.libc_ver(), torch.__version__, fsla.__file__)
if sys.argv[2]:
    assert torch.__version__ == sys.argv[2]
    assert Path(torch.__file__).is_relative_to(sys.prefix)
if sys.argv[1] == "core":
    assert importlib.util.find_spec("fsla_cu13") is None
    try:
        _ext.extension()
    except ImportError as error:
        assert "no `fsla_cu13` binary plugin is installed" in str(error)
        assert f"/releases/tag/v{fsla.__version__}" in str(error)
        print("Core-only refusal passed")
    else:
        raise AssertionError("unexpected kernel plugin")
else:
    import fsla_cu13
    assert Path(fsla_cu13.__file__).is_relative_to(sys.prefix)
    assert md.version("fsla-cu13") == fsla.__version__
    try:
        print("Plugin loaded", _ext.extension().fsla_call_facts("decode"))
        for name in ("_C", "_build_config"):
            loaded = Path(sys.modules["fsla_cu13." + name].__file__)
            assert loaded.resolve() == (site / "fsla_cu13" / loaded.name).resolve()
    except ImportError as error:
        if sys.argv[3] != "driver-optional" or "libcuda.so.1: cannot open shared object file" not in str(error):
            raise
        print("SKIPPED plugin load because the NVIDIA driver is absent")
"""


def verify(wheels: Path) -> tuple[Path, Path]:
    """Verify the wheel inventory against the clean checkout and return the exact archives."""
    wheels = wheels.resolve()
    (core,) = wheels.glob("fsla-*-py3-none-any.whl")
    (plugin,) = wheels.glob(f"{PLUGIN}-*.whl")
    version = build_record.version(ROOT / "fsla" / "__init__.py")
    _check_manifest([core, plugin], clean_commit(), version)
    return core, plugin


def check(wheels: Path, uv: Path, python: str | None, torch: str | None, driver_optional: bool) -> int:
    """Probe the pair over the graph's torch or resolve dependencies in an isolated environment."""
    wheels = wheels.resolve()
    core, plugin = verify(wheels)
    with tempfile.TemporaryDirectory() as tmp:
        venv = Path(tmp) / "venv"
        py = str(venv / "bin" / "python")
        env = {"HOME": tmp, "TMPDIR": tmp, "PATH": os.environ["PATH"], "PIP_CONFIG_FILE": os.devnull,
               "PIP_DISABLE_PIP_VERSION_CHECK": "1", "CUDA_VISIBLE_DEVICES": ""}
        subprocess.run([str(uv), "venv", "--python", python or sys.executable, "--seed", str(venv)], check=True)
        opts = dict(cwd=tmp, env=env, check=True)
        cpu_only = bool(torch and torch.endswith("+cpu"))
        if torch:
            index = "cpu" if cpu_only else "cu130"
            subprocess.run([py, "-I", "-m", "pip", "install", "--no-cache-dir", "--index-url",
                            f"https://download.pytorch.org/whl/{index}", f"torch=={torch}"], **opts)
            local = Path(tmp) / "b200.txt"
            local.write_text(_requirements(json.loads((wheels / "build.json").read_text()), wheels.as_uri()))
            files = [str(core)] if cpu_only else ["-r", str(local)]
            subprocess.run([py, "-I", "-m", "pip", "install", *files], **opts)
            subprocess.run([py, "-I", "-m", "pip", "check"], **opts)
            subprocess.run([py, "-I", "-m", "pip", "list", "--format=freeze"], **opts)
        else:
            import torch as builder_torch

            site = subprocess.check_output([py, "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                                           text=True, cwd=tmp).strip()
            (Path(site) / "zz_torch.pth").write_text(f"{Path(builder_torch.__file__).parents[1]}\n")
            subprocess.run([py, "-I", "-m", "pip", "install", "--no-deps", "-q", str(core)], **opts)
            subprocess.run([py, "-I", "-c", _PROBE, "core", ""], **opts)
            subprocess.run([py, "-I", "-m", "pip", "install", "--no-deps", "-q", str(plugin)], **opts)
        mode = "driver-optional" if driver_optional else "driver-required"
        archives = [str(core)] if cpu_only else [str(core), str(plugin)]
        subprocess.run([py, "-I", "-c", _PROBE, "core" if cpu_only else "pair", torch or "", mode, *archives], **opts)
        guide = (ROOT / "docs/guides/configuration.md").read_text()
        example = guide.split("```python\n", 1)[1].split("```", 1)[0]
        subprocess.run([py, "-I", "-c", example], **opts)
        script = Path(tmp) / "cpu_reference.py"
        script.write_bytes((ROOT / "tests/integration/cpu_reference.py").read_bytes())
        subprocess.run([py, "-I", str(script)], **opts)
        print("Verified build", clean_commit(), hashlib.sha256((wheels / "build.json").read_bytes()).hexdigest())
    print("wheels check OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--check", type=Path, metavar="DIR", help="check the wheels in DIR instead of building")
    ap.add_argument("--python", help="Python version to qualify together with --torch")
    ap.add_argument("--torch", help="resolve dependencies with this exact torch build in a new environment")
    ap.add_argument("--driver-optional", action="store_true", help="allow an absent libcuda.so.1 on a CPU runner")
    ap.add_argument("--uv", type=Path, help="the graph's pinned uv, which `--check` makes its scratch venv with")
    ap.add_argument("--library", type=Path, help="the graph's library (`bazel run //:wheels` passes it)")
    ap.add_argument("--record", type=Path, help="the graph's build record")
    a = ap.parse_args()
    if bool(a.python) != bool(a.torch) or (a.torch and not a.check):
        ap.error("--python and --torch require each other and --check")
    if a.check:
        if not a.uv:
            raise SystemExit("--check makes its venv with the graph's pinned uv: `bazel run //tools:wheels -- --check DIR`")
        return check(a.check, a.uv, a.python, a.torch, a.driver_optional)
    if not (a.library and a.record):
        raise SystemExit("the wheels package the graph's build: `bazel run //:wheels`")
    sha = clean_commit()
    version = build_record.version(ROOT / "fsla" / "__init__.py")
    if f'version: "{version}"' not in (ROOT / "CITATION.cff").read_text().splitlines():
        raise ValueError("the software citation and package versions differ")
    wheels = build(a.library, a.record, a.out, version)
    _manifest(wheels, sha, version, a.library)
    for wheel in wheels:
        print(f"{wheel}  ({wheel.stat().st_size / 1e6:.1f} MB)  commit {sha[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
