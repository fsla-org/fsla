# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Check the exact wheel pair in a private installation inside the Bazel test sandbox."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import runpy
import subprocess
import sys
import zipfile
from pathlib import Path


def main() -> None:
    source = Path(os.environ["FSLA_WHEEL_INPUTS"])
    if not (source / "build.json").is_file():
        raise ValueError("supply the wheel directory with --repo_env=FSLA_WHEEL_DIR")
    manifest = json.loads((source / "build.json").read_bytes())
    archives = []
    for name, info in manifest["assets"].items():
        wheel = source / name
        assert hashlib.sha256(wheel.read_bytes()).hexdigest() == info["sha256"]
        archives.append(wheel)
    root = Path.cwd().parent / "installed"
    subprocess.run([sys.argv[1], "--no-config", "--offline", "--no-cache", "pip", "install", "--no-index",
                    "--no-deps", "--python", sys.executable, "--target", root, *archives], check=True)
    here = Path(__file__).resolve().parent
    assert (root / "fsla/__init__.py").read_bytes() == Path("fsla/__init__.py").read_bytes()
    os.chdir(root.parent)
    sys.path.insert(0, str(root))
    runtime = {}
    for path in archives:
        with zipfile.ZipFile(path) as wheel:
            for name in wheel.namelist():
                if name.startswith(("fsla/", "fsla_cu13/")):
                    data = (root / name).read_bytes()
                    assert data == wheel.read(name), name
                    runtime[name] = hashlib.sha256(data).hexdigest()
    import torch

    import fsla
    import fsla_cu13

    for package in (fsla, fsla_cu13):
        assert Path(package.__file__).resolve().is_relative_to(root.resolve())
        assert "v" + importlib.metadata.version(package.__name__) == manifest["tag"]
    for name in fsla.__all__:
        getattr(fsla, name)
    print("Checked", manifest["commit"], manifest["tag"], platform.python_version(), torch.__version__)
    print("Installed hashes", json.dumps(runtime, sort_keys=True))
    runpy.run_path(str(here / "cpu_reference.py"), run_name="__main__")
    if sys.argv[2] == "device":
        assert torch.cuda.device_count() == 1 and "B200" in torch.cuda.get_device_name(0)
        print(torch.cuda.get_device_properties(0))
        for script in ("stateful_layer.py", "low_level.py", "train_layer.py"):
            runpy.run_path(str(here / script), run_name="__main__")
            torch.cuda.synchronize()
        for module, filename in (("_C", "_C.abi3.so"), ("_build_config", "_build_config.py")):
            loaded = Path(sys.modules["fsla_cu13." + module].__file__)
            assert loaded.resolve() == (root / "fsla_cu13" / filename).resolve()
    print("Installed pair passed", sys.argv[2])


if __name__ == "__main__":
    main()
