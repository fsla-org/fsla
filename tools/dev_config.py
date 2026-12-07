# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DEV CONFIG (docs/rules/structure/self-contained.md): every value that depends on the machine, read from one directory.

The directory is `~/.config/fsla/`, or the directory `FSLA_DEV_CONFIG` names (a test). It holds one JSON
file a section; every file and every key is declared in `SCHEMA` below with its type, default and meaning, and
anything undeclared is refused, so a typo fails loudly instead of silently taking a default. A missing file or key
takes the declared default. `bazel --machine init` writes the files for this machine, `bazel --machine show`
prints every resolved value with the file it came from.

The reader and every section -- `machine`, `agent`, `front_door` (one file each, in `readers/`), `clock`, `store` and
`workspace` -- are fsla-devtools' (`fsla_devtools.config`), shared with the locks (`fsla_devtools.locks`), the machine's
commands (`fsla_devtools.machine`, run as `bazel --machine ...`) and every repository on the host; this repository declares
none of its own. fsla-devtools is a development dependency, pinned in MODULE.bazel: the graph's environment installs it from
the module's source, and `bazel --machine init` links into each checkout's venv the checkout that checkout's front door runs:
its pin's, under the build cache (`workspace.devtools` overrides it).

A setting is never read from the process environment. The environment variables the tree still uses are listed in
`HANDOFFS`, each a value one of the tree's own processes passes to a child it starts (a build's parameters are the
graph's settings, docs/guides/build-graph.md#compile); `tools/lint/lint_standards.py` refuses a read of any other. Docs:
docs/guides/tools/dev_config.md.
"""
from __future__ import annotations

import hashlib
import os
from functools import cache
from pathlib import Path
from typing import Any

try:
    from fsla_devtools.config import (
        MACHINE,
        POINTER,
        Key,
        directory,  # noqa: F401 -- callers read dev_config.directory()
        read,
    )
    from fsla_devtools.config import reload as reload_machine
except ImportError as missing:
    raise SystemExit(
        "tools/dev_config.py: fsla_devtools is not importable -- run from the checkout's venv "
        "(`bazel run //:dev_env`), or put a fsla-devtools checkout on the path (docs/guides/setup.md)"
    ) from missing

ROOT = Path(__file__).resolve().parents[1]
#: every machine file but the router's, which is its owner's alone to read (fsla-devtools' `config`): this loader, at any pin,
#: never reads a file that holds keys a later commit declares
SCHEMA: dict[str, dict[str, Key]] = {section: keys for section, keys in MACHINE.items() if section != "router"}

#: Environment variables one of the tree's processes sets for a child it starts. Never a setting: the parent resolved
#: the value (from this config or from its own state) and the child must use exactly that value.
HANDOFFS = {
    POINTER: "which config directory a child reads (set by a check of the commit from the checkout's "
    "`.bazel/dev-config`, the front door's link; by a test tier to the machine's or its platform's backend's "
    "config, an input; or by a test; never by a setting)",
    "FSLA_SCRATCH": "the agent harness's campaign directory (.claude/settings.json), outside the repository",
    "FSLA_CUDA_HOME": "the graph's copy of the pinned CUDA toolkit, which a test tier hands its tests (fsla-devtools' "
                      "pytest_tier)",
    "FSLA_DEVTOOLS": "the root of fsla-devtools' module in a test tier's runfiles, whose `pins/` a test reads (the tier's "
                     "`repos`)",
    "PATH": "the search path bazelisk hands what it runs, the front door's directory first (`check` finds the user's "
    "`bazel` past it)",
    "FSLA_HOST_TOOLCHAIN": "the pinned C++ toolchain's root (@host_toolchain), whose `c++filt` a tool that demangles runs "
    "(tools/kernels.py's `demangle`), which the graph hands it (a check's or a tier's `repos`: the CPU tier)",
    "TEST_SRCDIR": "the runfiles' root Bazel's test runner hands a test: where a tier's test, which runs a copy of the tree, "
    "finds the pinned warpline's package and facts (`$TEST_SRCDIR/warpline+`: hardware/registry.py, "
    "tests/unit/test_sass_gate.py)",
    "TEST_UNDECLARED_OUTPUTS_DIR": "the directory Bazel's test runner hands a test for the files it keeps "
    "(`bazel-testlogs/<target>/test.outputs`): a relative `--oracle-margins` file lands there "
    "(tests/conftest.py)",
    "FSLA_DATA": "the pinned data's root (@fsla_data, MODULE.bazel's `environment.data`), which the graph hands what reads "
    "a stored record (a check's or a tier's `repos`; measure/data.py)",
}


@cache
def load() -> dict[str, dict[str, tuple[Any, str]]]:
    """Every section's every key as (value, source): the file it was read from, or "default"."""
    return read(SCHEMA, owns_directory=True)


def reload() -> None:
    """Forget what was read, here and in the locks' reader: the next read takes the directory `FSLA_DEV_CONFIG` names."""
    load.cache_clear()
    reload_machine()


def get(dotted: str) -> Any:
    section, name = dotted.split(".", 1)
    return load()[section][name][0]


@cache
def _graph_toolkit() -> str:
    """The graph's own copy of the pinned toolkit (`@cuda_tools`, fsla-devtools' pins/cuda_toolkit_pin.json): the graph fetches
    its repository and says where its nvcc is (`bazel query --output=location`)."""
    import shutil
    import subprocess

    bazel = shutil.which("bazel")
    if bazel is None:
        raise SystemExit("`bazel` is not on PATH: the toolkit is the graph's (@cuda_tools), which bazel fetches")
    found = subprocess.run([bazel, "query", "--output=location", "@cuda_tools//:bin/nvcc"], cwd=ROOT, capture_output=True,
                           text=True)
    if found.returncode != 0 or not found.stdout.strip():
        raise SystemExit(f"the graph's toolkit (@cuda_tools) is not there:\n{found.stderr}")
    nvcc = Path(found.stdout.split(":", 1)[0])
    return str(nvcc.parents[1])


def cuda_home() -> str:
    """The toolkit every compile, disassembly and assembler check outside the graph's own rules uses: the graph's
    (`@cuda_tools`, pinned by fsla-devtools' pins/cuda_toolkit_pin.json) -- handed in as `FSLA_CUDA_HOME` by a test tier, else
    read from the graph's repository."""
    if os.environ.get("FSLA_CUDA_HOME"):
        return os.environ["FSLA_CUDA_HOME"]
    return _graph_toolkit()


def host_toolchain() -> str | None:
    """The pinned C++ toolchain's root (`@host_toolchain`), whose `c++filt` demangles: what the graph hands a tool that
    demangles (`FSLA_HOST_TOOLCHAIN`); None outside the graph's targets."""
    return os.environ.get("FSLA_HOST_TOOLCHAIN")


def scratch(name: str) -> Path:
    """A tool's scratch directory, this checkout's own: `machine.scratch` / a short digest of the checkout's root path /
    `name`, so two checkouts on one machine never write the same intermediate (docs/guides/tools/dev_config.md)."""
    path = Path(get("machine.scratch")) / hashlib.sha256(str(ROOT).encode()).hexdigest()[:12] / name
    path.mkdir(parents=True, exist_ok=True)
    return path
