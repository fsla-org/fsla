#!/usr/bin/env python3
"""The no-bypass action hook (a commit never skips the hooks): fsla_devtools.hooks.no_verify, from the pinned devtools."""
import importlib.util
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
loader = SourceFileLoader("front_door_stub", str(ROOT / "bazel" / "bazel"))
stub = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
loader.exec_module(stub)
sys.path.insert(0, str(stub.devtools(ROOT)))
from fsla_devtools.hooks import no_verify  # noqa: E402

sys.exit(no_verify.main(ROOT))
