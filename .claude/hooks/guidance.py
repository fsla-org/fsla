#!/usr/bin/env python3
"""The guidance action hook (kernel-edit notes, ownership at a new tool): fsla_devtools.hooks.guidance."""
import importlib.util
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
loader = SourceFileLoader("front_door_stub", str(ROOT / "bazel" / "bazel"))
stub = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
loader.exec_module(stub)
sys.path.insert(0, str(stub.devtools(ROOT)))
from fsla_devtools.hooks import guidance  # noqa: E402

sys.exit(guidance.main(ROOT, "bazel/checker_guidance.json"))
