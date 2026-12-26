# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""List applicable documents using the same devtools checkout as the build."""
import runpy
import sys
from pathlib import Path


def main() -> None:
    if not sys.argv[1:]:
        raise SystemExit("usage: python3 tools/agent_rules.py PATH...")
    root = Path(__file__).resolve().parents[1]
    devtools = runpy.run_path(str(root / "bazel/bazel"))["devtools"](root)
    sys.path.insert(0, str(devtools))
    from fsla_devtools.rules import SHARED, load, tracked

    docs, errors = load(root)
    if errors:
        raise SystemExit("\n".join(errors))
    files = tracked(root)
    paths = set()
    for arg in sys.argv[1:]:
        name = Path(arg).resolve().relative_to(root).as_posix()
        paths.add(name)
        paths.update(p for p in files if name == "." or p.startswith(name + "/"))
    guides = set()
    for doc in docs:
        if any(doc.applies(path) for path in paths):
            print(SHARED.parent / doc.path if doc.shared else doc.path)
            if doc.guide:
                guides.add(str(SHARED.parent / doc.guide) if doc.shared else doc.guide)
    for guide in sorted(guides):
        print(guide)


if __name__ == "__main__":
    main()
