"""The diff sides' bundle carries every module the sides import, reference first: a side runs in a checkout that holds the
bundle's files alone (`//measure:side_code`), so a module the sides import and the bundle omits fails there and not here.

The test reads only what the bundle's files are: it follows the imports of `tests/oracle/sides.py` -- the lazy ones inside
its functions too -- through the repository's own modules, and every one must be a file of the data."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SIDES = "tests/oracle/sides.py"

#: the repository's top-level packages the sides can import; `fsla` and the extension are the bundle's library, its own target
REPO = ("tests", "csrc", "measure")


def _imports(path: Path) -> list[tuple[str, tuple[str, ...]]]:
    """Each repository import of the file, as the module and the names taken from it."""
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found += [(alias.name, ()) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            found.append((node.module, tuple(alias.name for alias in node.names)))
    return [(module, names) for module, names in found if module.split(".")[0] in REPO]


def _module_file(module: str) -> Path | None:
    """The file a module is, or its package's `__init__.py`; `None` for a namespace directory or no module."""
    base = ROOT / module.replace(".", "/")
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def test_the_sides_import_only_what_the_bundle_carries():
    """Every module of the sides' imports is a file of the bundle's data. A name taken from a module or a package may be
    an attribute; a name taken from a namespace directory (no `__init__.py`) is a module."""
    missing, seen, todo = [], set(), [ROOT / SIDES]
    while todo:
        path = todo.pop()
        for module, names in _imports(path):
            directory = ROOT / module.replace(".", "/")
            file = _module_file(module)
            if file is None and not directory.is_dir():
                missing.append(f"{module} (imported by {path.relative_to(ROOT)})")
            for name in names:
                sub = _module_file(f"{module}.{name}")
                if sub is None:
                    if file is None and directory.is_dir():
                        missing.append(f"{module}.{name} (imported by {path.relative_to(ROOT)})")
                    continue
                if sub not in seen:
                    seen.add(sub)
                    todo.append(sub)
            if file is not None and file not in seen:
                seen.add(file)
                todo.append(file)
    assert not missing, "the sides' bundle omits: " + ", ".join(sorted(set(missing)))
    assert ROOT / "tests/oracle/reference.py" in seen, "the walk reached the reference the cells import"
