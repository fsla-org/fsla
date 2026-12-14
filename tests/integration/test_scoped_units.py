"""THE UNITS THE BUILD'S SCOPE DECIDES (docs/guides/build-graph.md#arms): the tree's own library and the distributed one
(`--//:distributed`) link the same object of every unit that reads neither the contract (`plan/<kernel>/contract.h`) nor an
arm family's selection header (`<family>_selection.inc`), and a unit that reads one is compiled once a scope. A unit listed
on the wrong side is a distributed library that holds the tree's own contract or names an arm it does not link, and nothing
else says so: this test derives the units from the sources and holds `csrc/fsla/units.bzl`'s `SCOPED_UNITS` and the root
package's `scoped_deps` and `deps` to them."""
from __future__ import annotations

import ast
import re
from pathlib import Path

from tools.shipped_kernels import shipped_kernels

ROOT = Path(__file__).resolve().parents[2]
FSLA = ROOT / "csrc" / "fsla"
SRC = FSLA / "src"

#: a quoted include, and the two the build's scope writes
_INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)
_SCOPED = re.compile(r"(^|/)plan/[a-z_]+/contract\.h$|_selection\.inc$")

#: the registration unit, the one unit of the library outside `src/`
REGISTRATION = "fsla_api.cpp"


def _reads_the_scope(unit: Path) -> bool:
    """Whether `unit` reaches a header the scope writes, through every quoted include resolved as the build resolves it (the
    including file's directory, then the include roots `csrc/fsla`, `src` and `src/common`)."""
    seen, todo = set(), [unit]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for name in _INCLUDE.findall(path.read_text()):
            if _SCOPED.search(name):
                return True
            for base in (path.parent, FSLA, SRC, SRC / "common"):
                hit = (base / name).resolve()
                if hit.is_file():
                    todo.append(hit)
                    break
    return False


def _listed(name: str) -> list[str]:
    for node in ast.parse((FSLA / "units.bzl").read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"units.bzl lists no {name}")


def _library(keyword: str) -> set[str]:
    """The unit targets (`//csrc/fsla...`) the root package's `library` names under `keyword`."""
    for node in ast.walk(ast.parse((ROOT / "BUILD.bazel").read_text())):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "fsla_extension":
            value = next(k.value for k in node.keywords if k.arg == keyword)
            targets = {c.value for c in ast.walk(value) if isinstance(c, ast.Constant) and isinstance(c.value, str)
                       and c.value.startswith("//csrc/fsla") and "%s" not in c.value}
            for expr in ast.walk(value):
                if isinstance(expr, ast.ListComp) and ast.unparse(expr.generators[0].iter) == "KERNELS":
                    pattern = expr.elt.left.value
                    if pattern.endswith(":units"):
                        targets.update(pattern % kernel for kernel in shipped_kernels(ROOT))
            return targets
    raise AssertionError("the root package declares no fsla_extension")


def test_the_scoped_units_are_the_units_that_read_the_contract_or_a_selection_header():
    hand = _listed("HAND_UNITS")
    derived = sorted(unit for unit in hand if _reads_the_scope(FSLA / unit))
    assert _listed("SCOPED_UNITS") == derived
    assert not _reads_the_scope(FSLA / REGISTRATION), "the registration unit is linked by both libraries"


def test_a_directorys_hand_units_are_on_one_side_and_the_library_names_them_there():
    """A directory's hand units are one or two targets of its package (`units`, `runtime`, `stamp_unit`): the scope's side
    of the library names a directory's targets when its units are scoped, the shared side when none is."""
    scoped = set(_listed("SCOPED_UNITS"))
    by_target: dict[str, set[bool]] = {}
    runtime = set(_listed("RUNTIME_UNITS"))
    for unit in _listed("HAND_UNITS"):
        package = "//csrc/fsla/" + unit.rsplit("/", 1)[0]
        name = "runtime" if unit in runtime else "stamp_unit" if unit.endswith("/build_stamp.cu") else "units"
        by_target.setdefault(f"{package}:{name}", set()).add(unit in scoped)
    mixed = sorted(target for target, sides in by_target.items() if len(sides) > 1)
    assert not mixed, f"{mixed} hold a scoped unit and a shared one: a target is linked on one side"
    #: with the stamped arms' operators, which the tree's own library alone links (a `select` on the scope)
    scoped = {target for target, sides in by_target.items() if sides == {True}}
    assert _library("scoped_deps") == scoped | {"//csrc/fsla:trace_registration"}
    shared = {target for target, sides in by_target.items() if sides == {False}}
    assert _library("deps") == shared | {"//csrc/fsla:registration"}
