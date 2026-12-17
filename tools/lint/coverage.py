#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE COVERAGE GATE: every kernel the source defines meets every obligation, or says why not. Gated by
`//:ratchet_coverage`.

`tools/kernels.py` derives the kernels; each kernel's package declares, beside the kernel, a `kernel_obligations` call
(bazel/measurements.bzl: per obligation the artifact that meets it, an exemption with its reason, or an owed entry with its
reason), which this lint reads from the BUILD file by AST. The FINDINGS (the ratchet gates them) are the gaps nobody declared:

- a kernel the declaration does not name: a kernel lands declared, never silently uncovered;
- a pointer to nothing (a deleted test, a `:sanitize` its package does not declare, a `file::test` whose test is gone);
- a declared kernel the source no longer defines (an obligation a call leaves out is Bazel's refusal of the call);
- an `owed` entry whose artifact exists (a package's `:sanitize`, a unit or integration test file of the
  kernel's
  family): a stale backlog line, which stands forever unless the gate refuses it;
- a pointer of the test obligations of docs/rules/kernels/testing.md and memory-layout.md that is not of its kind: a `unit`
  test outside a package's own `tests/` folder, an `integration` test outside `tests/integration`, a `layout`
  test outside a `tests/` folder or whose name is no round trip, a
  `first_run` that is not a test tier (a tag of `tests/tier.bzl`'s `TIERS`, whose tests' Bazel timeout is the kill timeout of
  docs/rules/testing/first-run.md);
- a package whose `kernel_oracle` arms are carry cells that leave a draw of fsla-devtools' `CORNERS` out
  (docs/rules/kernels/testing.md): the oracle's arms are central cells, so the corners are cells of its arms;
- an `owed` entry of an obligation that admits none (`NEVER_OWED`: the static manifest, which a kernel lands with), and
  a `stamps` declaration that is no pointer or points at a kernel whose family declares no stamped arm's clock reads (the
  stamped run is optional, `OPTIONAL`: a kernel that has one may point at it, and none is required).

OWED entries are the backlog, printed with their reasons and counted, never findings: a new kernel necessarily lands
owing (no sanitizer, no stored run), and each owed line is a reviewed line
of the declaration. So is each family of the source whose kernel is not built (no `kernel_obligations`)
and declares no `kernel_oracle`: it owes its oracle arms, named in the backlog until its kernel lands declared.

Usage:

    bazel run //tools/lint:coverage          # the inventory: every gap, then a per-obligation count
Docs: docs/guides/tools/coverage.md
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import kernels  # noqa: E402 -- path insert must precede this import
from fsla_devtools import cells  # noqa: E402
from fsla_devtools.cells import carry  # noqa: E402

#: THE KERNELS' DECLARATIONS: `kernel_obligations` calls in the BUILD files of the kernels' source packages, and the macro
#: whose
#: signature names the obligations
SOURCES = "csrc/fsla/src"
MACROS = ROOT / "bazel" / "measurements.bzl"
CALL = "kernel_obligations"


def _call_signature(path: Path) -> ast.arguments:
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == CALL:
            return node.args
    raise SystemExit(f"coverage: {path.relative_to(ROOT)} defines no `{CALL}`")


def obligations(path: Path = MACROS) -> tuple[str, ...]:
    """The obligations a kernel meets: the parameters of `kernel_obligations` after the kernel's name that have no default,
    read by AST."""
    args = _call_signature(path)
    return tuple(a.arg for a in args.args[1:len(args.args) - len(args.defaults)])


def optional_obligations(path: Path = MACROS) -> tuple[str, ...]:
    """The obligations a kernel MAY declare: the parameters of `kernel_obligations` that have a default (the stamped run)."""
    args = _call_signature(path)
    return tuple(a.arg for a in args.args[len(args.args) - len(args.defaults):])


def declarations() -> dict[str, tuple[dict, str]]:
    """`{kernel: (its obligations, "<BUILD file>:<line>")}` off every `kernel_obligations` call of the source packages' BUILD
    files, the arguments literals read by AST."""
    found: dict[str, tuple[dict, str]] = {}
    for build in sorted((ROOT / SOURCES).glob("*/BUILD.bazel")):
        for node in ast.walk(ast.parse(build.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == CALL:
                entry = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
                found[entry.pop("kernel")] = (entry, f"{build.relative_to(ROOT)}:{node.lineno}")
    return found


def test_node_exists(node: str) -> bool:
    """`path` or `path::name[params]` names an existing file and, when given, a `def name` in it."""
    path, _, name = node.partition("::")
    target = ROOT / path
    if not target.is_file():
        return False
    return not name or re.search(rf"^\s*(?:async\s+)?def {re.escape(name.split('[')[0])}\(", target.read_text(),
                                 re.M) is not None


#: THE OBLIGATIONS A KERNEL LANDS WITH: no `owed` entry, a pointer or an exemption with its reason (warpline's setup, Blake
#: 2026-11-29: "each kernel, not just lab kernels, should have warpline setup")
NEVER_OWED = ("manifest",)
#: THE KERNEL'S CHECK and THE TREE'S OWN LIBRARY (BUILD.bazel), the pointers of `manifest` and `stamps`: a kernel's
#: compiled code is judged by its package's `:check` (`kernel_checks`, bazel/checks.bzl), and its stamped arm -- its arm
#: at a stamp level above none, which an internal descriptor reaches (docs/specs/measurement/stamps.md) -- is linked by
#: the tree's own library alone
CHECK = "check"
STAMPED_ARMS = "//:library"
#: the rule of the checker a stamped kernel's checks allow on its stamped arms (warpline's `clock_read`, selected on the
#: key's stamp level: a mark reads the cycle counter and the global timer; the kernel's `:check`, strict, requires what is
#: allowed)
CLOCK_RULE = "clock_read"
#: the key's field a stamped arm's declaration selects on
STAMP_FIELD = "stamp"


#: WHAT MAKES A KERNEL'S MEASUREMENT TARGET in its package's BUILD.bazel: the call, by its `name`
MEASUREMENT_CALLS = {
    "time": r'kernel_time\(\s*name = "time"',
    "inspect": r'kernel_inspect\(\s*name = "inspect"',
    "floor": r'kernel_floor\(\s*name = "floor"',
    "sanitize": r'kernel_sanitize\(\s*name = "sanitize"',
}


def measured(label: str, target: str, workspace: str = "") -> bool:
    """`label` is `<workspace>//csrc/fsla/src/<package>:<target>` of a package whose BUILD.bazel declares that
    measurement of its kernel (`MEASUREMENT_CALLS`: `kernel_time`, `kernel_inspect`, `kernel_floor` or
    `kernel_sanitize` named for its target; a kernel with no test to sanitize has no `:sanitize`)."""
    found = re.fullmatch(rf"{re.escape(workspace)}//{SOURCES}/([\w/-]+):{re.escape(target)}", label)
    build = ROOT / SOURCES / found.group(1) / "BUILD.bazel" if found else None
    call = MEASUREMENT_CALLS.get(target)
    return build is not None and build.is_file() and call is not None and re.search(call, build.read_text()) is not None


def checked(label: str) -> bool:
    """`label` is `//csrc/fsla/src/<package>:check` of a package whose BUILD.bazel declares its kernel's checks (a
    `kernel_checks(` call, which makes `:check`)."""
    found = re.fullmatch(rf"//{SOURCES}/([\w/-]+):{CHECK}", label)
    build = ROOT / SOURCES / found.group(1) / "BUILD.bazel" if found else None
    return build is not None and build.is_file() and "kernel_checks(" in build.read_text()


def root_target_exists(label: str) -> bool:
    """`//:<name>` names a target of the root package's BUILD.bazel."""
    found = re.fullmatch(r"//:([\w.-]+)", label)
    return (
        bool(found) and re.search(rf'\bname = "{re.escape(found.group(1))}"', (ROOT / "BUILD.bazel").read_text()) is not None
    )


def stamped_families(sources: Path | None = None) -> tuple[str, ...]:  #: reserved: tests
    """The families whose kernel has a stamped arm: each whose BUILD.bazel's `kernel_checks` allows the clock's reads
    on its arms at a stamp level (an `allow("clock_read", ..., where = {"stamp": [...]})`), read by AST. There is no
    list of stamped kernels: the allowance beside the kernel is the statement, and the kernel's `:check` (strict) holds
    the stamped arm to it and every unstamped arm to none."""
    found = []
    for path in sorted((sources or ROOT / SOURCES).glob("*/BUILD.bazel")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "kernel_checks":
                calls = [c for c in ast.walk(node) if isinstance(c, ast.Call)]
                stated = [c for c in calls if getattr(c.func, "id", "") == "allow" and c.args
                          and getattr(c.args[0], "value", None) == CLOCK_RULE]
                if any(_selects_a_stamp_level(c) for c in stated):
                    found.append(path.parent.name)
    return tuple(found)


def _selects_a_stamp_level(call: ast.Call) -> bool:
    """An `allow` call whose `where` names the key's stamp level."""
    where = next((k.value for k in call.keywords if k.arg == "where"), None)
    return isinstance(where, ast.Dict) and any(getattr(key, "value", None) == STAMP_FIELD for key in where.keys)


#: THE ORACLE'S CORNERS (docs/rules/kernels/testing.md): a kernel's oracle arms are central cells (`kernel_oracle`, a BUILD
#: file's call), and a kernel whose arms are carry cells draws every corner of fsla-devtools' `CORNERS` in some arm
KERNEL_ORACLE = "kernel_oracle"


def oracle_arms(build: Path) -> list[tuple[int, list[str]]]:
    """The `kernel_oracle` calls of a BUILD file, each as its line and the cell names of its `arm` calls, read by AST."""
    return [(node.lineno, [call.args[0].value for call in ast.walk(node)
                           if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "arm" and call.args
                           and isinstance(call.args[0], ast.Constant)])
            for node in ast.walk(ast.parse(build.read_text()))
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == KERNEL_ORACLE]


def missing_corners(arms: list[str]) -> list[str]:
    """The corner draws no carry cell among the `arms` (central cell names) draws; none when no arm is a carry cell."""
    central = cells.central().cells
    carried = [cells.build(central[arm]) for arm in arms if arm in central]
    carried = [cell for cell in carried if cell.kind == "carry"]
    return [] if not carried else [draw for draw in carry.CORNERS if draw not in {cell.draw for cell in carried}]


def corner_findings() -> list[str]:
    """Each package whose `kernel_oracle` arms are carry cells that leave a corner draw out."""
    out = []
    for build in sorted((ROOT / SOURCES).glob("*/BUILD.bazel")):
        for line, arms in oracle_arms(build):
            if missing := missing_corners(arms):
                out.append(f"{build.relative_to(ROOT)}:{line}: `{build.parent.name}`'s oracle arms draw none of the corners "
                           f"{missing} (fsla_devtools' `CORNERS`, docs/rules/kernels/testing.md): an arm of each corner "
                           "draw is a cell of the oracle, owed with its reason where the kernel does not serve it")
    return out


def line_of(text: str, kernel: str) -> int:
    for i, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith(f'"{kernel}"'):
            return i
    return 1


def findings() -> list[str]:
    declared, wanted = declarations(), obligations()
    source = {k.name: k for k in kernels.kernels()}
    out = [f"{k.where()}: `{name}` ({k.family}) is not declared -- a `{CALL}` beside it in its package's BUILD.bazel "
           f"states how it meets {list(wanted)}" for name, k in sorted(source.items()) if name not in declared]
    for name, (entry, at) in sorted(declared.items()):
        if name not in source:
            out.append(f"{at}: `{name}` is declared but no source defines it -- stale")
            continue
        for obligation in wanted:
            out += _check(name, obligation, entry.get(obligation), at, source[name].family)
        for obligation in optional_obligations():
            if obligation in entry:
                out += _check(name, obligation, entry[obligation], at, source[name].family)
        out += [f"{at}: `{name}` declares `{extra}`, which is not an obligation"
                for extra in sorted(set(entry) - set(wanted) - set(optional_obligations()))]
    return out + corner_findings()


def tiers() -> list[str]:
    """The test tiers: `tests/tier.bzl`'s `TIERS`, the tags its macros give each tier's tests."""
    found = re.search(r"^TIERS = (\[[^\]]*\])", (ROOT / "tests" / "tier.bzl").read_text(), re.M)
    return ast.literal_eval(found.group(1)) if found else []


def tier_exists(tier: str) -> bool:
    """`tier` is a test tier (`tiers()`): a tag whose tests are Bazel tests, each with a kill timeout."""
    return tier in tiers()


#: THE TEST OBLIGATIONS' KINDS (docs/rules/kernels/testing.md, memory-layout.md, docs/rules/testing/first-run.md): the
#: directory a pointer's
#: test file lives in (and a name it must carry), so a pointer is a test of the kind it claims
TEST_KINDS = {"unit": ("", ""), "integration": ("tests/integration/", ""), "layout": ("tests/", "round_trip")}


def in_home(obligation: str, node: str) -> bool:
    """`node` is in the folder of its kind: a `unit` test is a package's own `tests/` folder's, a `layout`
    test is in a `tests/` folder (docs/rules/testing/tiers.md), an `integration` test `tests/integration/`'s."""
    path = node.partition("::")[0]
    parts = path.split("/")
    if obligation == "unit":
        return parts[0] != "tests" and "tests" in parts[:-1]
    if obligation == "layout":
        return "tests" in parts[:-1]
    return path.startswith(TEST_KINDS[obligation][0])


def stale_owed(name: str, obligation: str, family: str) -> str | None:
    """Why an `owed` obligation is stale -- its artifact exists -- or None: the `:sanitize` of the kernel's package, a unit or
    integration test file named for its family (a family `common` holds the shared kernels and has none)."""
    if family == "common":
        return None
    if obligation == "sanitizer" and measured(f"//{SOURCES}/{family}:sanitize", "sanitize"):
        return f"//{SOURCES}/{family}:sanitize exists"
    #: a family's own kernel (`<family>_kernel`): a family's stamp kernel is not covered by the tests named for the family
    if obligation in ("unit", "integration") and name == f"{family}_kernel":
        package_tests = sorted((ROOT / SOURCES).glob("*/tests")) + sorted((ROOT / "hardware/kernels").glob("*/tests"))
        homes = package_tests if obligation == "unit" else [ROOT / "tests" / obligation]
        held = sorted(path for home in homes for path in home.glob(f"test_{family}*.py"))
        if held:
            return f"{held[0].relative_to(ROOT)} exists"
    return None


def _check(name: str, obligation: str, value, at: str, family: str = "") -> list[str]:  #: reserved: tests
    """The findings of one kernel's one obligation: none when it is owed (and not stale), exempt, or a pointer that
    resolves."""
    if value is None:
        return [f"{at}: `{name}` declares nothing for `{obligation}`"]
    if obligation == "stamps" and isinstance(value, dict):
        return [f"{at}: `{name}` declares its stamped run as {value!r}: it is optional, so a kernel without one "
                f"leaves `stamps` out and one with it points at `{STAMPED_ARMS}`"]
    if isinstance(value, dict) and "owed" in value:
        why = stale_owed(name, obligation, family)
        if why:
            return [f"{at}: `{name}` owes `{obligation}`, but {why}: point at it, or say what it lacks"]
    if isinstance(value, dict) and "owed" in value and obligation in NEVER_OWED:
        return [f"{at}: `{name}` owes `{obligation}`, which a kernel lands with: a pointer, or an exemption with its reason"]
    if isinstance(value, dict) and ("owed" in value or value.get("exempt")):
        return []
    if obligation in SETUP:
        return _setup(name, obligation, value, at, family)
    if obligation == "first_run":
        if isinstance(value, str) and tier_exists(value):
            return []
        return [f"{at}: `{name}`'s first run points at {value!r}, which is no test tier (one of {tiers()}, tests/tier.bzl's "
                f"`TIERS`: the tag of the per-file tests whose Bazel timeout kills a hang, docs/rules/testing/first-run.md)"]
    if obligation in TEST_KINDS:
        home, carries = TEST_KINDS[obligation]
        node = value if isinstance(value, str) else ""
        if in_home(obligation, node) and carries in node.partition("::")[2] and test_node_exists(node):
            return []
        return [f"{at}: `{name}`'s `{obligation}` points at {value!r}, which is no test of that kind (a `{home}` test"
                f"{f' named for a {carries}' if carries else ''}, an existing `file::test`)"]

    if obligation == "floor":
        #: THE FLOOR OBLIGATION'S POINTER IS THE GATE'S TEST, next to the kernel: `//csrc/fsla/src/<package>:floor`
        if isinstance(value, str) and measured(value, "floor"):
            return []
        return [f"{at}: `{name}`'s floor points at {value!r}, which is no kernel's `:floor` (`//{SOURCES}/<package>:floor`, "
                "a package calling `kernel_floor`)"]
    if obligation == "sanitizer":
        #: THE SANITIZER'S POINTER IS THE KERNEL'S `:sanitize`, next to it: a package whose `kernel_sanitize` states
        #: the tests
        if isinstance(value, str) and measured(value, "sanitize"):
            return []
        return [f"{at}: `{name}`'s sanitizer points at {value!r}, which is no kernel's `:sanitize` "
                f"(`//{SOURCES}/<package>:sanitize`, a package calling `kernel_sanitize` with the tests to sanitize)"]
    if not isinstance(value, str) or not test_node_exists(value):
        return [f"{at}: `{name}`'s `{obligation}` points at {value!r}, which does not exist"]
    return []


#: THE WARPLINE SETUP's pointers checked here (docs/guides/tools/coverage.md#warpline-setup); the floor's is the gate's test
SETUP = ("manifest", "stamps", "time", "stored")


def _setup(name: str, obligation: str, value, at: str, family: str = "") -> list[str]:
    """The findings of a kernel's pointer for one obligation of its warpline setup: none when it resolves."""
    if obligation == "manifest":
        #: THE KERNEL'S CHECK (docs/guides/ptxas-signatures.md): its package's `:check`, whose declarations hold every
        #: kernel its sources define as a presence (bazel/kernel_declarations.py), so each kernel is judged beside it
        own = f"//{SOURCES}/{family}:{CHECK}" if family else None
        if isinstance(value, str) and checked(value) and own in (None, value):
            return []
        return [f"{at}: `{name}`'s manifest points at {value!r}, not its package's `:{CHECK}` "
                f"(`//{SOURCES}/<package>:{CHECK}`, a package declaring `kernel_checks`)"]

    if obligation == "stamps":
        if value != STAMPED_ARMS or not root_target_exists(value):
            return [f"{at}: `{name}`'s stamps point at {value!r}, not `{STAMPED_ARMS}` (BUILD.bazel)"]
        #: a stamped kernel's checks allow its stamps' clock reads on its arms at a stamp level, and its `:check`, strict,
        #: requires them in the stamped arm
        if family in stamped_families():
            return []
        return [f"{at}: `{name}`'s stamps point at the tree's own library, whose declarations declare no stamped arm of it "
                f"(no `{CLOCK_RULE}` allowed on `{STAMP_FIELD}` in its `kernel_checks`, {SOURCES}/{family}/BUILD.bazel)"]

    if obligation == "time":
        if isinstance(value, str) and measured(value, "time"):
            return []
        return [f"{at}: `{name}`'s time points at {value!r}, which is no kernel's `:time` (`//{SOURCES}/<package>:time`, a "
                "package calling `kernel_time`)"]

    #: `stored`: THE RECORD'S LABEL is its producing target's, the kernel's `:time` (`@fsla`): the record of what was run,
    #: which `:time.store` writes and no gate reads
    if isinstance(value, str) and measured(value, "time", "@fsla"):
        return []
    return [f"{at}: `{name}`'s stored record is {value!r}, which is no kernel's `:time` label "
            f"(`@fsla//{SOURCES}/<package>:time`)"]


def owed() -> list[str]:
    """Every owed obligation, with its reason: the backlog."""
    declared = declarations()
    lines = [f"{name}: {obligation} -- {value['owed']}" for name, (entry, _) in sorted(declared.items())
             for obligation, value in sorted(entry.items()) if isinstance(value, dict) and "owed" in value]
    families = {k.family for k in kernels.kernels()}
    lines += [f"{kernel} (family, kernel not built): oracle -- no `{KERNEL_ORACLE}` declares its oracle arms"
              for kernel in unbuilt_kernels()
              if kernel not in families and not oracle_arms(ROOT / SOURCES / kernel / "BUILD.bazel")]
    return lines


def unbuilt_kernels() -> list[str]:
    """The kernels' packages (`csrc/fsla/src/<kernel>/`, `common/` the shared kernels' excepted) whose source defines no
    kernel: a kernel with no implementation for the built architectures' family."""
    families = {k.family for k in kernels.kernels()}
    return [p.parent.name for p in sorted((ROOT / SOURCES).glob("*/BUILD.bazel"))
            if p.parent.name != "common" and p.parent.name not in families]


def main() -> int:
    found = findings()
    backlog = owed()
    for line in found:
        print(f"  {line}")
    for line in backlog:
        print(f"  owed: {line}")
    print(f"coverage: {len(kernels.kernels())} kernel(s), {len(found)} undeclared gap(s), {len(backlog)} owed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
