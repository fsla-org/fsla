"""THE CHECKS, ORDINARY TESTS (docs/guides/build-graph.md#gates): none is an action of the library's build, so the library builds
whenever its code compiles, a kernel's `:time` and `:inspect` run while a check is red, and a refusal is a test's failure.
`bazel test --config=gate //...`, which the merge queue runs, holds every one.

- A KERNEL'S CHECKS, declared next to the kernel (`kernel_checks`): `:check`, warpline's comparison of the kernel's own compiled
  units with the declarations its arguments generate, and its summary; `:lint`, the source lints that are about a kernel, on the
  kernel's files. What a red `:check` stops is a stored result: the kernel's `:time.store` requires its `check.passed`.
- THE LIBRARY'S CHECKS (`library_checks`): closed-world rule 2, the arm table and its coverage sweep, and the build's rules 1, 3
  and 5, each a verdict the library's rule captured."""

load("//bazel:defs.bzl", "kernel_check", "library_verdict_test", "tree_test")
load("@warpline//:defs.bzl", "warpline_compare_test")
load("//bazel:arms.bzl", "KERNELS")
load("//bazel:kernel_targets.bzl", "check_kernel_target")

#: the checks whose verdict the library's rule captures (bazel/private/extension.bzl's `_captured`), each read by a test
#: (bazel/verdicts.py): closed-world rule 2, the arm table and its coverage sweep, and the build's rules 1, 3 and 5
CAPTURED = ("closed_world", "arms", "build_rules")

#: THE SOURCE LINTS THAT ARE ABOUT A KERNEL, run by its `:lint` on its own files (docs/rules/kernels/linting.md): the hard lints of
#: `tools/lint/device_discipline.py`, the tensor step's width and the C++ layout. A lint of the tree (the doc references, ruff, the
#: stray files, the Starlark layout, the hermetic check) stays a root test, and so does a kernel lint held to a whole-tree baseline
#: (a ratchet: fsla-devtools' ratchet refuses a baseline entry a run over one kernel's files no longer finds)
KERNEL_LINTS = ["inline_ptx", "launch_bounds", "warp_primitives", "named_tiles", "index_at_entry"]

_LINT = """status=0
for lint in {lints}; do python3 tools/lint/device_discipline.py "$lint" || status=1; done
find -L {package} -maxdepth 1 -type f \\( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \\) -print0 \\
  | sort -z | xargs -0 -r clang-format --style=file --dry-run --Werror || status=1
exit $status"""

def allow(rule, count, why, where = {}, arch = None, kernel = None):
    """An ALLOWANCE of a kernel's `kernel_checks`: what its compiled code may keep of a rule of warpline's checker (or a notice rule
    of its ledger), and why.

    Args:
      rule: the rule.
      count: the count each kernel it covers may keep; 0 refuses what the ledger accepts by default.
      why: the reason; required.
      where: the arms it covers, by the key's fields (`{"stamp": [1]}`), every arm where none.
      arch: the build target it attaches to (`sm_90a`), every built architecture where none.
      kernel: instead of arms, a hand unit's kernel: a regex over its demangled name.
    """
    if type(count) != "int" or count < 0:
        fail("allow(%r): the count is a count, 0 or more (not %r)" % (rule, count))
    if type(why) != "string" or not why.strip():
        fail("allow(%r): a reason is required" % rule)
    if kernel and where:
        fail("allow(%r): `kernel` names a hand unit's kernel and `where` selects arms: one or the other" % rule)
    return json.encode({"rule": rule, "allow": count, "reason": why, "where": where, "arch": arch, "kernel": kernel})

def bound(figure, why, at_most = None, at_least = None, exactly = None, where = {}, arch = None, kernel = None):
    """A BOUND of a kernel's `kernel_checks`: a figure of warpline's manifest (`kernel/registers`, `loops/.*/live`) held to one
    comparison at every kernel it covers, and why. `where`, `arch` and `kernel` are `allow`'s."""
    given = {k: v for k, v in (("at_most", at_most), ("at_least", at_least), ("exactly", exactly)) if v != None}
    if len(given) != 1:
        fail("bound(%r): one of at_most, at_least or exactly" % figure)
    if type(why) != "string" or not why.strip():
        fail("bound(%r): a reason is required" % figure)
    if kernel and where:
        fail("bound(%r): `kernel` names a hand unit's kernel and `where` selects arms: one or the other" % figure)
    comparison, value = given.items()[0]
    return json.encode({"figure": figure, "comparison": comparison, "value": value, "reason": why, "where": where, "arch": arch, "kernel": kernel})

def _kernel_checks_impl(name, visibility, kernel, sources, units, allow, bounds):
    check_kernel_target(name, "check")
    kernel_check(
        name = name + ".txt",
        visibility = visibility,
        family = Label("//csrc/fsla:%s_kernel" % kernel) if kernel else None,
        arm_set = Label("//csrc/fsla:%s_arm_set" % kernel) if kernel else None,
        units = units,
        sources = sources,
        allow = allow,
        bounds = bounds,
    )
    for group in ("manifest", "declarations", "passed"):
        native.filegroup(name = "%s.%s" % (name, group), srcs = [":%s.txt" % name], output_group = group, tags = ["manual"], visibility = visibility)
    warpline_compare_test(
        name = name,
        visibility = visibility,
        size = "small",
        manifests = [":%s.manifest" % name],
        declare = [":%s.declarations" % name],
        summary = True,
        tags = ["check"],
    )

kernel_checks = macro(
    doc = """A KERNEL'S CHECKS, declared next to it (docs/guides/build-graph.md#gates), named `check`. The declarations are generated from
    its arguments (bazel/kernel_declarations.py), never kept anywhere else:

    - `:check` (a test, tag `check`): warpline's comparison of THIS kernel's compiled units alone -- its arm family's arms, as the
      library links them, and its package's hand units -- for each built architecture, against every arm present once, every kernel
      `sources` define present, the allowances and the bounds; its log opens with the summary. A refusal is its failure;
    - `:check.txt`: THE SUMMARY, written and printed by its action pass or fail (Bazel shows an action's output whenever it runs; a
      cached one is the file): a line a kernel, its registers and stack bytes, each rule's count of what is allowed, each bound;
    - `:check.passed`: warpline's comparison's report, which exists only where nothing was refused: what `:time.store` requires.""",
    implementation = _kernel_checks_impl,
    attrs = {
        "kernel": attr.string(configurable = False, doc = "the kernel's arm family (`kernel_arms` in csrc/fsla/BUILD.bazel with its `kernel`), or none for a package whose kernels are hand units alone"),
        "sources": attr.label_list(mandatory = True, allow_files = True, configurable = False, doc = "the kernel's source files"),
        "units": attr.label_list(configurable = False, doc = "the package's hand units (`cuda_src_units`), as the library links them"),
        "allow": attr.string_list(configurable = False, doc = "the allowances (`allow`)"),
        "bounds": attr.string_list(configurable = False, doc = "the bounds (`bound`)"),
    },
)

def _kernel_lint_impl(name, visibility, package, data):
    check_kernel_target(name, "lint")
    tree_test(
        name = name,
        visibility = visibility,
        tier = "lint",
        size = "small",
        cmd = ["/bin/bash", "-c", _LINT.format(lints = " ".join(KERNEL_LINTS), package = package)],
        data = data,
    )

kernel_lint = macro(
    doc = """A KERNEL'S SOURCE LINTS, named `lint` (a test, tag `lint`): the source lints that are about a kernel (`KERNEL_LINTS`, the step
    width, the C++ layout) on the package's files.""",
    implementation = _kernel_lint_impl,
    attrs = {
        "package": attr.string(mandatory = True, configurable = False, doc = "the kernel's package, from the root (`package_name()`)"),
        "data": attr.label_list(mandatory = True, allow_files = True, configurable = False, doc = "the package's tracked part, the format config and the lints' sources"),
    },
)

def _library_checks_impl(name, visibility, library):
    #: the arm table's check reads a verdict a shipped kernel: a build that ships none has no arm table to check
    for check in [c for c in CAPTURED if c != "arms" or KERNELS]:
        library_verdict_test(
            name = "%s.%s" % (name, check),
            visibility = visibility,
            size = "small",
            tags = ["lint"],
            library = library,
            check = check,
        )

library_checks = macro(
    doc = """The checks of `library` (the tree's own build or the distributed one: each has its own, made in its configuration):
    `<name>.closed_world`, `<name>.arms` (where the build ships a kernel), `<name>.build_rules`, each its captured verdict, failing
    on a refusal.""",
    implementation = _library_checks_impl,
    attrs = {"library": attr.label(mandatory = True, configurable = False, doc = "the library (`fsla_extension`) whose captured verdicts are read")},
)
