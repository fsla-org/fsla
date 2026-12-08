"""THE LIBRARY'S CHECKS, ORDINARY TESTS (docs/guides/build-graph.md#gates): none is an action of the library's build, so the library
-- the tree's own, the distributed one, a measurement switch's -- builds whenever its code compiles, a kernel's `:time` and
`:inspect` run while a check is red, and a refusal is a test's failure named for its rule. `bazel test --config=gate //...`, which
the merge queue runs, holds every one. What a check's refusal does stop is a stored result: `<name>_passed` is the library's `passed`
output, which exists only where every check held, and a kernel's `:time.store` requires it."""

load("@warpline//:defs.bzl", "warpline_compare_test")
load("//bazel:flags.bzl", "BUILT_ARCHS")
load("//bazel/private:wrappers.bzl", "tool_test")

#: the checks whose verdict the library's rule captures (bazel/private/extension.bzl's `_captured`), each read by a test
#: (bazel/verdicts.py): closed-world rule 2, the arm table and its coverage sweep, and the build's rules 1, 3 and 5
CAPTURED = ("closed_world", "arms", "build_rules")

def library_checks(name, library, visibility = None):
    """The checks of `library` (the shipped build, or a variant of it: each variant has its own, made in its configuration):

    - `<name>_sass`: WARPLINE'S COMPARISON (`warpline_compare_test`) of the static manifest with the variant's declarations, once a built
      architecture (`<name>_sass_sm_<arch>`) -- every rule of the checker, its clock rule among them: a shipped kernel reads no
      clock nobody declared, and a stamped arm's kernel, declared to read one, is refused when it does not (strict);
    - `<name>_closed_world`, `<name>_arms`, `<name>_build_rules`: the captured verdicts, each failing on a refusal;
    - `<name>_passed`: the library's `passed` output, a file that exists only where each captured verdict held and warpline's
      comparison of each architecture refused nothing, which a stored time requires (`kernel_measurements`).
    """
    native.filegroup(
        name = name + "_passed",
        srcs = [library],
        output_group = "passed",
        visibility = ["//csrc/fsla/src:__subpackages__"],
    )
    sass = []
    for arch in BUILT_ARCHS:
        for group in ("manifest", "declarations"):
            native.filegroup(
                name = "%s_%s_sm_%s" % (name, group, arch),
                srcs = [library],
                output_group = "%s_sm_%s" % (group, arch),
                visibility = visibility,
            )
        warpline_compare_test(
            name = "%s_sass_sm_%s" % (name, arch),
            size = "small",
            declare = ":%s_declarations_sm_%s" % (name, arch),
            manifests = [":%s_manifest_sm_%s" % (name, arch)],
            visibility = visibility,
        )
        sass.append(":%s_sass_sm_%s" % (name, arch))
    native.test_suite(name = name + "_sass", tests = sass, visibility = visibility)
    for check in CAPTURED:
        native.filegroup(name = "%s_%s_verdict" % (name, check), srcs = [library], output_group = check, visibility = visibility)
        tool_test(
            name = "%s_%s" % (name, check),
            size = "small",
            args_ = ["$(rootpaths :%s_%s_verdict)" % (name, check)],
            data = [":%s_%s_verdict" % (name, check)],
            tool = "//bazel:verdicts.py",
            visibility = visibility,
        )
