"""THE FIXTURES THE UNIT TESTS BUILD (tests/BUILD.bazel): the fixture arm family's manifests of the warpline checker for each built architecture, and the
host arm switch's probes over a synthetic selection header."""

load("@rules_cc//cc:defs.bzl", "cc_binary", "cc_library")
load("@warpline//:defs.bzl", "warpline_check")
load("//bazel:arms.bzl", "arm_selection")

def _fixture_arms_checks_impl(name, visibility, archs, family, declarations):
    visibility = visibility or ["//:__subpackages__"]
    for arch in archs:
        warpline_check(
            name = "%s_sm_%s" % (name, arch),
            visibility = visibility,
            arch = "sm_%s" % arch,
            binary_directories = [":%s_arms_sm_%s" % (family, arch)],
            declarations = [declarations],
            toolkit = "@cuda_tools//:toolkit",
        )

fixture_arms_checks = macro(
    doc = """THE FIXTURE'S ARMS AS WARPLINE READS THEM: each built architecture's static manifest of the arms' objects (warpline's `warpline_check`,
    `<name>_sm_<arch>`, a manifest an arm merged into `<name>_sm_<arch>.manifest.json`; its comparison is no output asked for).""",
    implementation = _fixture_arms_checks_impl,
    attrs = {
        "archs": attr.string_list(mandatory = True, configurable = False, doc = "the built architectures (`BUILT_ARCHS`)"),
        "family": attr.string(mandatory = True, configurable = False, doc = "the fixture arm family (`kernel_arms`): its `<family>_arms_sm_<arch>` units are checked"),
        "declarations": attr.label(mandatory = True, allow_single_file = True, configurable = False, doc = "the declarations the manifests are compared with"),
    },
)

def _arm_switch_probes_impl(name, visibility, rows, selections, includer, headers, sources, libraries, copts, deps):
    visibility = visibility or ["//:__subpackages__"]
    for variant, selected in selections.items():
        arm_selection(
            name = "%s_%s_selection" % (name, variant),
            visibility = visibility,
            dir = "%s_%s" % (name, variant),
            family = "fixture",
            includer = includer,
            rows = rows,
            selected = selected,
        )
        cc_library(
            name = "%s_%s_header" % (name, variant),
            visibility = visibility,
            hdrs = [":%s_%s_selection" % (name, variant)],
            includes = ["%s_%s" % (name, variant)],
        )
        cc_binary(
            name = "%s_probe_%s" % (name, variant),
            visibility = visibility,
            srcs = [sources] + libraries,
            copts = copts,
            deps = [":%s_%s_header" % (name, variant)] + deps,
        )

arm_switch_probes = macro(
    doc = """The host arm switch's probe over a synthetic selection header: one binary a variant (`<name>_probe_<variant>`), each its own header
    (`<name>_<variant>_header`) of a selection (`<name>_<variant>_selection`) naming the arms the variant selects (c10's `TORCH_CHECK` is the refusal;
    the test hands its library path).""",
    implementation = _arm_switch_probes_impl,
    attrs = {
        "rows": attr.label(mandatory = True, allow_single_file = True, configurable = False, doc = "the fixture family's rows file"),
        "selections": attr.string_list_dict(mandatory = True, configurable = False, doc = "each variant and the rows (their indices) its selection names"),
        "includer": attr.string(mandatory = True, configurable = False, doc = "who includes the selection header, for its comment"),
        "sources": attr.label(mandatory = True, allow_single_file = True, configurable = False, doc = "the probe's source"),
        "libraries": attr.label_list(configurable = False, doc = "the torch libraries the probe links"),
        "headers": attr.label_list(configurable = False),
        "copts": attr.string_list(configurable = False),
        "deps": attr.label_list(configurable = False, doc = "the probe's dependencies beside its variant's header"),
    },
)
