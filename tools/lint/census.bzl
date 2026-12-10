"""THE PRIMITIVES CENSUS (docs/guides/tools/lint.md#primitives-census), one a built architecture: warpline's static manifest of the probe's object and
its comparison with the table beside the probe."""

load("@warpline//:defs.bzl", "warpline_check", "warpline_compare_test")

def _primitives_census_impl(name, visibility, archs, probe, declarations):
    for arch in archs:
        warpline_check(
            name = "%s_probe_sm_%s" % (name, arch),
            arch = "sm_%s" % arch,
            binary = probe,
            declarations = [declarations],
            toolkit = "@cuda_tools//:toolkit",
        )
        native.filegroup(
            name = "%s_manifest_sm_%s" % (name, arch),
            srcs = [":%s_probe_sm_%s" % (name, arch)],
            output_group = "manifest",
        )
        warpline_compare_test(
            name = "%s_sm_%s" % (name, arch),
            visibility = visibility,
            size = "small",
            tags = ["lint"],
            declare = [declarations],
            manifests = [":%s_manifest_sm_%s" % (name, arch)],
        )

primitives_census = macro(
    doc = """The census of each built architecture: `<name>_probe_sm_<arch>` warpline's manifest of the probe's object, `<name>_manifest_sm_<arch>` its
    manifest file and `<name>_sm_<arch>` its comparison with the table, a lint.""",
    implementation = _primitives_census_impl,
    attrs = {
        "archs": attr.string_list(mandatory = True, configurable = False, doc = "the built architectures (`BUILT_ARCHS`)"),
        "probe": attr.label(mandatory = True, configurable = False, doc = "the compiled probe (`cuda_unit`)"),
        "declarations": attr.label(mandatory = True, allow_single_file = True, configurable = False, doc = "each primitive's opcode families, exact counts"),
    },
)
