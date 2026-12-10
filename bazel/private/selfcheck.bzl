"""A HEADER'S SELF-CHECK SOURCE (`header_selfcheck_sources`): for each header of a source directory, the unit that includes the header twice
(a header that compiles alone, and twice, is self-contained and guarded; tools/header_selfcheck.py), written by the rule itself from the
headers' names."""

def _header_selfcheck_sources_impl(ctx):
    outs = []
    for header in ctx.attr.headers:
        unit = ctx.actions.declare_file("selfcheck/%s__%s_selfcheck.cu" % (ctx.attr.directory.replace("/", "__"), header.removesuffix(".cuh")))
        include = '#include "%s/%s"\n' % (ctx.attr.directory, header)
        ctx.actions.write(unit, include + include)
        outs.append(unit)
    return [DefaultInfo(files = depset(outs))]

header_selfcheck_sources = rule(
    implementation = _header_selfcheck_sources_impl,
    attrs = {
        "headers": attr.string_list(mandatory = True, doc = "the directory's headers' file names, each `<name>.cuh`"),
        "directory": attr.string(mandatory = True, doc = "the directory under `csrc/fsla/src`, which the include roots name the headers by (`common/atoms`)"),
    },
    doc = "One source a header: the header included twice, `selfcheck/<directory>__<header>_selfcheck.cu`.",
)
