"""THE DEVICE STAMP'S HEADER (`csrc_stamp`): the digest of the kernels' sources as `tools/csrc_stamp.py` computes it, written for the units to compile in
(docs/specs/build/device-stamp.md), and beside it the list of the files it digested, which a check recomputes from."""

load("@fsla_devtools//bazel:defs.bzl", "python_inputs")

def _csrc_stamp_impl(ctx):
    header = ctx.actions.declare_file("stamp/csrc_stamp.inc")
    listing = ctx.actions.declare_file("stamp/csrc_stamp.sources")
    arguments = ctx.actions.args()
    arguments.add(ctx.file._tool)
    arguments.add("--out", header)
    arguments.add("--list", listing)
    arguments.add_all(ctx.files.sources)
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [arguments],
        inputs = python_inputs(ctx.attr._python, ctx.files.sources + [ctx.file._tool]),
        outputs = [header, listing],
        mnemonic = "FslaCsrcStamp",
        progress_message = "Digesting the kernels' sources",
    )
    return [DefaultInfo(files = depset([header])), OutputGroupInfo(sources = depset([listing]))]

csrc_stamp = rule(
    implementation = _csrc_stamp_impl,
    attrs = {
        "sources": attr.label_list(mandatory = True, allow_files = True, doc = "the files the units compile from"),
        "_tool": attr.label(default = "//tools:csrc_stamp.py", allow_single_file = True),
        "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, cfg = "exec"),
    },
    doc = "`stamp/csrc_stamp.inc`, the digest of `sources` (the default output), and `stamp/csrc_stamp.sources`, the list it digested (the output group `sources`).",
)
