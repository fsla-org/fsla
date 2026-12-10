"""A TREE TOOL'S OUTPUT (`tool_output`): one file a tree tool writes on the graph's environment, from the files it is handed (docs/guides/build-graph.md#committed-files)."""

def _tool_output_impl(ctx):
    out = ctx.actions.declare_file(ctx.attr.out)
    launcher = ctx.attr.venv[DefaultInfo].files_to_run
    words = [ctx.expand_location(word, ctx.attr.data).replace("{out}", out.path) for word in ctx.attr.args_]
    arguments = ctx.actions.args()
    arguments.add(ctx.file.tool)
    arguments.add_all(words)
    if ctx.attr.stdout:
        #: a tool that writes its file to its standard output
        ctx.actions.run_shell(
            command = 'exec "$@" > ' + out.path,
            arguments = [ctx.executable.venv.path, ctx.file.tool.path] + words,
            inputs = ctx.files.data + [ctx.file.tool],
            tools = [launcher],
            outputs = [out],
            mnemonic = "FslaToolOutput",
            progress_message = "Writing %s" % ctx.attr.out,
        )
    else:
        ctx.actions.run(
            executable = launcher,
            arguments = [arguments],
            inputs = ctx.files.data + [ctx.file.tool],
            outputs = [out],
            mnemonic = "FslaToolOutput",
            progress_message = "Writing %s" % ctx.attr.out,
        )
    return [DefaultInfo(files = depset([out]))]

tool_output = rule(
    implementation = _tool_output_impl,
    attrs = {
        "tool": attr.label(mandatory = True, allow_single_file = [".py"], doc = "the tree tool, run by the environment's interpreter"),
        "args_": attr.string_list(doc = "its arguments: `$(execpath LABEL)` of a file of `data`, `{out}` the output's path"),
        "data": attr.label_list(allow_files = True, doc = "the files it reads"),
        "out": attr.string(mandatory = True, doc = "the output's path in the package"),
        "stdout": attr.bool(doc = "the tool writes the file to its standard output, with no argument for it"),
        "venv": attr.label(mandatory = True, executable = True, cfg = "exec", doc = "the environment (`@fsla_env//:venv`): its launcher runs the tool"),
    },
    doc = "One file a tree tool writes on the graph's environment, from `data`.",
)
