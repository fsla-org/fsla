"""THE CHECKOUT'S RUN TARGETS: a tools/dev.py command (`dev_run`)."""

load("@bazel_skylib//lib:shell.bzl", "shell")
load("@fsla_devtools//bazel:defs.bzl", _environment = "environment", _venv_line = "venv_line")
load(":common.bzl", "VENV_ATTRS")

_DEV_RUN = """\
#!/bin/bash
# a tools/dev.py command (or another tree script) as a run target (bazel/defs.bzl's dev_run): in the checkout, on the environment's interpreter,
# the environment's tools named by their resolved paths (the runfiles' links do not outlive the run)
set -euo pipefail
{venv}{resolve}cd "${{BUILD_WORKSPACE_DIRECTORY:?run through bazel run}}"
exec "$venv/bin/python3" {script} {command} "$@"
"""

def _dev_run_impl(ctx):
    resolve, words = [], [shell.quote(w) for w in ctx.attr.command]
    if ctx.attr.checkout:
        words += ["--checkout", '"$BUILD_WORKSPACE_DIRECTORY"']
    if ctx.attr.env:
        words += ["--env", '"$venv"']
    tools = []
    for i, (target, flag) in enumerate(ctx.attr.tools.items()):
        found = target[DefaultInfo].files.to_list()
        if len(found) != 1:
            fail("%s: %s names %d files, not one" % (ctx.label, target.label, len(found)))
        tools += found
        resolve.append('tool%d="$(readlink -f %s)"\n' % (i, shell.quote(found[0].short_path)))
        words += [flag, '"$tool%d"' % i]
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    env = _environment(ctx, ctx.attr._venv)
    ctx.actions.write(script, _DEV_RUN.format(script = shell.quote(ctx.attr.script), resolve = "".join(resolve), venv = _venv_line(env), command = " ".join(words)), is_executable = True)
    return [DefaultInfo(executable = script, runfiles = ctx.runfiles(files = tools).merge(env.runfiles))]

dev_run = rule(
    implementation = _dev_run_impl,
    executable = True,
    attrs = VENV_ATTRS | {
        "script": attr.string(default = "tools/dev.py", doc = "the tree's script the command runs"),
        "command": attr.string_list(default = [], doc = "the script's command and its fixed arguments"),
        "checkout": attr.bool(doc = "pass the checkout (`--checkout`, $BUILD_WORKSPACE_DIRECTORY)"),
        "env": attr.bool(doc = "pass the graph's environment, its directory in the runfiles (`--env`)"),
        "tools": attr.label_keyed_string_dict(allow_files = True, doc = "each tool and the flag that names its path"),
    },
    doc = "A tools/dev.py command run by `bazel run` in the checkout (docs/guides/build-graph.md#use): its arguments follow `--`.",
)
