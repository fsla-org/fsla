"""A LIBRARY'S FILES WITH EVERYTHING IT IMPORTS (`runfiles_files`): the files of a Python library and of the libraries it depends on,
as one target's files, for a test tier that copies the files of its `data` (a library target's own files are its sources alone)."""

def _runfiles_files_impl(ctx):
    files = depset(transitive = [d[DefaultInfo].files for d in ctx.attr.deps] + [d[DefaultInfo].default_runfiles.files for d in ctx.attr.deps])
    return [DefaultInfo(files = files)]

runfiles_files = rule(
    implementation = _runfiles_files_impl,
    attrs = {"deps": attr.label_list(mandatory = True, doc = "the libraries whose files, and their dependencies', the target holds")},
    doc = "The files of libraries and of everything they depend on.",
)
