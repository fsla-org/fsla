"""Expose a local wheel build to the installed-package checks without changing the checkout."""

def _qualification_wheels_impl(ctx):
    directory = ctx.getenv("FSLA_WHEEL_DIR")
    files = []
    if directory:
        manifest = ctx.path(directory).get_child("build.json")
        assets = json.decode(ctx.read(manifest))["assets"]
        if len(assets) != 2:
            fail("expected the two wheels from one build")
        for name in sorted(assets):
            if "/" in name or not name.endswith(".whl"):
                fail("expected a wheel filename")
            ctx.symlink(manifest.dirname.get_child(name), name)
            files.append(name)
        ctx.symlink(manifest, "build.json")
        files.append("build.json")
    ctx.file("BUILD.bazel", 'filegroup(name = "pair", srcs = %s, visibility = ["//visibility:public"])\n' % repr(files))

qualification_wheels = repository_rule(
    implementation = _qualification_wheels_impl,
    local = True,
    doc = "The two local archives and their manifest. The installed checks verify both digests before use.",
)
