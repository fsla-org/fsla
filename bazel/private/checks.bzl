"""THE CHECKS' RULES (bazel/checks.bzl's macros, docs/guides/build-graph.md#gates): a kernel's compiled-code check (`kernel_check`,
warpline's manifest of the kernel's own units, judged against the declarations its arguments generate, and the summary) and a
library check's test (`library_verdict_test`, a verdict the library's rule captured)."""

load("@fsla_devtools//bazel:defs.bzl", "PythonStdlibInfo", "python_inputs")
load("@warpline//:defs.bzl", "warpline_check_actions")
load("//bazel:arms.bzl", "ArmKernelInfo")
load("//bazel:cuda.bzl", "CudaUnitInfo")
load(":common.bzl", "setting_attrs", "setting_value", "tree_transition")
load(":extension.bzl", "MANIFEST_ATTRS", "archs_transition", "manifest_toolkit")

def _kernel_check_impl(ctx):
    archs = setting_value(ctx, "_archs")
    family = ctx.attr.family[ArmKernelInfo] if ctx.attr.family else None
    stated = [json.decode(d) for d in ctx.attr.allow + ctx.attr.bounds]
    for d in stated:
        if d["where"] and not family:
            fail("%s: `where = %r` selects arms, and the kernel names no arm family" % (ctx.label, d["where"]))
        for field in d["where"]:
            if field not in family.key:
                fail("%s: `where` selects on %r, which is not a field of %s's key %s" % (ctx.label, field, family.family, family.key))

    #: THE DECLARATIONS, written from the arguments: every arm's exact pattern present once, every kernel the sources define present, each
    #: allowance and bound over the arms it selects, fsla's notes, strict
    declared = ctx.actions.declare_file(ctx.label.name + ".declarations.json")
    args = ctx.actions.args()
    args.add(ctx.file._script)
    args.add("--archs", ",".join(archs))
    inputs = [ctx.file._script, ctx.file._emit, ctx.file._rules] + ctx.files._kernels + ctx.files.sources
    if family:
        args.add("--rows", family.rows)
        args.add("--family", family.family)
        args.add("--kernel", family.kernel)
        args.add("--spellings", family.spellings or "{}")
        inputs.append(family.rows)
    args.add_all(ctx.attr.allow, before_each = "--allow")
    args.add_all(ctx.attr.bounds, before_each = "--bound")
    args.add_all(ctx.files.sources, before_each = "--source")
    args.add("--rules", ctx.file._rules)
    args.add("--out", declared)
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [args],
        inputs = python_inputs(ctx.attr._python, inputs),
        outputs = [declared],
        mnemonic = "FslaKernelDeclarations",
        progress_message = "Writing %{label}'s declarations",
    )

    #: THE KERNEL'S UNITS ALONE: its family's arms (a directory a built architecture) and its package's hand units, a manifest each
    infos = [dep[CudaUnitInfo] for dep in ctx.attr.units + ([ctx.attr.arm_set] if ctx.attr.arm_set else [])]
    units = depset(transitive = [i.units for i in infos]).to_list()
    directories = depset(transitive = [i.directories for i in infos]).to_list()
    toolkit = manifest_toolkit(ctx)
    checked = [warpline_check_actions(
        ctx,
        name = "%s.sm_%s" % (ctx.label.name.removesuffix(".txt"), arch),
        binaries = [unit.object for unit in units],
        unit_notices = {unit.object: [unit.report] for unit in units},
        binary_directories = [struct(units = d.objects, notices = d.reports) for d in directories],
        declarations = declared,
        arch = "sm_" + arch,
        toolkit = toolkit,
        summary = True,
    ) for arch in archs]
    return [
        DefaultInfo(files = depset([c.summary for c in checked])),
        OutputGroupInfo(
            manifest = depset([c.manifest for c in checked]),
            declarations = depset([declared]),
            passed = depset([c.report for c in checked]),
        ),
    ]

kernel_check = rule(
    implementation = _kernel_check_impl,
    cfg = archs_transition,
    attrs = setting_attrs() | MANIFEST_ATTRS | {
        "family": attr.label(providers = [ArmKernelInfo], doc = "the kernel's arm family's kernel (`kernel_arms`'s `<name>_kernel`), or none"),
        "arm_set": attr.label(providers = [CudaUnitInfo], doc = "the family's arm units (`kernel_arms`'s `<name>_arm_set`), as the library links them"),
        "units": attr.label_list(providers = [CudaUnitInfo], cfg = tree_transition, doc = "the package's hand units, as the library links them"),
        "sources": attr.label_list(allow_files = True, doc = "the kernel's sources: each kernel they define is present"),
        "allow": attr.string_list(doc = "the allowances (`allow`), each as JSON"),
        "bounds": attr.string_list(doc = "the bounds (`bound`), each as JSON"),
        "_script": attr.label(default = "//bazel:kernel_declarations.py", allow_single_file = True),
        "_emit": attr.label(default = "//bazel:arm_emit.py", allow_single_file = True),
        "_kernels": attr.label(default = "//tools:kernels.py", allow_single_file = True),
        "_rules": attr.label(default = "//bazel:checker_guidance.json", allow_single_file = True),
        "_allowlist_function_transition": attr.label(default = "@bazel_tools//tools/allowlists/function_transition_allowlist"),
    },
    doc = "A kernel's compiled-code check: its declarations from its arguments, warpline's manifest of its own units for each built " +
          "architecture and THE SUMMARY (its default output, written and printed refused or not); the output groups `manifest`, " +
          "`declarations` and `passed` (warpline's comparison, which exists only where nothing was refused).",
)

_VERDICT = """#!/bin/bash
exec {python} {script} {verdicts}
"""

def _library_verdict_test_impl(ctx):
    verdicts = ctx.attr.library[OutputGroupInfo][ctx.attr.check].to_list()
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    ctx.actions.write(script, _VERDICT.format(
        python = ctx.file._python.short_path,
        script = ctx.file._verdicts.short_path,
        verdicts = " ".join([f.short_path for f in verdicts]),
    ), is_executable = True)
    #: the interpreter's files beside its binary, so the test has them wherever it runs
    runfiles = ctx.runfiles(files = [ctx.file._verdicts, ctx.file._python] + verdicts, transitive_files = ctx.attr._python[PythonStdlibInfo].files)
    return [DefaultInfo(executable = script, runfiles = runfiles)]

library_verdict_test = rule(
    implementation = _library_verdict_test_impl,
    test = True,
    attrs = {
        "library": attr.label(mandatory = True, doc = "the library (`fsla_extension`) whose captured verdict is read"),
        "check": attr.string(mandatory = True, doc = "the verdict's output group: `closed_world`, `arms` or `build_rules`"),
        "_verdicts": attr.label(default = "//bazel:verdicts.py", allow_single_file = True),
        "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, cfg = "exec", providers = [PythonStdlibInfo]),
    },
    doc = "A library check's test: the verdict the library's rule captured (bazel/verdicts.py), read straight from its output group.",
)
