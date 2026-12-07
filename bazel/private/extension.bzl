"""THE LIBRARY: `fsla_cu13/_C.abi3.so` linked by the pinned mold for the architectures `--//:archs` names
(`archs_transition`), beside its build record and its static manifest (`fsla_extension`, docs/guides/build-graph.md#compile). ITS
CHECKS ARE TESTS, none an action of its build (bazel/checks.bzl's `library_checks`, docs/guides/build-graph.md#gates): the rule
makes what each reads -- the manifest and the declarations warpline's comparison judges, and three captured verdicts."""

load("//bazel:arms.bzl", "ARM_FAMILIES")
load("//bazel:cuda.bzl", "CudaUnitInfo")
load("@fsla_devtools//bazel:defs.bzl", "python_inputs", _environment = "environment")
load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load("@rules_cc//cc:find_cc_toolchain.bzl", "find_cc_toolchain", "use_cc_toolchain")
load("@warpline//:defs.bzl", "WARPLINE_CHECK_ATTRS", "warpline_check_actions")
load(":common.bzl", "VENV_ATTRS", "cuda_settings", "parameters", "setting_attrs", "setting_value", "tree_transition")

def _archs_transition_impl(settings, _attr):
    return cuda_settings(settings[str(Label("//:archs"))])

archs_transition = transition(
    implementation = _archs_transition_impl,
    inputs = [str(Label("//:archs"))],
    outputs = [str(Label("//bazel:cuda_archs"))],
)

#: the libraries the extension links by path: torch's two, the CUDA runtime and the driver's stub (the real driver at
#: load); each NEEDED by its soname, and no search path written
_CUDA_LINKED = ("libcudart.so.13", "libcuda.so")

_INSTALL = """\
#!/bin/bash
# the graph's library stays a build output (`.bazel/bin/fsla_cu13/`, which the checkout's venv imports from, and which
# the wheels, the tools and the box's copy read): nothing a commit does not hold is written into the source tree. What
# is written is the build's generated headers, where the tools that compile the tree's units read them (build/generated,
# ignored: tools/life_ranges.py): copies, never links into Bazel's output tree, each through a temporary file renamed
# into place, so a reader never sees half a header
set -euo pipefail
: "${{BUILD_WORKSPACE_DIRECTORY:?run through bazel run}}"
generated="$BUILD_WORKSPACE_DIRECTORY/build/generated"
mkdir -p "$generated"
for f in {headers}; do
  to="$generated/$(basename "$f")"
  install -m 0644 "$f" "$to.graph" && mv -f "$to.graph" "$to"
done
echo "the library is .bazel/bin/fsla_cu13/_C.abi3.so; installed the build's generated headers from the graph"
"""

def _linked(ctx):
    """Every target the library links: the shared ones (`deps`) and the scope's own (`scoped_deps`)."""
    return ctx.attr.deps + ctx.attr.scoped_deps

def _link(ctx, so):
    """Link `deps` into the shared library `so`: mold, torch's libraries and the CUDA runtime by path, each NEEDED by
    its soname."""
    cc_toolchain = find_cc_toolchain(ctx)
    features = cc_common.configure_features(
        ctx = ctx,
        cc_toolchain = cc_toolchain,
        requested_features = ctx.features,
        unsupported_features = ctx.disabled_features,
    )
    ld = [f for f in ctx.files._linker if f.basename == "ld.mold"][0]
    linked = ctx.files.shared_libraries + [f for f in ctx.files._runtime_libs if f.basename in _CUDA_LINKED]
    if len(linked) != len(ctx.files.shared_libraries) + len(_CUDA_LINKED):
        fail("the CUDA runtime's files lack one of %s" % (_CUDA_LINKED,))
    cc_common.link(
        actions = ctx.actions,
        feature_configuration = features,
        cc_toolchain = cc_toolchain,
        linking_contexts = [dep[CcInfo].linking_context for dep in _linked(ctx)],
        name = ctx.label.name,
        output_type = "dynamic_library",
        main_output = so,
        user_link_flags = ["-B" + ld.dirname + "/", "-fuse-ld=mold"] + [f.path for f in linked],
        additional_inputs = ctx.files._linker + linked,
    )

def _gated(ctx):
    """What the library's units state for the gate, from `deps`: the ptxas report of every unit it links (the build's notices), and each
    built architecture's declarations file (`bazel/gate_declarations.py`: the declarations beside the kernels, the arm families', each
    arm's pattern and each source kernel as a presence, fsla's notes, strict). A declaration with no
    architecture attaches to every one the build carries."""
    infos = [dep[CudaUnitInfo] for dep in _linked(ctx) if CudaUnitInfo in dep]
    reports = [unit.report for unit in depset(transitive = [i.units for i in infos]).to_list()]
    #: an arm family's reports are a directory, a file an arm (bazel/cuda.bzl's `cuda_arm_units`)
    reports += [d.reports for d in depset(transitive = [i.directories for i in infos]).to_list()]
    archs = ["sm_" + a for a in setting_value(ctx, "_archs")]
    stated = {arch: [] for arch in archs}
    for d in depset(transitive = [i.declarations for i in infos]).to_list():
        for arch in ([d.arch] if d.arch else archs):
            if arch in stated:
                stated[arch].append({"kernel": d.kernel, "rule": d.rule, "allow": d.allow, "reason": d.reason})
    stated_file = ctx.actions.declare_file(ctx.label.name + "_declarations_stated.json")
    ctx.actions.write(stated_file, json.encode_indent({"architectures": stated}) + "\n")
    #: an arm family whose arms the build computes (`arm_declarations`) wrote its declarations and arms as files
    files = depset(transitive = [i.declaration_files for i in infos]).to_list()
    declared = {arch: ctx.actions.declare_file("%s_%s.declarations.json" % (ctx.label.name, arch)) for arch in archs}
    args = ctx.actions.args()
    args.add(ctx.file._gate_declarations)
    args.add("--stated", stated_file)
    args.add_all(files, before_each = "--file")
    args.add("--rules", ctx.file._rules)
    args.add_all(["%s=%s" % (arch, f.path) for arch, f in declared.items()], before_each = "--out")
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [args],
        inputs = python_inputs(ctx.attr._python, [stated_file, ctx.file._gate_declarations, ctx.file._rules] + files + ctx.files._gate_sources),
        outputs = declared.values(),
        mnemonic = "FslaDeclarations",
        progress_message = "Writing the SASS gate's declarations for %{label}",
    )
    return declared, reports

def _static_manifests(ctx, stem):
    """THE STATIC MANIFEST (docs/guides/ptxas-signatures.md) of the library's units: warpline's (`warpline_check_actions`) once a
    built architecture, on the graph's disassemblers. IT IS READ A UNIT AT A TIME: each unit's object is an
    action of its own (`binaries`, its own ptxas report its notices; an arm family's directory a manifest a file,
    `binary_directories`), the units in parallel and a change to one unit re-reading that unit alone, then the one cheap merge. THE
    COMPARISON IS A TEST, not the build's (`library_checks`' `<library>_sass`: warpline's `warpline_compare_test` over this manifest and the
    architecture's declarations file, `_gated`: fsla's declarations, its arms and source kernels as presences, its notes, strict),
    so the library builds whatever the checker finds. warpline's own comparison action stands beside it, an output of nothing the
    library hands over: only what ships asks for its report (`passed`, the wheels'). Returns the manifests
    (`<stem>.<arch>.manifest.json`) and the declarations files, each by its architecture, and the comparisons' reports."""
    declared, _ = _gated(ctx)
    toolkit = [ctx.file._cuobjdump, ctx.file._nvdisasm, ctx.file._cuxxfilt]
    units = depset(transitive = [dep[CudaUnitInfo].units for dep in _linked(ctx) if CudaUnitInfo in dep]).to_list()
    directories = _directories(ctx)
    checks = {arch: warpline_check_actions(
        ctx,
        name = "%s.%s" % (stem, arch),
        binaries = [unit.object for unit in units],
        unit_notices = {unit.object: [unit.report] for unit in units},
        #: an arm family's units, a manifest a file of its directory, each its own action
        binary_directories = [struct(units = d.objects, notices = d.reports) for d in directories],
        declarations = declared[arch],
        arch = arch,
        toolkit = toolkit,
    ) for arch in sorted(declared)}
    return {arch: c.manifest for arch, c in checks.items()}, declared, [c.report for c in checks.values()]

def _directories(ctx):
    """The arm families' units the library links, each struct(family, sources, reports, objects, sass) of directories (bazel/cuda.bzl's
    `cuda_arm_units`)."""
    return depset(transitive = [dep[CudaUnitInfo].directories for dep in _linked(ctx) if CudaUnitInfo in dep]).to_list()

def _units(ctx):
    """The units the library links, each struct(source, report, object, sass) (bazel/cuda.bzl)."""
    return depset(transitive = [dep[CudaUnitInfo].units for dep in _linked(ctx) if CudaUnitInfo in dep]).to_list()

#: A CHECK'S VERDICT, CAPTURED: the command's output and its exit status (the last line, `exit <status>`) written to the verdict's
#: file, the action succeeding whatever the check found. A check of the library is judged by a test that reads its verdict
#: (`bazel/verdicts.py`, `library_checks`), never by the library's build: the library builds whenever its code compiles
_CAPTURE = 'out="$1"; shift; "$@" > "$out" 2>&1; echo "exit $?" >> "$out"'

def _captured(ctx, out, command, **kwargs):
    """The action that runs `command` (words and Files) and captures its verdict in `out` (`_CAPTURE`)."""
    args = ctx.actions.args()
    args.add(out)
    args.add_all(command)
    ctx.actions.run_shell(outputs = [out], arguments = [args], command = _CAPTURE, **kwargs)
    return out

#: CLOSED-WORLD RULE 2 on the library's units: no PTX image in any (each unit's object, each file of an arm family's directory)
_PTX = """\
cuobjdump="$1"; shift
status=0; units=0
for held in "$@"; do
  if [ -d "$held" ]; then set -- "$held"/*; else set -- "$held"; fi
  for unit in "$@"; do
    units=$((units + 1))
    listed="$("$cuobjdump" --list-ptx "$unit" 2>/dev/null || true)"
    if printf '%s\\n' "$listed" | grep '^PTX file'; then
      echo "RED  rule 2: $unit carries the PTX image(s) above -- a binary carries cubins alone (docs/guides/building.md#what-the-build-checks)"
      status=1
    fi
  done
done
[ $status -eq 0 ] && echo "rule 2: no PTX image in any of the $units units, the binary carries cubins alone"
exit $status
"""

def _closed_world(ctx, stem):
    """CLOSED-WORLD RULE 2 (no PTX image a driver could just-in-time compile for an architecture nobody measured: `cuobjdump --list-ptx`
    lists none) on every unit the library links, its verdict captured (`<stem>.txt`)."""
    held = [unit.object for unit in _units(ctx)] + [d.objects for d in _directories(ctx)]
    return _captured(
        ctx,
        ctx.actions.declare_file(stem + ".txt"),
        ["bash", "-c", _PTX, "rule2", ctx.file._cuobjdump] + held,
        inputs = held + [ctx.file._cuobjdump],
        mnemonic = "FslaClosedWorld",
        progress_message = "Closed-world rule 2 on %{label}'s units",
    )

#: the SASS gate's inputs, every library rule's: warpline's check (`WARPLINE_CHECK_ATTRS`), the graph's disassemblers, and what the
#: declarations are written from
_SASS_GATE_ATTRS = WARPLINE_CHECK_ATTRS | {
    "_gate_declarations": attr.label(default = "//bazel:gate_declarations.py", allow_single_file = True),
    "_gate_sources": attr.label(default = "//bazel:gate_sources"),
    "_rules": attr.label(default = "//bazel:checker_guidance.json", allow_single_file = True),
    "_cuobjdump": attr.label(default = "@cuda_tools//:bin/cuobjdump", allow_single_file = True, cfg = "exec"),
    "_nvdisasm": attr.label(default = "@cuda_tools//:bin/nvdisasm", allow_single_file = True, cfg = "exec"),
    "_cuxxfilt": attr.label(default = "@cuda_tools//:bin/cu++filt", allow_single_file = True, cfg = "exec"),
    "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, cfg = "exec"),
}

def _extension_impl(ctx):
    so = ctx.actions.declare_file("fsla_cu13/_C.abi3.so")
    _link(ctx, so)

    #: THE RECORD (bazel/record.py), and THE BUILD'S RULES 1, 3 AND 5 on the same statements, their verdict captured
    record = ctx.actions.declare_file("fsla_cu13/_build_config.py")
    tables = {f.basename.removesuffix("_arms.py"): f for f in ctx.files._headers if f.basename.endswith("_arms.py")}
    ptxas = ctx.file._ptxas

    def stated(mode, out):
        args = ctx.actions.args()
        args.add(ctx.file._record)
        args.add(mode, out)
        args.add("--pin", ctx.file._toolkit_pin)
        args.add("--ptxas", ptxas)
        args.add("--cuobjdump", ctx.file._cuobjdump)
        args.add("--nvdisasm", ctx.file._nvdisasm)
        args.add("--torch", ctx.attr.torch)
        args.add("--torch-cuda", ctx.attr.torch_cuda)
        args.add("--cxx11-abi", str(ctx.attr.cxx11_abi))
        for family in ARM_FAMILIES:
            args.add("--table", "%s=%s" % (family, tables[family].path))
        parameters(ctx, args)
        return args

    record_inputs = python_inputs(ctx.attr._python, ctx.files._record_sources + ctx.files._sources + tables.values() + [ctx.file._record, ctx.file._toolkit_pin, ptxas, ctx.file._cuobjdump, ctx.file._nvdisasm])
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [stated("--out", record)],
        inputs = record_inputs,
        outputs = [record],
        mnemonic = "FslaRecord",
        progress_message = "Writing the build's record",
    )
    rules_verdict = ctx.actions.declare_file("fsla_cu13/checks/build_rules.txt")
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [stated("--rules", rules_verdict)],
        inputs = record_inputs,
        outputs = [rules_verdict],
        mnemonic = "FslaBuildRules",
        progress_message = "The build's rules 1, 3 and 5 on %{label}",
    )

    #: THE CHECKS OF THE BINARY, none of them the build's: the static manifest a test compares (warpline's), and three captured
    #: verdicts a test reads -- rule 2, and the arm table with its coverage sweep (the binary asked what it carries). Each variant
    #: has its own: the stamped variant's manifest is judged by its own declarations (`--//:stamped`: the arm families'
    #: `stamped_declarations` in place of the shipped counts its fence moves, docs/specs/measurement/stamps.md)
    manifests, declared, reports = _static_manifests(ctx, "fsla_cu13/sass_gate")
    ptx_verdict = _closed_world(ctx, "fsla_cu13/checks/closed_world")
    headers = {family: [f for f in ctx.files._headers if f.basename == "%s_selection.inc" % family][0] for family in ARM_FAMILIES}
    stub = [f for f in ctx.files._runtime_libs if f.path.endswith("stubs/libcuda.so")][0]
    #: the environment's interpreter: its launcher, a tool of the action, its runfiles staged beside it
    env = _environment(ctx, ctx.attr._venv)
    arm_verdicts = [_captured(
        ctx,
        ctx.actions.declare_file("fsla_cu13/checks/arms.%s.txt" % family),
        [ctx.file._python, ctx.file._arm_gate, "--so", so, "--family", family, "--header", headers[family], "--table", tables[family], "--python", env.launcher, "--driver-stub", stub],
        inputs = python_inputs(ctx.attr._python, ctx.files._sources + [so, stub, ctx.file._arm_gate, headers[family], tables[family], env.key]),
        tools = [env.tool],
        mnemonic = "FslaArmGate",
        progress_message = "The %s arm table and its coverage sweep on %%{label}'s library" % family,
    ) for family in ARM_FAMILIES]

    #: WHAT SHIPS ASKS FOR EVERY CHECK (the wheels', bazel/private/wheels.bzl): one file that exists only where each captured verdict
    #: held and warpline's comparison of each architecture refused nothing -- an output the library's own build never asks for
    captured = [ptx_verdict, rules_verdict] + arm_verdicts
    passed = ctx.actions.declare_file("fsla_cu13/checks/passed.txt")
    held = ctx.actions.args()
    held.add(passed)
    held.add(ctx.file._python)
    held.add(ctx.file._verdicts)
    held.add_all(captured)
    ctx.actions.run_shell(
        inputs = python_inputs(ctx.attr._python, [ctx.file._verdicts] + captured + reports),
        outputs = [passed],
        arguments = [held],
        command = 'out="$1"; shift; "$@" > "$out" || { cat "$out"; exit 1; }',
        mnemonic = "FslaChecksPassed",
        progress_message = "Every check of %{label} held",
    )

    install = ctx.actions.declare_file(ctx.label.name + "_install.sh")
    installed = [f for f in ctx.files._headers if f.extension in ("inc", "py")]
    ctx.actions.write(install, _INSTALL.format(headers = " ".join([f.short_path for f in installed])), is_executable = True)
    groups = {
        #: THE STATIC MANIFEST of each built architecture (warpline's, docs/guides/ptxas-signatures.md): `//:static_manifest`
        "manifest": depset(manifests.values()),
        #: what `library_checks`' tests read: each captured verdict, and an architecture's manifest and declarations
        "closed_world": depset([ptx_verdict]),
        "arms": depset(arm_verdicts),
        "build_rules": depset([rules_verdict]),
        "passed": depset([passed]),
    }
    for arch in manifests:
        groups["manifest_" + arch] = depset([manifests[arch]])
        groups["declarations_" + arch] = depset([declared[arch]])
    return [
        DefaultInfo(files = depset([so, record]), executable = install,
                    runfiles = ctx.runfiles(files = [so, record] + installed)),
        OutputGroupInfo(**groups),
        #: the units it links, for the census (`ratify_census`)
        CudaUnitInfo(
            units = depset(transitive = [dep[CudaUnitInfo].units for dep in _linked(ctx) if CudaUnitInfo in dep]),
            directories = depset(transitive = [dep[CudaUnitInfo].directories for dep in _linked(ctx) if CudaUnitInfo in dep]),
            declarations = depset(transitive = [dep[CudaUnitInfo].declarations for dep in _linked(ctx) if CudaUnitInfo in dep]),
            declaration_files = depset(transitive = [dep[CudaUnitInfo].declaration_files for dep in _linked(ctx) if CudaUnitInfo in dep]),
        ),
    ]

fsla_extension = rule(
    implementation = _extension_impl,
    cfg = archs_transition,
    executable = True,
    fragments = ["cpp"],
    toolchains = use_cc_toolchain(),
    attrs = setting_attrs() | _SASS_GATE_ATTRS | VENV_ATTRS | {
        "deps": attr.label_list(providers = [CcInfo], cfg = tree_transition, doc = "the units that read neither the contract nor a selection header: the tree's own scope's, so the tree's own library and the distributed one link the same objects"),
        "scoped_deps": attr.label_list(providers = [CcInfo], doc = "what the build's scope (`--//:distributed`) decides: the units that read the contract or a selection header, and each family's declarations and arm set"),
        "shared_libraries": attr.label_list(allow_files = [".so"], doc = "torch's libraries the extension links"),
        "torch": attr.string(mandatory = True, doc = "the lock's torch version (the committed bazel/flags.bzl's TORCH)"),
        "torch_cuda": attr.string(mandatory = True, doc = "the CUDA release the environment's torch was built for"),
        "cxx11_abi": attr.bool(mandatory = True, doc = "the environment's torch ABI flag"),
        "_linker": attr.label(default = "@mold//:linker"),
        "_ptxas": attr.label(default = "@cuda_tools//:bin/ptxas", allow_single_file = True),
        "_runtime_libs": attr.label(default = "@cuda_tools//:runtime_libs"),
        "_record": attr.label(default = "//bazel:record.py", allow_single_file = True),
        "_record_sources": attr.label(default = "//bazel:record_sources"),
        #: THE TOOLCHAIN: fsla-devtools' CUDA toolkit pin, whose version texts rule 1 holds the graph's tools to
        "_toolkit_pin": attr.label(default = "@fsla_devtools//pins:cuda_toolkit_pin.json", allow_single_file = True),
        "_sources": attr.label(default = "//bazel:generator_sources"),
        "_arm_gate": attr.label(default = "//bazel:gates.py", allow_single_file = True),
        "_verdicts": attr.label(default = "//bazel:verdicts.py", allow_single_file = True),
        "_headers": attr.label(default = "//csrc/fsla:generated"),
        "_cc_toolchain": attr.label(default = "@rules_cc//cc:current_cc_toolchain"),
        "_allowlist_function_transition": attr.label(default = "@bazel_tools//tools/allowlists/function_transition_allowlist"),
    },
    doc = "The extension `fsla_cu13/_C.abi3.so` and its build record, left in the graph's output (`.bazel/bin`); `bazel run` copies the generated headers.",
)
