"""A KERNEL'S ARMS, DECLARED IN STARLARK AND INSTANTIATED BY THE GRAPH (docs/guides/build-graph.md#arms).

A kernel's implementation for an architecture's family declares its arms: the arm's key (the fields that make one instantiation)
and its kernel and declarations, beside its sources. Its arms are what `arms_gen` evaluates the implementation's matcher (its launch
function's arm half) into over its kernel's descriptors (docs/specs/interface/descriptors.md): the rows file (`arms_file`, `{"key", "arms"}`,
in canonical order), written when the build runs. `kernel_arms` makes, for that one list:

- one translation unit per arm and per BUILT architecture (`<name>_arm_<i>_sm_<arch>`) when the kernel has per-arm units
  (`unit`), whose source is the implementation's arm header and one `<NAME>_ARM_DEFINE(i, key...)` under the arm's own selection
  guard -- an arm the build does not select is a unit that compiles to nothing, and a unit the build never compiles;
- the selection header of the build (`<name>_selection.inc`): the arms this build carries -- every row of the list, which is the arms the
  build's CONTRACT reaches (`--//:contract`, docs/guides/building.md#narrowed) -- with the arm set the host dispatches over;
- the Python table (`<name>_arms.py`): the key and the rows, which the build's gates and the measurement read;
- when the implementation states its kernel (`kernel`), its KERNEL (`<name>_kernel`, `ArmKernelInfo`): the rows file, the key and the
  arm's kernel pattern, from which the kernel's checks (bazel/checks.bzl's `kernel_checks`) generate each arm's exact pattern and the
  allowances and bounds its arguments state over the arms they select (docs/guides/build-graph.md#declarations).

A kernel states `impls`, the families it is implemented for. A kernel with none takes no key, no rows, no unit and no kernel: its
selection names no arm and its table no row, and its op refuses every call by name (`fsla.ops._ext.KernelNotBuilt`).

`KERNELS` is the registry of the kernels a build ships an implementation of: its tables, its gates and its census parameters are made
for each of them, and a kernel joins by being named there once an implementation of it is built.
"""

load("@bazel_skylib//rules:common_settings.bzl", "BuildSettingInfo")
load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load("@rules_cc//cc:find_cc_toolchain.bzl", "use_cc_toolchain")
load(":cuda.bzl", "CudaUnitInfo", "arm_subset", "cuda_arm_units", "kernel_pattern")
load("@fsla_devtools//bazel:defs.bzl", "python_inputs")
load("//bazel/private:common.bzl", "rows_file", "tree_transition")

#: THE KERNELS A BUILD SHIPS AN IMPLEMENTATION OF, each `kernel_arms`'d in `csrc/fsla/BUILD.bazel` with its declaration beside its
#: implementation (`csrc/fsla/src/<kernel>/<family>/`): the build rules read this list and no other.
KERNELS = ["carry", "carry_backward_plan", "carry_backward_read", "carry_backward_write", "carry_plan", "decode", "intra", "intra_backward", "produce_decode", "produce_prefill", "produce_prefill_backward", "readout", "readout_backward"]

#: The provider reads the same generated tables in timing bundles and numerical instruments.
ARM_TABLES = {Label("//csrc/fsla:%s_table" % family): "build/generated/%s_arms.py" % family for family in KERNELS}

#: THE MATCHERS THE BUILD HOLDS, each with the kernel registries whose descriptors it reads (`hardware/kernels/<kernel>`,
#: docs/specs/interface/descriptors.md): `arms_gen` evaluates
#: the matcher over those kernels' contexts (`//hardware:contexts.<family>_<kernel>`: the contract's and the contexts of the owed
#: descriptors that do not wait on the family) into the family's rows (`//csrc/fsla:<family>_arm_plan`). A kernel's implementation
#: brings its matcher with it (`csrc/fsla/src/<kernel>/<family>/`), and its entry here
CONTRACT_FAMILIES = {
    "carry_backward_plan": ["prefill_backward"],
    "carry_backward_read": ["prefill_backward"],
    "carry_backward_write": ["prefill_backward"],
    "intra_backward": ["prefill_backward"],
    "produce_prefill_backward": ["produce_prefill_backward"],
    "readout_backward": ["prefill_backward"],
    "carry": ["prefill"],
    "carry_plan": ["prefill"],
    "decode": ["decode"],
    "intra": ["prefill"],
    "produce_decode": ["produce_decode"],
    "produce_prefill": ["produce_prefill"],
    "readout": ["prefill"],
}

#: the tool every family's generated files come from (bazel/arm_emit.py), and the interpreter that runs it
_EMIT_ATTRS = {
    "_script": attr.label(default = "//bazel:arm_emit.py", allow_single_file = True),
    "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, cfg = "exec"),
}

def _emit(ctx, what, rows, out, args = [], progress = None):
    """Run the emitter (`what`: selection, table or declarations) over the family's rows file, writing `out`."""
    arguments = ctx.actions.args()
    arguments.add(ctx.file._script)
    arguments.add(what)
    if rows:
        arguments.add("--rows", rows)
    arguments.add("--family", ctx.attr.family)
    arguments.add_all(args)
    arguments.add("--out", out)
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [arguments],
        inputs = python_inputs(ctx.attr._python, ([rows] if rows else []) + [ctx.file._script]),
        outputs = [out],
        mnemonic = "FslaArm" + what.capitalize(),
        progress_message = progress or ("Writing %s's arm " + what),
    )

#: A KERNEL'S ARMS' KERNEL as its checks read it (`kernel_arms` with `kernel`): what generates each arm's exact pattern
ArmKernelInfo = provider(
    doc = "An arm family's kernel: its rows file, key, kernel pattern and type spellings, from which bazel/kernel_declarations.py writes " +
          "each arm's exact pattern and expands an allowance or a bound over the arms it selects.",
    fields = {
        "family": "the family's name",
        "rows": "the rows file (`arms_gen`'s, `{\"key\", \"arms\"}`)",
        "key": "the fields of a row, in order",
        "kernel": "the arm's kernel pattern (`cuda.bzl`'s `kernel_pattern`), `@field@` a template argument",
        "spellings": "JSON: each key field whose template argument is a type, its spellings by value (\"\" for none)",
    },
)

def _arm_kernel_impl(ctx):
    return [ArmKernelInfo(family = ctx.attr.family, rows = rows_file(ctx), key = ctx.attr.key, kernel = ctx.attr.kernel, spellings = ctx.attr.spellings)]

arm_kernel = rule(
    implementation = _arm_kernel_impl,
    attrs = {
        "family": attr.string(mandatory = True),
        "rows": attr.label(mandatory = True, allow_files = True, doc = "the family's rows file"),
        "key": attr.string_list(mandatory = True, doc = "the fields of a row, in order"),
        "kernel": attr.string(mandatory = True, doc = "the arm's kernel pattern (`cuda.bzl`'s `kernel_pattern`)"),
        "spellings": attr.string(doc = "JSON: the spelling of each key field whose template argument is a type, by value"),
    },
    provides = [ArmKernelInfo],
    doc = "One arm family's kernel as its checks read it (`kernel_checks`): the rows, the key and the pattern each arm's exact name is made from.",
)

def _selection_impl(ctx):
    header = ctx.actions.declare_file("%s/%s_selection.inc" % (ctx.attr.dir, ctx.attr.family))
    args = ["--selected=" + ",".join(ctx.attr.selected)]
    _emit(ctx, "selection", rows_file(ctx) if ctx.attr.rows else None, header, ["--includer", ctx.attr.includer] + args, "Writing %s's arm selection")
    return [DefaultInfo(files = depset([header]))]

arm_selection = rule(
    implementation = _selection_impl,
    attrs = _EMIT_ATTRS | {
        "family": attr.string(mandatory = True),
        "rows": attr.label(allow_files = True, doc = "the family's rows file; none for a kernel with no implementation (no key, no row)"),
        "includer": attr.string(mandatory = True, doc = "who includes the header, for its own comment"),
        "selected": attr.string_list(default = ["all"], doc = "the arms the header names: every row of the rows file (`all`), which is the arms the build's contract reaches, or a fixed selection of indices (a probe's)"),
        "dir": attr.string(default = "generated", doc = "the directory the header is written to, in the package"),
    },
    doc = "The selection header of one arm family for one build: the arms it carries, and the arm set the host dispatches over.",
)

def _table_impl(ctx):
    out = ctx.actions.declare_file("generated/%s_arms.py" % ctx.attr.family)
    _emit(ctx, "table", rows_file(ctx) if ctx.attr.rows else None, out, [], "Writing %s's arm table")
    return [DefaultInfo(files = depset([out]))]

arm_table = rule(
    implementation = _table_impl,
    attrs = _EMIT_ATTRS | {
        "family": attr.string(mandatory = True),
        "rows": attr.label(allow_files = True, doc = "the family's rows file; none for a kernel with no implementation (no key, no row)"),
    },
    doc = "The Python table of one arm family: its key and its rows, read by the build's gates and the measurement.",
)

def _arm_set_impl(ctx):
    archs = ctx.attr.archs_flag[BuildSettingInfo].value
    chosen = []
    for unit, where in ctx.attr.units.items():
        at = json.decode(where)
        if at["arch"] in archs:
            chosen.append(unit)
    if ctx.attr.distributed_flag[BuildSettingInfo].value:
        #: THE DISTRIBUTED LIBRARY'S: of each architecture's units, compiled once in the tree's own scope, the arms its own rows name
        parts = [arm_subset(
            ctx,
            "%s.%s" % (ctx.label.name, unit.label.name),
            unit,
            rows_file(ctx),
            [f for f in ctx.files.all_rows if f.basename.endswith("_arm_rows.json")][0],
            ctx.file._subset,
            ctx.attr._python,
        ) for unit in chosen]
        return [
            DefaultInfo(files = depset([directories.objects for directories, _ in parts])),
            cc_common.merge_cc_infos(cc_infos = [info for _, info in parts]),
            CudaUnitInfo(units = depset(), directories = depset([directories for directories, _ in parts])),
        ]
    return [
        DefaultInfo(files = depset(transitive = [unit[DefaultInfo].files for unit in chosen])),
        cc_common.merge_cc_infos(cc_infos = [unit[CcInfo] for unit in chosen]),
        CudaUnitInfo(
            units = depset(transitive = [unit[CudaUnitInfo].units for unit in chosen]),
            directories = depset(transitive = [unit[CudaUnitInfo].directories for unit in chosen]),
        ),
    ]

_arm_set = rule(
    implementation = _arm_set_impl,
    attrs = {
        "family": attr.string(mandatory = True),
        "units": attr.label_keyed_string_dict(providers = [CcInfo, CudaUnitInfo], cfg = tree_transition, doc = "each architecture's units (`cuda_arm_units`), in the tree's own scope, and its architecture (JSON)"),
        "rows": attr.label(mandatory = True, allow_files = True, doc = "the family's rows file in the build's scope: the arms this library links"),
        "all_rows": attr.label(mandatory = True, allow_files = True, cfg = tree_transition, doc = "the family's rows file in the tree's own scope: the arms the units compile"),
        "archs_flag": attr.label(default = "//:archs", providers = [BuildSettingInfo]),
        "distributed_flag": attr.label(default = "//:distributed", providers = [BuildSettingInfo]),
        "_subset": attr.label(default = "//bazel:arm_subset.py", allow_single_file = True),
        "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, cfg = "exec"),
        "_cc_toolchain": attr.label(default = "@rules_cc//cc:current_cc_toolchain"),
        "_allowlist_function_transition": attr.label(default = "@bazel_tools//tools/allowlists/function_transition_allowlist"),
    },
    fragments = ["cpp"],
    toolchains = use_cc_toolchain(),
    doc = "The arm units the build's architectures name: an architecture the build does not want is a unit it never compiles. Under " +
          "`--//:distributed`, of those units -- compiled once, for every descriptor -- the arms the distributed descriptors reach.",
)

def _arm_plan_impl(ctx):
    rows = ctx.actions.declare_file("%s_plan/%s_arm_rows.json" % (ctx.attr.family, ctx.attr.family))
    record = ctx.actions.declare_file("%s_plan/%s_selection_record.txt" % (ctx.attr.family, ctx.attr.family))
    arguments = ctx.actions.args()
    arguments.add("--family", ctx.attr.family)
    for context in ctx.files.contexts:
        arguments.add("--contexts", context)
    arguments.add("--out-dir", rows.dirname)
    ctx.actions.run(
        executable = ctx.executable._arms_gen,
        arguments = [arguments],
        inputs = ctx.files.contexts,
        outputs = [rows, record],
        mnemonic = "FslaArmPlan",
        progress_message = "Planning %s's arms" % ctx.attr.family,
    )
    return [DefaultInfo(files = depset([rows, record]))]

arm_plan = rule(
    implementation = _arm_plan_impl,
    attrs = {
        "family": attr.string(mandatory = True, doc = "the family: its matcher is evaluated by the generator"),
        "contexts": attr.label_list(mandatory = True, allow_files = True, doc = "the contexts of the kernels whose descriptors its matcher reads, a file each (`//hardware:contexts.<family>_<kernel>`)"),
        "_arms_gen": attr.label(default = "//csrc/fsla:arms_gen", executable = True, cfg = "exec"),
    },
    doc = "A family's plan: its contexts evaluated by the generator (`arms_gen`) into the family's rows file and the selection record (`<family>_plan/<family>_arm_rows.json`, `<family>_plan/<family>_selection_record.txt`).",
)

def _kernel_arms_impl(name, visibility, impls, key, includer, built_archs, arms_file, unit, kernel, spellings):
    visibility = visibility or ["//:__subpackages__"]
    unit = json.decode(unit) if unit else None
    if not impls:
        if key or arms_file or unit != None or kernel or spellings:
            fail("%s: a kernel with no implementation takes no key, rows, unit or kernel: they arrive with its implementation" % name)
        includer = "no unit: the %s kernel has no implementation" % name
    elif not key or not arms_file or not includer:
        fail("%s: an implemented kernel states its key, its rows file and the unit that includes its selection" % name)
    rows = arms_file
    arm_selection(name = name + "_selection", visibility = visibility, family = name, rows = rows, includer = includer)
    arm_table(name = name + "_table", visibility = visibility, family = name, rows = rows)
    if kernel:
        arm_kernel(
            name = name + "_kernel",
            visibility = visibility,
            family = name,
            rows = rows,
            key = list(key),
            kernel = kernel_pattern(kernel),
            spellings = spellings,
        )
    if unit == None:
        return

    #: THE ARMS' UNITS, an architecture a target: each arm of the rows file its own compile action, declared when the build runs
    #: (bazel/cuda.bzl's `cuda_arm_units`), so the rows may be the matcher's, written by the build
    units = {}
    for arch in built_archs:
        target = "%s_arms_sm_%s" % (name, arch)
        cuda_arm_units(
            name = target,
            visibility = visibility,
            rows = rows,
            family = name,
            arm_header = unit["arm_header"],
            define = unit["define"],
            archs = ["compute_%s:sm_%s" % (arch, arch)],
            copts = unit["copts"],
            deps = unit["deps"],
        )
        units[":" + target] = json.encode({"arch": arch})
    _arm_set(name = name + "_arm_set", visibility = visibility, family = name, units = units, rows = rows, all_rows = rows)

kernel_arms = macro(
    doc = """One kernel's arms: its selection header, its Python table and, when `unit` is given, one translation unit per arm and built
    architecture. `<name>_selection` and `<name>_table` are its targets, `<name>_arm_set` where it has units, `<name>_kernel` where it has
    a kernel and `<name>_arms_sm_<arch>` its units; visible to the repository's packages unless the caller says more.""",
    implementation = _kernel_arms_impl,
    attrs = {
        "impls": attr.string_list(mandatory = True, configurable = False, doc = "the architectures' families the kernel is implemented for (`hopper`, `blackwell`: the device part's `family`); empty: it has none, and takes no key, rows, unit or kernel"),
        "key": attr.string_list(configurable = False, doc = "the fields of a row, in order: the implementation's"),
        "includer": attr.string(configurable = False, doc = "who includes the selection header, for the header's comment"),
        "built_archs": attr.string_list(mandatory = True, configurable = False, doc = "the architectures the units are made for (`BUILT_ARCHS`); a build compiles those its `--//:archs` names"),
        "arms_file": attr.label(allow_files = True, configurable = False, doc = "the rows file (`{\"key\", \"arms\"}`), which `arms_gen` writes over the kernel's descriptors: the arms are known when the build runs, so a kernel's per-arm units are declared then (`cuda_arm_units`)"),
        "unit": attr.string(configurable = False, doc = "none, or JSON text of {arm_header, define, copts, deps}: the header that defines the arm macro, the macro (`<NAME>_ARM_DEFINE`) and the CUDA rule's options and dependencies"),
        "kernel": attr.string(configurable = False, doc = "none, or the arm's kernel name up to its parameter list, as the toolkit demangles it, with `@<field>@` for a template argument and `@cc@` for the architecture (`bazel/cuda.bzl`'s `kernel_pattern`): `<name>_kernel` then carries it, from which the kernel's checks (`kernel_checks`) hold the kernel's units to every arm carried once and to the allowances and bounds beside the kernel"),
        "spellings": attr.string(configurable = False, doc = "JSON text of {field: [spelling of value 0, of value 1, ...]} for each key field whose template argument is a type (`float`, `__nv_bfloat16`), a code in the key: the arm's pattern spells that argument as the type its value indexes, and the host maps the code back to the type in the arm's body"),
    },
)
