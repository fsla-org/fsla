"""THE GRAPH'S CUDA COMPILE: nvcc from the pinned toolkit (`@cuda_tools`), its command line written here, run by the graph's own
action, which drops the headers a unit did not read from its cache key and keeps ptxas's report (docs/guides/build-graph.md#compile)."""

load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts")
load("@bazel_skylib//lib:paths.bzl", "paths")
load("@bazel_skylib//rules:common_settings.bzl", "BuildSettingInfo")
load("@bazel_tools//tools/build_defs/cc:action_names.bzl", CC_ACTION_NAMES = "ACTION_NAMES")
load("@rules_cc//cc:find_cc_toolchain.bzl", "find_cc_toolchain", "use_cc_toolchain")
load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load("@fsla_devtools//bazel:defs.bzl", "python_inputs")
load("//bazel/private:common.bzl", "cuda_specs")

CudaUnitInfo = provider(
    doc = "The units a target compiled or links, for ratify's census (bazel/defs.bzl's `ratify_census`), and what is declared beside them: the SASS gate " +
          "reads the notices of their reports and the declarations of their kernels (bazel/private/extension.bzl's `_gated`).",
    fields = {
        "units": "depset of struct(source, report, object, sass): each unit's source, nvcc's diagnostics, its object, its SASS as text",
        "directories": "depset of struct(family, sources, reports, objects, sass): an arm family's units, whose files the build knows only when it runs (`cuda_arm_units`): each a directory of the same files a unit has, a file an arm",
        "declarations": "depset of struct(arch, kernel, rule, allow, reason): the declarations stated beside the units (`declaration`), an arm family's among them",
        "declaration_files": "depset of the files an action wrote for an arm family whose rows are known only when the build runs (`arm_declarations`): the same declarations and arms as JSON, merged by the gate",
    },
)

#: THE COMPILE'S DECLARED SIZE (docs/guides/building.md#compile-ledger), which the server's scheduler reads (`resource_set`): a cicc's measured
#: peak by what its unit parses -- torch's extension header (2.86-2.92 GB) or no torch header (0.19-0.33 GB), rounded up -- one cicc, and one CPU,
#: a `-gencode` target (`--threads` the architecture count), and the compile's driver beside them
CICC_PEAK_MB = {"torch": 3000, "torch_free": 400}
DRIVER_MB = 100

#: the most architectures one unit compiles: `resource_set` takes a top-level function, never a closure, so one is written a count
MAX_ARCHS = 3

#: the include root of torch's headers (`//bazel:torch_headers`): a unit that sees it parses the extension header
_TORCH_INCLUDE = "site-packages/torch/include"

def compile_size(parses_torch, archs):
    """A compile's CPUs and memory in MB: `archs` cicc at the ledger's peak, and the driver."""
    if archs < 1 or archs > MAX_ARCHS:
        fail("a unit compiles 1 to %d architectures at once, not %d (MAX_ARCHS)" % (MAX_ARCHS, archs))
    return struct(cpu = archs, memory = archs * CICC_PEAK_MB["torch" if parses_torch else "torch_free"] + DRIVER_MB)

def _size(parses_torch, archs):
    size = compile_size(parses_torch, archs)
    return {"cpu": size.cpu, "memory": size.memory}

def _torch_1(_os, _inputs_size):
    return _size(True, 1)

def _torch_2(_os, _inputs_size):
    return _size(True, 2)

def _torch_3(_os, _inputs_size):
    return _size(True, 3)

def _bare_1(_os, _inputs_size):
    return _size(False, 1)

def _bare_2(_os, _inputs_size):
    return _size(False, 2)

def _bare_3(_os, _inputs_size):
    return _size(False, 3)

_RESOURCE_SETS = {
    (True, 1): _torch_1,
    (True, 2): _torch_2,
    (True, 3): _torch_3,
    (False, 1): _bare_1,
    (False, 2): _bare_2,
    (False, 3): _bare_3,
}

#: THE SAME SIZE TO A REMOTE EXECUTOR: an exec group a size (`_RESOURCE_SETS`'s keys), whose exec properties every unit
#: carries (`cuda_unit`) -- `EstimatedCPU` and `EstimatedMemory` (docs/guides/build-graph.md#remote), from
#: `compile_size` as the local scheduler's are -- and a compile runs in its own size's group, so one declaration sizes it
#: on a desk and on an executor
def _group(parses_torch, archs):
    return "%s_%d" % ("torch" if parses_torch else "bare", archs)

_EXEC_PROPERTIES = {
    "%s.%s" % (_group(torch, archs), key): value
    for torch, archs in _RESOURCE_SETS
    for key, value in (
        ("EstimatedCPU", str(compile_size(torch, archs).cpu)),
        ("EstimatedMemory", "%dMB" % compile_size(torch, archs).memory),
    )
}

def declaration(kernel, rule, allow, reason, arch = None):
    """A declaration of a kernel's findings, stated beside the unit that compiles it (`cuda_unit(declarations = [...])`): the checker's form,
    `kernel` a regex over the kernel's demangled name, `rule` a rule of the checker or a notice rule of the checker's ledger, `allow` the count
    the kernel may keep (a rule's bound for a bound rule; 0 refuses what the ledger accepts by default), `reason` why.

    The architecture is the attachment's, not the declaration's: `arch` (`sm_90a`) says the build target the declaration attaches to, none
    every architecture the unit is built for; the gate reads each architecture's declarations apart. A declaration the SASS of its
    architecture does not show (a count allowed where none is found) is red.
    """
    if type(kernel) != "string" or not kernel:
        fail("declaration: the kernel regex is empty")
    if type(rule) != "string" or not rule:
        fail("declaration: the rule is empty")
    if type(allow) != "int" or allow < 0:
        fail("declaration of %s on %r: allow is a count, 0 or more (not %r)" % (rule, kernel, allow))
    if type(reason) != "string" or not reason.strip():
        fail("declaration of %s on %r: a reason is required" % (rule, kernel))
    if arch != None and (type(arch) != "string" or not arch.startswith("sm_")):
        fail("declaration of %s on %r: arch is `sm_XX` (not %r)" % (rule, kernel, arch))
    return struct(kernel = kernel, rule = rule, allow = allow, reason = reason, arch = arch)

def _regex_escape(text):
    """A regex that matches the text and nothing else."""
    out = ""
    for ch in text.elems():
        if ch in "\\.^$*+?{}[]|()":
            out += "\\"
        out += ch
    return out

def kernel_pattern(text):
    """The exact pattern of a kernel over its demangled name, the ONE place a name is escaped and anchored: `text` is the name up to its
    parameter list (the toolkit's `cu++filt`), anchored at the return type and the parameter list. A `@field@` in it is a template
    argument the arm emitter (`bazel/arm_emit.py`) fills with an arm's value; it stays as it is."""
    parts = text.split("@")
    if len(parts) % 2 == 0:
        fail("%s: an unbalanced `@`" % text)
    out = ""
    for i, part in enumerate(parts):
        out += _regex_escape(part) if i % 2 == 0 else "@" + part + "@"
    return "^void " + out + "\\("

#: nvcc's options a unit never states: the compile's mode and the architectures are the rule's (`archs`), never a `copts` entry
_FORBIDDEN_OPTS = ["--cuda", "-cuda", "--preprocess", "-E", "--compile", "-c", "--cubin", "-cubin", "--ptx", "-ptx", "--fatbin", "-fatbin", "--device-link", "-dlink", "--lib", "-lib", "--generate-dependencies", "-M", "--generate-nonsystem-dependencies", "-MM", "--run", "-run"]
_FORBIDDEN_PREFIXES = ["--generate-code", "-gencode", "--gpu-architecture", "-arch", "--gpu-code", "-code", "--relocatable-device-code", "-rdc"]

def _check_opt(opt):
    opt = opt.strip()
    if opt in _FORBIDDEN_OPTS or any([opt.startswith(prefix) for prefix in _FORBIDDEN_PREFIXES]):
        fail("%s is not an option of a unit's `copts`: the compile's mode and architectures are the rule's" % opt)
    return opt

def _gencode(archs):
    """nvcc's `-gencode` flags of the architecture specs (`compute_90a:sm_90a`; `;` between specs, `,` between the cubins of one)."""
    flags = []
    for spec in ";".join(archs).split(";"):
        spec = spec.strip()
        if not spec:
            continue
        virtual, colon, codes = spec.partition(":")
        if not colon or not virtual.startswith("compute_"):
            fail("an architecture is `compute_XX:sm_XX` (a virtual architecture, then the cubins built from it), not %r" % spec)
        for code in codes.split(","):
            if not code.startswith("sm_"):
                fail("the code of %r is a cubin (`sm_XX`): the build carries no PTX and no LTO, not %r" % (spec, code))
            flags += ["-gencode", "arch=%s,code=%s" % (virtual, code)]
    return flags

def _prunable(header):
    """A header's path where the compile may prune it, or None: the pinned dependencies' headers (`external/`, a source or a
    generated file of another repository) are never pruned."""
    return None if header.path.startswith("external/") or "/external/" in header.path else header.path

def _cuda_unit_impl(ctx):
    cc_toolchain = find_cc_toolchain(ctx)
    #: a unit's own, else the build's as the library's transition wrote them, else -- a unit built on its own, outside the
    #: library (`bazel build //...`) -- the build's architectures (`//:archs`, the shipped set by default)
    written = ctx.attr._default_archs[BuildSettingInfo].value
    archs = ctx.attr.archs or [written or cuda_specs(ctx.attr._build_archs[BuildSettingInfo].value)]
    arch_flags = _gencode(archs)
    if not arch_flags:
        fail("%s: no architecture to build for (`archs`, or `--//bazel:cuda_archs`)" % ctx.label)
    cc_features = cc_common.configure_features(
        ctx = ctx,
        cc_toolchain = cc_toolchain,
        requested_features = ctx.features,
        unsupported_features = ctx.disabled_features,
    )
    host_compiler = cc_common.get_tool_for_action(feature_configuration = cc_features, action_name = CC_ACTION_NAMES.cpp_compile)

    #: what the units compile against: the deps' include roots, defines and headers, and the toolkit's headers
    merged = cc_common.merge_cc_infos(cc_infos = [dep[CcInfo] for dep in ctx.attr.deps + [ctx.attr._cuda_headers]])
    context = merged.compilation_context
    root = paths.normalize(ctx.label.workspace_root)
    quote_includes = [root, paths.normalize(paths.join(ctx.bin_dir.path, root))] + context.quote_includes.to_list()
    headers = depset(ctx.files.hdrs, transitive = [context.headers])
    nvcc = ctx.file._nvcc

    #: the declared size is the unit's: its torch class what its deps let it include, its architectures counted
    parses_torch = any([path.endswith(_TORCH_INCLUDE) for path in context.system_includes.to_list() + context.includes.to_list()])
    compile_size(parses_torch, len(arch_flags) // 2)
    resource_set = _RESOURCE_SETS[(parses_torch, len(arch_flags) // 2)]

    #: the prunable inputs: the declared headers of this repository, never a tool (nvcc's files, the pinned C++ toolchain's, which key
    #: every compile whole) and never a pinned dependency's header (the toolkit's, torch's, Python's, warpline's: `external/`): a pin
    #: moves them all at once, so pruning one buys nothing, and listing the ~12,000 of them made each compile's unused-inputs list 1.7 MB
    candidates = ctx.actions.declare_file("_objs/%s/headers.txt" % ctx.label.name)
    listed = ctx.actions.args()
    listed.set_param_file_format("multiline")
    listed.add_all(headers, map_each = _prunable)
    ctx.actions.write(candidates, listed)

    objects, reports, listings, units, names = [], [], [], [], {}
    for src in ctx.files.srcs:
        stem = src.basename.removesuffix(".cu")
        if stem in names:
            fail("%s: two units named %s (%s, %s): their objects would collide" % (ctx.label, stem, names[stem], src.path))
        names[stem] = src.path
        obj = ctx.actions.declare_file("_objs/%s/%s.pic.o" % (ctx.label.name, stem))
        report = ctx.actions.declare_file("_objs/%s/%s.ptxas.txt" % (ctx.label.name, stem))
        unused = ctx.actions.declare_file("_objs/%s/%s.unused.txt" % (ctx.label.name, stem))

        #: nvcc's command line, the unit's options alone: the architectures, position-independent host code, the host compiler, the
        #: include roots (quote roots, then the rest), the defines, the options, the source and the object
        #: `--threads` the unit's architecture count, the build's and not the machine's: nvcc runs one cicc a `-gencode`
        #: target, so more buys nothing, and the compile declares as many CPUs (`compile_size`), which the server schedules by
        command = ["-x", "cu"] + arch_flags + ["--threads=%d" % (len(arch_flags) // 2), "-Xcompiler", "-fPIC", "-ccbin", host_compiler]
        for include in quote_includes + context.includes.to_list():
            command += ["-I", include]
        for include in context.system_includes.to_list():
            command += ["-isystem", include]
        command += ["-D" + define for define in context.defines.to_list()]
        command += [_check_opt(opt) for opt in ctx.attr.copts]

        #: the object a function of the unit's inputs alone, never of where it compiles (docs/guides/build-graph.md#compile)
        command += ["-Xcudafe", "--orig_src_path_name=" + src.path, "-frandom-seed=" + obj.path, "--objdir-as-tempdir"]
        command += ["-c", src.path, "-o", obj.path]
        args = ctx.actions.args()
        args.add(ctx.file._script)
        args.add("--source", src)
        args.add("--candidates", candidates)
        args.add("--unused", unused)
        args.add("--report", report)
        #: the compile's own command line follows the separator: the unit lints read it from there
        args.add("--")
        args.add(nvcc)
        args.add_all(command)
        ctx.actions.run(
            executable = ctx.file._python,
            arguments = [args],
            inputs = python_inputs(ctx.attr._python, [src, candidates, ctx.file._script], transitive = [headers, cc_toolchain.all_files, depset(ctx.files._nvcc_files)]),
            outputs = [obj, report, unused],
            unused_inputs_list = unused,
            #: the search path every C++ action of the graph runs under (Bazel's fixed action path, never the client's):
            #: the pinned toolchain's driver is a shell wrapper that resolves its own place with the machine's coreutils;
            #: and `PWD` the action's directory by a name that is the same in every sandbox and executor (Bazel's own for its
            #: C++ actions), which the compilers record as the line table's directory in place of the sandbox's path
            env = {"PATH": "/bin:/usr/bin:/usr/local/bin", "PWD": "/proc/self/cwd"},
            mnemonic = "CudaCompile",
            progress_message = "Compiling %s" % src.path,
            resource_set = resource_set,
            exec_group = _group(parses_torch, len(arch_flags) // 2),
        )
        #: the unit's SASS, one text a unit by the graph's own disassembler: read where a SASS diff is wanted (`bazel build :<name>_sass`);
        #: `toolchains.sass` runs the graph's cuobjdump with the graph's nvdisasm first on its search path
        listing = ctx.actions.declare_file("_objs/%s/%s.sass" % (ctx.label.name, stem))
        ctx.actions.run(
            executable = ctx.file._python,
            arguments = [ctx.file._toolchains.path, "sass", ctx.file._cuobjdump.path, ctx.file._nvdisasm.path, obj.path, listing.path],
            inputs = python_inputs(ctx.attr._python, [obj, ctx.file._toolchains, ctx.file._cuobjdump, ctx.file._nvdisasm]),
            outputs = [listing],
            mnemonic = "CudaSass",
            progress_message = "The SASS of %s" % src.path,
        )
        objects.append(obj)
        listings.append(listing)
        reports.append(report)
        units.append(struct(source = src.path, report = report, object = obj, sass = listing))

    linking, _ = cc_common.create_linking_context_from_compilation_outputs(
        name = ctx.label.name,
        actions = ctx.actions,
        feature_configuration = cc_features,
        cc_toolchain = cc_toolchain,
        #: nvcc's objects are position-independent: the unit's objects in both forms (docs/guides/build-graph.md#compile)
        compilation_outputs = cc_common.create_compilation_outputs(objects = depset(objects), pic_objects = depset(objects)),
        alwayslink = True,
        linking_contexts = [merged.linking_context],
        disallow_dynamic_library = True,
    )
    return [
        DefaultInfo(files = depset(objects)),
        OutputGroupInfo(ptxas_reports = depset(reports), sass = depset(listings)),
        CudaUnitInfo(
            units = depset(units),
            directories = depset(),
            declarations = depset([declaration(**json.decode(d)) for d in ctx.attr.declarations]),
            declaration_files = depset(),
        ),
        cc_common.merge_cc_infos(direct_cc_infos = [CcInfo(linking_context = linking)], cc_infos = [merged]),
    ]

_cuda_unit = rule(
    implementation = _cuda_unit_impl,
    attrs = {
        "srcs": attr.label_list(allow_files = [".cu"], doc = "the units, one compile each"),
        "deps": attr.label_list(providers = [CcInfo], doc = "the headers and include roots the units compile against"),
        "copts": attr.string_list(doc = "nvcc's options (tools/build_flags.py's, through the committed bazel/flags.bzl)"),
        "hdrs": attr.label_list(allow_files = True, doc = "headers beside the units (candidates for pruning, like the deps')"),
        "archs": attr.string_list(doc = "the architectures as `compute_XX:sm_XX`; none: the build's (`--//bazel:cuda_archs`, written by the library's transition, else `--//:archs`)"),
        "declarations": attr.string_list(doc = "the declarations of the units' kernels (`declaration`), each as JSON"),
        "_cuda_headers": attr.label(default = "//bazel:cuda_headers", providers = [CcInfo]),
        "_default_archs": attr.label(default = "//bazel:cuda_archs"),
        "_build_archs": attr.label(default = "//:archs"),
        "_nvcc": attr.label(default = "@cuda_tools//:bin/nvcc", allow_single_file = True, cfg = "exec"),
        "_nvcc_files": attr.label(default = "@cuda_tools//:nvcc_files", cfg = "exec"),
        "_cc_toolchain": attr.label(default = "@rules_cc//cc:current_cc_toolchain"),
        "_script": attr.label(default = "//bazel:cuda_compile.py", allow_single_file = True),
        "_toolchains": attr.label(default = "//tools:toolchains.py", allow_single_file = True),
        "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, cfg = "exec"),
        "_cuobjdump": attr.label(default = "@cuda_tools//:bin/cuobjdump", allow_single_file = True, cfg = "exec"),
        "_nvdisasm": attr.label(default = "@cuda_tools//:bin/nvdisasm", allow_single_file = True, cfg = "exec"),
    },
    fragments = ["cpp"],
    toolchains = use_cc_toolchain(),
    exec_groups = {_group(torch, archs): exec_group() for torch, archs in _RESOURCE_SETS},
    provides = [CcInfo, CudaUnitInfo],
    doc = "CUDA units compiled by the pinned toolkit's nvcc (a position-independent object, always linked), each by one " +
          "action whose unread headers leave its cache key.",
)

CudaArmUnitsInfo = provider(
    doc = "What a tool that reads each unit's own compile needs of an arm family's units, whose compile actions exist only when the " +
          "build runs (`cuda_arm_units`): the unit lints read it (bazel/private/lints.bzl), as they read a unit's action.",
    fields = {
        "family": "the family's name",
        "sources": "the directory of the arms' sources, a file an arm",
        "argv": "a JSON file: nvcc's command line of every arm, but its source and its object",
        "reads": "depset: what an arm's compile reads but its source",
        "deps": "CcInfo: what the arms compile against and link with, without the arms' own objects (`arm_subset` links a part of them)",
    },
)

def arm_subset(ctx, name, unit, rows, all_rows, script, python):
    """THE DISTRIBUTED LIBRARY'S PART of an arm family's units (`unit`, a `cuda_arm_units` target of the tree's own scope): the files
    of the arms `rows` names -- the distributed descriptors' rows -- out of the directories compiled for `all_rows`, every
    descriptor's (bazel/arm_subset.py), so an arm is compiled once and each library links its own (docs/guides/build-graph.md#arms).
    Returns the part's directories (`CudaUnitInfo.directories`' struct) and its CcInfo. The calling rule has the C++ toolchain."""
    held = unit[CudaUnitInfo].directories.to_list()[0]
    kinds = ("sources", "reports", "objects", "sass")
    part = {kind: ctx.actions.declare_directory("%s.%s" % (name, kind)) for kind in kinds}
    args = ctx.actions.args()
    args.add(script)
    args.add("--all-rows", all_rows)
    args.add("--rows", rows)
    args.add("--family", held.family)
    for kind in kinds:
        args.add("--directory", "%s=%s" % (getattr(held, kind).path, part[kind].path))
    ctx.actions.run(
        executable = python.files.to_list()[0],
        arguments = [args],
        inputs = python_inputs(python, [script, rows, all_rows] + [getattr(held, kind) for kind in kinds]),
        outputs = part.values(),
        mnemonic = "ArmSubset",
        progress_message = "The distributed library's arms of %{label}",
    )
    cc_toolchain = find_cc_toolchain(ctx)
    cc_features = cc_common.configure_features(
        ctx = ctx,
        cc_toolchain = cc_toolchain,
        requested_features = ctx.features,
        unsupported_features = ctx.disabled_features,
    )
    deps = unit[CudaArmUnitsInfo].deps
    linking, _ = cc_common.create_linking_context_from_compilation_outputs(
        name = name,
        actions = ctx.actions,
        feature_configuration = cc_features,
        cc_toolchain = cc_toolchain,
        compilation_outputs = cc_common.create_compilation_outputs(objects = depset([part["objects"]]), pic_objects = depset([part["objects"]])),
        alwayslink = True,
        linking_contexts = [deps.linking_context],
        disallow_dynamic_library = True,
    )
    directories = struct(family = held.family, sources = part["sources"], reports = part["reports"], objects = part["objects"], sass = part["sass"])
    return directories, cc_common.merge_cc_infos(direct_cc_infos = [CcInfo(linking_context = linking)], cc_infos = [deps])

#: A FAMILY'S ARMS BY DYNAMIC ACTIONS (Blake, 2026-12-07): the matcher's rows (`//csrc/fsla:<family>_plan`) written as a directory of
#: arm sources (bazel/arm_sources.py), then ONE COMPILE ACTION A FILE of it, declared once the directory exists
#: (`ctx.actions.map_directory`) -- the graph learns how many arms there are from the matcher's output, never from a committed list

def _compile_each_arm(template_ctx, *, input_directories, output_directories, tools, additional_inputs, additional_params):
    """An arm source's compile and its SASS, as a unit's (`_cuda_unit_impl`): the graph's compile script on nvcc -- its object, its
    ptxas report -- then the object's SASS as text; each arm's files in the directories, named for the arm."""
    for src in input_directories["arms"].children:
        stem = src.basename.removesuffix(".cu")
        obj = template_ctx.declare_file(stem + ".pic.o", directory = output_directories["objects"])
        report = template_ctx.declare_file(stem + ".ptxas.txt", directory = output_directories["reports"])
        unused = template_ctx.declare_file(stem + ".unused.txt", directory = output_directories["unused"])
        args = template_ctx.args()
        args.add(additional_inputs["script"])
        args.add("--source", src)
        args.add("--candidates", additional_inputs["candidates"])
        args.add("--unused", unused)
        args.add("--report", report)
        args.add("--")
        args.add(tools["nvcc"])
        args.add_all(additional_params["command"].split("\n"))
        args.add("-Xcudafe")
        args.add("--orig_src_path_name=" + src.path)
        args.add("-frandom-seed=" + obj.path)
        args.add("--objdir-as-tempdir")
        args.add("-c", src)
        args.add("-o", obj)
        template_ctx.run(
            executable = tools["python"],
            inputs = depset([src], transitive = [additional_inputs["compile"]]),
            outputs = [obj, report, unused],
            arguments = [args],
        )
        listing = template_ctx.declare_file(stem + ".sass", directory = output_directories["sass"])
        sass = template_ctx.args()
        sass.add(additional_inputs["toolchains"])
        sass.add("sass")
        sass.add(tools["cuobjdump"])
        sass.add(tools["nvdisasm"])
        sass.add(obj)
        sass.add(listing)
        template_ctx.run(
            executable = tools["python"],
            inputs = depset([obj], transitive = [additional_inputs["disassemble"]]),
            outputs = [listing],
            arguments = [sass],
        )

def _cuda_arm_units_impl(ctx):
    cc_toolchain = find_cc_toolchain(ctx)
    arch_flags = _gencode(ctx.attr.archs)
    if not arch_flags:
        fail("%s: no architecture to build for (`archs`)" % ctx.label)
    cc_features = cc_common.configure_features(
        ctx = ctx,
        cc_toolchain = cc_toolchain,
        requested_features = ctx.features,
        unsupported_features = ctx.disabled_features,
    )
    host_compiler = cc_common.get_tool_for_action(feature_configuration = cc_features, action_name = CC_ACTION_NAMES.cpp_compile)
    merged = cc_common.merge_cc_infos(cc_infos = [dep[CcInfo] for dep in ctx.attr.deps + [ctx.attr._cuda_headers]])
    context = merged.compilation_context
    root = paths.normalize(ctx.label.workspace_root)
    quote_includes = [root, paths.normalize(paths.join(ctx.bin_dir.path, root))] + context.quote_includes.to_list()
    parses_torch = any([path.endswith(_TORCH_INCLUDE) for path in context.system_includes.to_list() + context.includes.to_list()])
    compile_size(parses_torch, len(arch_flags) // 2)

    #: THE ARMS' SOURCES, a file an arm, from the matcher's rows
    arms = ctx.actions.declare_directory(ctx.label.name + ".sources")
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [ctx.file._arm_sources.path, "--rows", ctx.file.rows.path, "--family", ctx.attr.family, "--arm-header", ctx.attr.arm_header, "--define", ctx.attr.define, "--out", arms.path],
        inputs = python_inputs(ctx.attr._python, [ctx.file.rows, ctx.file._arm_sources]),
        outputs = [arms],
        mnemonic = "ArmSources",
        progress_message = "The arm sources of %{label}",
    )

    #: nvcc's command line but the source and the object, a unit's (`_cuda_unit_impl`)
    command = ["-x", "cu"] + arch_flags + ["--threads=%d" % (len(arch_flags) // 2), "-Xcompiler", "-fPIC", "-ccbin", host_compiler]
    for include in quote_includes + context.includes.to_list():
        command += ["-I", include]
    for include in context.system_includes.to_list():
        command += ["-isystem", include]
    command += ["-D" + define for define in context.defines.to_list()]
    command += [_check_opt(opt) for opt in ctx.attr.copts]

    #: the command line a tool reads the compile from (`CudaArmUnitsInfo`): nvcc first, as a unit's action's is
    argv = ctx.actions.declare_file(ctx.label.name + ".argv.json")
    ctx.actions.write(argv, json.encode([ctx.file._nvcc.path] + command))

    #: no header is pruned from an arm's key: its unit is the arm header's whole kernel
    candidates = ctx.actions.declare_file(ctx.label.name + ".headers.txt")
    ctx.actions.write(candidates, "")

    #: ONE COMPILE AND ONE SASS LISTING AN ARM, declared from the directory's files once it is built
    made = {kind: ctx.actions.declare_directory("%s.%s" % (ctx.label.name, kind)) for kind in ("objects", "reports", "unused", "sass")}
    ctx.actions.map_directory(
        input_directories = {"arms": arms},
        output_directories = made,
        tools = {"python": ctx.file._python, "nvcc": ctx.file._nvcc, "cuobjdump": ctx.file._cuobjdump, "nvdisasm": ctx.file._nvdisasm},
        additional_inputs = {
            "script": ctx.file._script,
            "candidates": candidates,
            "toolchains": ctx.file._toolchains,
            "compile": python_inputs(ctx.attr._python, [candidates, ctx.file._script, ctx.file._nvcc], transitive = [context.headers, cc_toolchain.all_files, depset(ctx.files._nvcc_files)]),
            "disassemble": python_inputs(ctx.attr._python, [ctx.file._toolchains, ctx.file._cuobjdump, ctx.file._nvdisasm]),
        },
        additional_params = {"command": "\n".join(command)},
        env = {"PATH": "/bin:/usr/bin:/usr/local/bin", "PWD": "/proc/self/cwd"},
        mnemonic = "CudaArmCompile",
        exec_group = _group(parses_torch, len(arch_flags) // 2),
        implementation = _compile_each_arm,
    )
    linking, _ = cc_common.create_linking_context_from_compilation_outputs(
        name = ctx.label.name,
        actions = ctx.actions,
        feature_configuration = cc_features,
        cc_toolchain = cc_toolchain,
        compilation_outputs = cc_common.create_compilation_outputs(objects = depset([made["objects"]]), pic_objects = depset([made["objects"]])),
        alwayslink = True,
        linking_contexts = [merged.linking_context],
        disallow_dynamic_library = True,
    )
    return [
        DefaultInfo(files = depset([made["objects"]])),
        OutputGroupInfo(sources = depset([arms]), ptxas_reports = depset([made["reports"]]), sass = depset([made["sass"]])),
        CudaUnitInfo(
            units = depset(),
            directories = depset([struct(family = ctx.attr.family, sources = arms, reports = made["reports"], objects = made["objects"], sass = made["sass"])]),
            declarations = depset(),
            declaration_files = depset(),
        ),
        CudaArmUnitsInfo(family = ctx.attr.family, sources = arms, argv = argv, reads = context.headers, deps = merged),
        cc_common.merge_cc_infos(direct_cc_infos = [CcInfo(linking_context = linking)], cc_infos = [merged]),
    ]

_cuda_arm_units = rule(
    implementation = _cuda_arm_units_impl,
    attrs = {
        "rows": attr.label(mandatory = True, allow_single_file = True, doc = "the family's rows file (`{\"key\", \"arms\"}`), its matcher's over its descriptors"),
        "family": attr.string(mandatory = True),
        "arm_header": attr.string(mandatory = True, doc = "the header that defines the kernel at an arm"),
        "define": attr.string(mandatory = True, doc = "the macro an arm's unit instantiates the kernel with"),
        "deps": attr.label_list(providers = [CcInfo]),
        "copts": attr.string_list(),
        "archs": attr.string_list(mandatory = True, doc = "the architectures as `compute_XX:sm_XX`"),
        "_cuda_headers": attr.label(default = "//bazel:cuda_headers", providers = [CcInfo]),
        "_nvcc": attr.label(default = "@cuda_tools//:bin/nvcc", allow_single_file = True, cfg = "exec"),
        "_nvcc_files": attr.label(default = "@cuda_tools//:nvcc_files", cfg = "exec"),
        "_cc_toolchain": attr.label(default = "@rules_cc//cc:current_cc_toolchain"),
        "_script": attr.label(default = "//bazel:cuda_compile.py", allow_single_file = True),
        "_toolchains": attr.label(default = "//tools:toolchains.py", allow_single_file = True),
        "_arm_sources": attr.label(default = "//bazel:arm_sources.py", allow_single_file = True),
        "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, cfg = "exec"),
        "_cuobjdump": attr.label(default = "@cuda_tools//:bin/cuobjdump", allow_single_file = True, cfg = "exec"),
        "_nvdisasm": attr.label(default = "@cuda_tools//:bin/nvdisasm", allow_single_file = True, cfg = "exec"),
    },
    fragments = ["cpp"],
    toolchains = use_cc_toolchain(),
    exec_groups = {_group(torch, archs): exec_group() for torch, archs in _RESOURCE_SETS},
    provides = [CcInfo, CudaUnitInfo, CudaArmUnitsInfo],
    doc = "A family's arms compiled from its matcher's rows: a directory of arm sources, one compile action a file.",
)

def cuda_arm_units(name, **kwargs):
    """A family's arm units from its rows file, each arm its own compile action (`_cuda_arm_units`), declared its size as a unit is."""
    _cuda_arm_units(name = name, exec_properties = _EXEC_PROPERTIES, **kwargs)

def cuda_unit(name, declarations = [], stamped_declarations = None, **kwargs):
    """CUDA units; `declarations` (`declaration`) the
    findings their kernels keep, which the library's SASS gate holds them to; `stamped_declarations`, where given, the whole list the
    stamped variant (`--//:stamped`) is held to instead (its stamps change the compiler's code, docs/specs/measurement/stamps.md). The output group `sass` is the SASS of each of its units as text, by the
    graph's own disassembler (`_objs/<name>/<unit>.sass`, every architecture the build carries), which `unit_sass` (bazel/defs.bzl) names by unit.

    Each compile declares its size (`compile_size`): its architectures and its torch class, which is whether its deps' include roots
    hold torch's headers."""
    shipped = [json.encode(d) for d in declarations]
    if stamped_declarations != None:
        shipped = select({
            Label("//:stamped_build"): [json.encode(d) for d in stamped_declarations],
            "//conditions:default": shipped,
        })
    _cuda_unit(name = name, declarations = shipped, exec_properties = _EXEC_PROPERTIES, **kwargs)


def _cuda_unit_links_test_impl(ctx):
    env = analysistest.begin(ctx)
    target = analysistest.target_under_test(env)
    own = [
        library
        for linker_input in target[CcInfo].linking_context.linker_inputs.to_list()
        if linker_input.owner == target.label
        for library in linker_input.libraries
    ]
    asserts.true(env, len(own) > 0, "the unit names no library of its own")
    for library in own:
        asserts.true(env, len(library.pic_objects) > 0, "the unit's library has no PIC objects")
        asserts.equals(env, library.pic_objects, library.objects, "the unit's non-PIC objects (a binary's under -c opt)")
    return analysistest.end(env)

#: A UNIT LINKS IN EVERY COMPILATION MODE: its library names its objects as PIC and non-PIC alike, so a binary under
#: `-c opt` (the exec configuration's mode), which links the non-PIC ones, links them
cuda_unit_links_test = analysistest.make(
    _cuda_unit_links_test_impl,
    config_settings = {"//command_line_option:compilation_mode": "opt"},
)
