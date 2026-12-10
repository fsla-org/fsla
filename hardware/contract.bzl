"""THE CONTRACT A BUILD COMPILES AGAINST (docs/specs/platform/contract.md): a kernel's two outputs of the registry that depend on the build's
`--//:contract` -- the contexts `arms_gen` reads and the header the run time holds -- written for the contract the setting names (`full` by default,
or a narrowed contract of one kernel's `descriptors/dev/`, which narrows that kernel alone), in one of two scopes: THE TREE'S OWN (the built
descriptors and the internal ones, what the tree's library, its tests and its measurements compile against) and, under `--//:distributed`, THE
DISTRIBUTED (the built descriptors alone, what a wheel's library holds)."""

load("@bazel_skylib//rules:common_settings.bzl", "BuildSettingInfo")
load("@fsla_devtools//bazel:defs.bzl", "python_inputs")
load("@rules_cc//cc:defs.bzl", "cc_library")

def _contract_output_impl(ctx):
    out = ctx.actions.declare_file(ctx.attr.out)
    args = ctx.actions.args()
    args.add(ctx.file._script)
    args.add("--kernel", ctx.attr.kernel)
    args.add("--" + ctx.attr.what, out)
    if ctx.attr.serving:
        args.add("--serving", ctx.attr.serving)
    args.add("--contract", ctx.attr._contract[BuildSettingInfo].value)
    if not ctx.attr._distributed[BuildSettingInfo].value:
        args.add("--internal")
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [args],
        inputs = python_inputs(ctx.attr._python, ctx.files.registry + [ctx.file._script]),
        outputs = [out],
        mnemonic = "FslaContract",
        progress_message = "Writing the %s contract's %s" % (ctx.attr.kernel, ctx.attr.what),
    )
    return [DefaultInfo(files = depset([out]))]

contract_output = rule(
    implementation = _contract_output_impl,
    attrs = {
        "kernel": attr.string(mandatory = True),
        "serving": attr.string(doc = "the arm family whose matcher reads the contexts: the contract's and those of the owed descriptors that do not wait on the family's kernel (empty: the contract alone)"),
        "what": attr.string(mandatory = True, values = ["contexts", "contract-header"]),
        "out": attr.string(mandatory = True),
        "registry": attr.label(mandatory = True),
        "_distributed": attr.label(default = "//:distributed", providers = [BuildSettingInfo]),
        "_contract": attr.label(default = "//:contract", providers = [BuildSettingInfo]),
        "_script": attr.label(default = "//hardware:emit.py", allow_single_file = True),
        "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, cfg = "exec"),
    },
    doc = "One output of a kernel's registry for the build's contract (`--//:contract`, `--//:distributed`): the contexts file or the run time's contract header.",
)

def _registry_header_impl(ctx):
    out = ctx.actions.declare_file(ctx.attr.out)
    args = ctx.actions.args()
    args.add(ctx.file._script)
    if ctx.attr.what == "facts-header":
        args.add("--kernel", ctx.attr.kernel)
        args.add("--facts-header", out)
    elif ctx.attr.what == "arch-header":
        args.add("--arch-header", out)
    else:
        args.add("--card-header", out)
        args.add("--card", ctx.file.card)
        args.add("--clock", ctx.attr.clock)
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [args],
        inputs = python_inputs(ctx.attr._python, ctx.files.registry + ctx.files.card + [ctx.file._script]),
        outputs = [out],
        mnemonic = "FslaRegistryHeader",
        progress_message = "Writing %s of the registry" % ctx.attr.out,
    )
    return [DefaultInfo(files = depset([out]))]

registry_header = rule(
    implementation = _registry_header_impl,
    attrs = {
        "what": attr.string(mandatory = True, values = ["facts-header", "arch-header", "card-header"]),
        "kernel": attr.string(doc = "the kernel whose `Facts` class the header holds (`facts-header`)"),
        "card": attr.label(allow_single_file = True, doc = "warpline's card file the model prices with (`card-header`)"),
        "clock": attr.string(doc = "the SM clock the model asks warpline's pricing at, GHz (`card-header`)"),
        "out": attr.string(mandatory = True),
        "registry": attr.label(mandatory = True),
        "_script": attr.label(default = "//hardware:emit.py", allow_single_file = True),
        "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, cfg = "exec"),
    },
    doc = "A header written from the registry: a kernel's `Facts` class (`plan/<kernel>/facts.h`), the architectures' header (`common/hardware.cuh`) or the card header (`plan/card.h`).",
)

def _kernel_facts_impl(name, visibility, kernels, registry):
    visibility = visibility or ["//:__subpackages__"]
    for kernel in kernels:
        registry_header(name = "%s.%s_header" % (name, kernel), visibility = visibility, what = "facts-header", kernel = kernel,
                        out = "plan/%s/facts.h" % kernel, registry = registry)
        cc_library(name = "%s.%s" % (name, kernel), visibility = visibility, hdrs = [":%s.%s_header" % (name, kernel)], includes = ["."])

kernel_facts = macro(
    doc = """`plan/<kernel>/facts.h` a kernel, the kernel's facts as a class and its reader, generated from the device table and the kernel's
    `schema.json`: `<name>.<kernel>` the C++ library, `<name>.<kernel>_header` the header. Visible to the repository's packages.""",
    implementation = _kernel_facts_impl,
    attrs = {
        "kernels": attr.string_list(mandatory = True, configurable = False, doc = "the registry's kernels"),
        "registry": attr.label(mandatory = True, configurable = False, doc = "the registry's files"),
    },
)

def _kernel_contracts_impl(name, visibility, kernels, registry, facts):
    visibility = visibility or ["//:__subpackages__"]
    for kernel in kernels:
        contract_output(name = "%s.%s_header" % (name, kernel), visibility = visibility, out = "plan/%s/contract.h" % kernel, kernel = kernel,
                        registry = registry, what = "contract-header")
        cc_library(name = "%s.%s" % (name, kernel), visibility = visibility, hdrs = [":%s.%s_header" % (name, kernel)], includes = ["."],
                   deps = ["%s.%s" % (facts, kernel)])

kernel_contracts = macro(
    doc = """`plan/<kernel>/contract.h` a kernel, the kernel's contract and owed contexts as tables the run time holds (`contract()`, `owed()`) and
    its `Kernel` definition: `<name>.<kernel>` the C++ library (over the kernel's facts), `<name>.<kernel>_header` the header.""",
    implementation = _kernel_contracts_impl,
    attrs = {
        "kernels": attr.string_list(mandatory = True, configurable = False, doc = "the registry's kernels"),
        "registry": attr.label(mandatory = True, configurable = False, doc = "the registry's files"),
        "facts": attr.string(mandatory = True, configurable = False, doc = "the `kernel_facts` macro's name: each contract library depends on its kernel's facts"),
    },
)

def _family_contexts_impl(name, visibility, families, registry):
    visibility = visibility or ["//:__subpackages__"]
    for family, kernels in families.items():
        for kernel in kernels:
            contract_output(name = "%s.%s_%s" % (name, family, kernel), visibility = visibility, out = "%s_%s_contexts.txt" % (family, kernel),
                            kernel = kernel, registry = registry, serving = family, what = "contexts")

family_contexts = macro(
    doc = """THE CONTEXTS an arm family's matcher reads of a kernel's registry, read by the arm generator: every context the build's contract holds and
    every context of an owed descriptor that does not wait on the family's kernel, a line each (`registry.contexts_text`); `--//:contract` names a
    narrowed one, in one of two scopes (docs/guides/build-graph.md#arms): the tree's own (the built descriptors and the internal ones), and under
    `--//:distributed` the distributed library's (the built descriptors alone). `<name>.<family>_<kernel>` a family's kernel.""",
    implementation = _family_contexts_impl,
    attrs = {
        "families": attr.string_list_dict(mandatory = True, configurable = False, doc = "each arm family and the kernels whose registries its matcher reads"),
        "registry": attr.label(mandatory = True, configurable = False, doc = "the registry's files"),
    },
)
