"""THE FULL CONTRACT AND THE STAMPED VARIANT: a test that needs the full contract build (`full_contract_test`), one that needs a
measurement-only switch off (`measurement_switch_test`), a target built under a narrowed contract (`with_contract`), and the
library built as its stamped variant beside the shipped build (`stamped_library`), and as a measurement-only build variant, stamped or
not (`variant_library`)."""

load("@bazel_skylib//rules:common_settings.bzl", "BuildSettingInfo")

def _full_contract_test_impl(ctx):
    contract = ctx.attr._contract[BuildSettingInfo].value
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    if contract == "full":
        body = "#!/bin/bash\necho 'the gate runs against the full contract'\n"
    else:
        body = "#!/bin/bash\necho 'the gate refuses --//:contract=%s: the full contract is enforced in the gate and in releases (a narrowed contract is a development build)' >&2\nexit 1\n" % contract
    ctx.actions.write(script, body, is_executable = True)
    return [DefaultInfo(executable = script)]

full_contract_test = rule(
    implementation = _full_contract_test_impl,
    test = True,
    attrs = {"_contract": attr.label(default = "//:contract", providers = [BuildSettingInfo])},
    doc = "A test that passes under the full contract and fails, naming the narrowed one, under any other `--//:contract`: the gate's refusal of a narrowed build.",
)

def _measurement_switch_test_impl(ctx):
    on = ctx.attr.switch[BuildSettingInfo].value
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    if not on:
        body = "#!/bin/bash\necho 'the gate runs without %s'\n" % ctx.attr.switch.label
    else:
        body = "#!/bin/bash\necho 'the gate refuses %s: a measurement-only switch, never in a shipped build' >&2\nexit 1\n" % ctx.attr.switch.label
    ctx.actions.write(script, body, is_executable = True)
    return [DefaultInfo(executable = script)]

measurement_switch_test = rule(
    implementation = _measurement_switch_test_impl,
    test = True,
    attrs = {"switch": attr.label(mandatory = True, providers = [BuildSettingInfo], doc = "the measurement-only bool flag")},
    doc = "A test that passes with a measurement-only switch off and fails, naming it, with it on: the gate's refusal of a build no release carries.",
)

def _contract_transition_impl(_settings, attr):
    return {str(Label("//:contract")): attr.contract}

_contract_transition = transition(
    implementation = _contract_transition_impl,
    inputs = [],
    outputs = [str(Label("//:contract"))],
)

def _with_contract_impl(ctx):
    outs = []
    for f in ctx.attr.target[0][DefaultInfo].files.to_list():
        out = ctx.actions.declare_file("%s/%s" % (ctx.label.name, f.basename))
        ctx.actions.run_shell(inputs = [f], outputs = [out], command = "cp -p \"$1\" \"$2\"", arguments = [f.path, out.path], mnemonic = "FslaWithContract")
        outs.append(out)
    return [DefaultInfo(files = depset(outs), runfiles = ctx.runfiles(files = outs))]

with_contract = rule(
    implementation = _with_contract_impl,
    attrs = {
        "target": attr.label(mandatory = True, cfg = _contract_transition),
        "contract": attr.string(mandatory = True, doc = "the narrowed contract (`hardware/kernels/<kernel>/descriptors/dev/<name>.json`) the target is built under"),
    },
    doc = "A target's files as a build under a narrowed contract (`--//:contract=<contract>`) makes them, beside the default build's: the tests' way to read a narrowed build's tools and arm list on CPU.",
)

def _stamped_transition_impl(_settings, _attr):
    return {str(Label("//:stamped")): True}

_stamped_transition = transition(
    implementation = _stamped_transition_impl,
    inputs = [],
    outputs = [str(Label("//:stamped"))],
)

def _output_groups(library):
    """The library's output groups, a variant's own: the static manifests, and what each of its checks reads (bazel/checks.bzl's
    `library_checks`: an architecture's manifest and declarations, each captured verdict), made in the variant's configuration."""
    groups = library[OutputGroupInfo]
    return OutputGroupInfo(**{name: getattr(groups, name) for name in dir(groups) if type(getattr(groups, name)) == "depset"})

def _stamped_library_impl(ctx):
    outs = []
    for f in ctx.attr.library[0][DefaultInfo].files.to_list():
        out = ctx.actions.declare_file("%s/fsla_cu13/%s" % (ctx.label.name, f.basename))
        ctx.actions.run_shell(inputs = [f], outputs = [out], command = "cp -p \"$1\" \"$2\"", arguments = [f.path, out.path], mnemonic = "FslaStamped")
        outs.append(out)

    #: its STATIC MANIFESTS, the stamped build's own (docs/specs/measurement/stamps.md), beside the shipped build's
    #: (`//:static_manifest_stamped`), and what its checks read (`library_checks`)
    return [
        DefaultInfo(files = depset(outs), runfiles = ctx.runfiles(files = outs)),
        _output_groups(ctx.attr.library[0]),
    ]

stamped_library = rule(
    implementation = _stamped_library_impl,
    attrs = {
        "library": attr.label(mandatory = True, cfg = _stamped_transition, doc = "the library (`//:library`), built under `--//:stamped`"),
    },
    doc = "THE STAMPED VARIANT beside the shipped build: the library's files as `--//:stamped` builds them, its gates' verdicts among " +
          "them, laid out as the plugin's package (`<name>/fsla_cu13/`) so a process can import it in place of the shipped one: " +
          "a kernel's `:inspect` stamped build (bazel/measurements.bzl, docs/specs/measurement/stamps.md); its output group `manifest` " +
          "the stamped build's static manifests.",
)

def _distributed_transition_impl(_settings, _attr):
    return {str(Label("//:distributed")): True}

_distributed_transition = transition(
    implementation = _distributed_transition_impl,
    inputs = [],
    outputs = [str(Label("//:distributed"))],
)

def _distributed_library_impl(ctx):
    outs = []
    for f in ctx.attr.library[0][DefaultInfo].files.to_list():
        out = ctx.actions.declare_file("%s/fsla_cu13/%s" % (ctx.label.name, f.basename))
        ctx.actions.run_shell(inputs = [f], outputs = [out], command = "cp -p \"$1\" \"$2\"", arguments = [f.path, out.path], mnemonic = "FslaDistributed")
        outs.append(out)
    return [
        DefaultInfo(files = depset(outs), runfiles = ctx.runfiles(files = outs)),
        _output_groups(ctx.attr.library[0]),
    ]

distributed_library = rule(
    implementation = _distributed_library_impl,
    attrs = {
        "library": attr.label(mandatory = True, cfg = _distributed_transition, doc = "the library (`//:library`), built under `--//:distributed`"),
    },
    doc = "THE DISTRIBUTED LIBRARY beside the tree's own (docs/guides/build-graph.md#arms): the library as `--//:distributed` builds it -- " +
          "the contract without the internal descriptors, so the arms the distributed descriptors reach and no other, out of the " +
          "objects the tree's own library compiled -- laid out as the plugin's package (`<name>/fsla_cu13/`); what the wheels " +
          "package, with its own checks' output groups.",
)

#: THE BUILD VARIANTS a kernel's measurements may name, each a measurement-only switch no shipped build carries: the name a
#: measurement calls it by, and the switch's flag
VARIANT_SWITCHES = {"decode_eight_warps": "//:decode_eight_warps"}

def _variant_transition_impl(_settings, attr):
    if attr.variant not in VARIANT_SWITCHES:
        fail("variant %r is none of %s" % (attr.variant, sorted(VARIANT_SWITCHES)))
    out = {str(Label("//:stamped")): attr.stamped}
    for name, flag in VARIANT_SWITCHES.items():
        out[str(Label(flag))] = name == attr.variant
    return out

_variant_transition = transition(
    implementation = _variant_transition_impl,
    inputs = [],
    outputs = [str(Label("//:stamped"))] + [str(Label(flag)) for flag in VARIANT_SWITCHES.values()],
)

def _variant_library_impl(ctx):
    outs = []
    for f in ctx.attr.library[0][DefaultInfo].files.to_list():
        out = ctx.actions.declare_file("%s/fsla_cu13/%s" % (ctx.label.name, f.basename))
        ctx.actions.run_shell(inputs = [f], outputs = [out], command = "cp -p \"$1\" \"$2\"", arguments = [f.path, out.path], mnemonic = "FslaVariant")
        outs.append(out)
    return [
        DefaultInfo(files = depset(outs), runfiles = ctx.runfiles(files = outs)),
        _output_groups(ctx.attr.library[0]),
    ]

variant_library = rule(
    implementation = _variant_library_impl,
    attrs = {
        "library": attr.label(mandatory = True, cfg = _variant_transition, doc = "the library (`//:library`), built under the variant's switch"),
        "variant": attr.string(mandatory = True, doc = "the build variant (`VARIANT_SWITCHES`): its switch on, every other off"),
        "stamped": attr.bool(default = False, doc = "the variant built as the stamped variant too (`--//:stamped`)"),
    },
    doc = "A MEASUREMENT-ONLY BUILD VARIANT beside the shipped build, laid out as the plugin's package (`<name>/fsla_cu13/`) as " +
          "`stamped_library` is: the library as the variant's switch (and `--//:stamped`, where asked) builds it, the binary of a " +
          "measurement of the variant; its output group `manifest` the variant build's static manifests.",
)
