"""A KERNEL'S ORACLE (docs/rules/kernels/testing.md), declared next to the kernel by one macro: its PAIR -- the kernel's call
against its fp64 reference, slot by slot under the kernel's tolerance rules (the kernel's `tests/oracle_pair.py`, a
`fsla_devtools.compare.pair.Pair`, docs/rules/testing/tiers.md) -- and its ARMS, each a central cell (`arm`), as fsla-devtools' `comparison` makes
them: the arms run in batches of up to 16, one device action a batch (`:oracle.batch<i>`) running each arm in a process of its
own under its own timeout and recording one result file an arm, and a test of the oracle tier an arm, `:oracle.<cell>`, judging
what its batch recorded on a CPU. No target groups the arms: a run selects them by the tier's tag
(`bazel test --gpu_work //... --test_tag_filters=oracle`) or by the package (`bazel test --gpu_work //csrc/fsla/src/<kernel>:all`)."""

load("@fsla_cells//:cells.bzl", "CELLS")
load("//bazel:defs.bzl", "comparison", "results_store", _arm = "arm")
load("//tests:tier.bzl", "DEVICE_NEEDS")
load("//bazel:kernel_targets.bzl", "check_kernel_target")

#: one arm: a central cell, its parameters, and its form -- `refuses` (the text the kernel's refusal must match), `owed`
#: (why it fails today, with how: `failing`, the slots whose comparison fails, or `raises`, a pattern its failure matches; it
#: fails once it passes or fails another way) and its own `timeout_s` in its batch, seconds
arm = _arm

def _kernel_oracle_impl(name, visibility, pair, arms, data, arm_timeout_s):
    check_kernel_target(name, "oracle")
    comparison(
        name = name,
        visibility = visibility,
        pair = pair,
        arms = arms,
        registry = CELLS.keys(),
        needs = DEVICE_NEEDS,
        tier = "oracle",
        tags = ["release"],
        size = "small",
        arm_timeout_s = arm_timeout_s,
        data = [
            "//:library",
            #: the registry reads the device parts' architecture facts from warpline's (`hardware/registry.py`)
            "@warpline//:facts_files",
        ] + data,
    )
    results_store(
        name = name + ".store",
        src = ":" + name + ".results",
        inputs = ["//:library", "@warpline//:facts_files"] + data,
        visibility = visibility,
    )


kernel_oracle = macro(
    doc = """A kernel's oracle arms, `:oracle.<cell>` (the macro is named `oracle`), each judging what its batch `:oracle.batch<i>` recorded: `pair` the kernel's pair (`module:attribute`), `arms` its
    `arm`s, each cell a central cell (`@fsla_cells//:cells.bzl`'s `CELLS`), `data` what the pair imports and reads (its trace on a device),
    `arm_timeout_s` the seconds an arm may run in its batch where it states no `timeout_s` of its own (docs/rules/testing/first-run.md).""",
    implementation = _kernel_oracle_impl,
    attrs = {
        "pair": attr.string(mandatory = True, configurable = False, doc = "the kernel's pair, `module:attribute`"),
        "arms": attr.string_list(mandatory = True, configurable = False, doc = "the kernel's `arm`s, each as the JSON text `arm` returns"),
        "data": attr.label_list(allow_files = True, configurable = False, doc = "what the pair imports and reads"),
        "arm_timeout_s": attr.int(default = 30, configurable = False, doc = "an arm's timeout in its batch, seconds"),
    },
)
