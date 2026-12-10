"""A KERNEL'S ORACLE (docs/rules/kernels/testing.md), declared next to the kernel by one macro: its PAIR -- the kernel's call
against its fp64 reference, slot by slot under the kernel's tolerance rules (the kernel's `tests/oracle_pair.py`, a
`fsla_devtools.compare.pair.Pair`, docs/rules/testing/tiers.md) -- and its ARMS, each a central cell (`arm`), as fsla-devtools' `comparison` makes
them: a device test of the oracle tier an arm, `:oracle.<cell>`, which runs the one oracle test
(`tests/oracle/test_oracle_arm.py`) on the arm it is handed. No target groups the arms: a run selects them by the tier's
tag (`bazel test //... --test_tag_filters=oracle`) or by the package (`bazel test //csrc/fsla/src/<kernel>:all`)."""

load("@fsla_cells//:cells.bzl", "CELLS")
load("//bazel:defs.bzl", "comparison", _arm = "arm")
load("//tests:tier.bzl", "DEVICE_NEEDS")

#: the one test every arm runs, handed its arm (`fsla_devtools.compare.pair.check`)
ORACLE_TEST = "tests/oracle/test_oracle_arm.py"

#: one arm: a central cell, its parameters, and its form -- `refuses` (the text the kernel's refusal must match), `owed`
#: (why it fails today, with how: `failing`, the slots whose comparison fails, or `raises`, a pattern its failure matches; it
#: fails once it passes or fails another way) or `teeth` (planted errors on the first slot)
arm = _arm

def _kernel_oracle_impl(name, visibility, pair, arms, data, timeout):
    comparison(
        name = name,
        visibility = visibility,
        pair = pair,
        test = ORACLE_TEST,
        arms = arms,
        registry = CELLS.keys(),
        needs = DEVICE_NEEDS,
        tier = "oracle",
        size = "medium",
        timeout = timeout,
        data = [
            "//tests/oracle:test_oracle_arm.py",
            "//:library",
            #: the registry reads the device parts' architecture facts from warpline's (`hardware/registry.py`)
            "@warpline//:facts_files",
        ] + data,
    )

kernel_oracle = macro(
    doc = """A kernel's oracle arms, `:oracle.<cell>` (the macro is named `oracle`): `pair` the kernel's pair (`module:attribute`), `arms` its
    `arm`s, each cell a central cell (`@fsla_cells//:cells.bzl`'s `CELLS`), `data` what the pair imports and reads (its trace on a device),
    `timeout` the kill timeout of an arm's first run (docs/rules/testing/first-run.md).""",
    implementation = _kernel_oracle_impl,
    attrs = {
        "pair": attr.string(mandatory = True, configurable = False, doc = "the kernel's pair, `module:attribute`"),
        "arms": attr.string_list(mandatory = True, configurable = False, doc = "the kernel's `arm`s, each as the JSON text `arm` returns"),
        "data": attr.label_list(allow_files = True, configurable = False, doc = "what the pair imports and reads"),
        "timeout": attr.string(default = "moderate", values = ["short", "moderate", "long", "eternal"], configurable = False, doc = "the kill timeout of an arm's first run"),
    },
)
