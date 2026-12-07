"""THE INTRA'S ARM KEY and arms (docs/specs/kernels/intra.md). An arm is a compiled form: the call's value channels, the stored width its
values are padded to, 32, 64, 96 or 128 (the value step's N, the slices' accumulators: docs/specs/kernels/intra.md#whole-width), and the
window (a form parameter, docs/specs/kernels/window.md), each a row in canonical order, its index the row's. The depth, the level widths and
the read heads a write head are run time. Its rows are not written by hand: they are what `prefill_arms.h`'s `intra_reach` reaches over the
prefill's descriptors (hardware/kernels/prefill/descriptors), which `arms_gen` writes when the build runs, as the rows file `arm_family` reads (`//csrc/fsla:intra_plan`); a descriptor no arm covers fails
the build. The intra's kernel is not built: its family has no unit and an empty selection (bazel/arms.bzl's `arm_family` with
`built = False`), and the op refuses by name (`fsla.ops._ext.not_built`).
"""

INTRA_KEY = ("channels", "window")
