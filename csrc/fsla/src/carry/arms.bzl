"""THE CARRY'S ARM KEY and arms (docs/specs/kernels/carry.md). An arm is a compiled form: the call's levels, 1 to 4 (the ruling: every
pattern at depth 1-4, its levels addressed at compile time), the CTA's channel share, the window (a form parameter,
docs/specs/kernels/window.md) and whether it carries a state (a stateless call runs a form with no state I/O, docs/specs/state/format.md),
each a row in canonical order, its index the row's. Its rows are written nowhere in the tree: they are what `prefill_arms.h`'s `carry_reach` reaches
over the prefill's descriptors (hardware/kernels/prefill/descriptors), which `arms_gen` writes when the build runs, as the rows file `arm_family` reads (`//csrc/fsla:carry_plan`); a descriptor
no arm covers fails the build. The carry's kernel is not built: its family has no unit and an empty selection (bazel/arms.bzl's
`arm_family` with `built = False`), and the op refuses by name (`fsla.ops._ext.not_built`).
"""

CARRY_KEY = ("levels", "share", "window", "state")
