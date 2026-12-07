"""THE PREFILL'S READOUT'S ARM KEY and arms (docs/specs/kernels/intra.md#readout). An arm is the call's levels, 1 to 4 (the reader
factor's product unrolled at compile time), each a row in canonical order, its index the row's. The value width, the heads and the tokens are
run time. Its rows are not written by hand: they are what `prefill_arms.h`'s `readout_reach` reaches over the prefill's descriptors
(hardware/kernels/prefill/descriptors), which `arms_gen` writes when the build runs, as the rows file `arm_family` reads (`//csrc/fsla:readout_plan`); a descriptor no arm covers
fails the build. The readout's kernel is not built: its family has no unit and an empty selection (bazel/arms.bzl's `arm_family` with
`built = False`), and the op refuses by name (`fsla.ops._ext.not_built`).
"""

READOUT_KEY = ("levels",)
