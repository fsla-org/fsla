"""THE PRODUCER'S ARM KEY and arms (docs/specs/kernels/producer.md). An arm is the call's form of the lo plane: `lo` 1 with a gradient
(the lo plane and the gain written), 0 without, each a row in canonical order, its index the row's. Its rows are written nowhere in the tree: they
are what `produce_arms.h`'s `produce_reach` reaches over the producer's forward descriptors (hardware/kernels/produce, `lo` 0) and its
backward profile's (hardware/kernels/produce_backward, `lo` 1), which `arms_gen` writes when the build runs, as the rows file `arm_family` reads (`//csrc/fsla:produce_plan`). The producer's
kernel is not built: its family has no unit and an empty selection (bazel/arms.bzl's `arm_family` with `built = False`), and the op
refuses by name (`fsla.ops._ext.not_built`).
"""

PRODUCE_KEY = ("lo",)
