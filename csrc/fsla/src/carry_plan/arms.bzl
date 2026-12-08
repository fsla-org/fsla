"""THE PLANNING LAUNCH'S ARM KEY, arms and kernel (docs/specs/kernels/planning-launch.md). An arm is the call's levels, 1 to 4
(the ruling: every pattern at depth 1-4, its levels addressed at compile time), and its stamp level, none or coarse (the call's descriptor's
`stamp`, above none in an internal descriptor alone: docs/specs/measurement/stamps.md), each a row in canonical order, its index the row's. Its rows
are not written by hand: they are what `prefill_arms.h`'s `carry_plan_reach` reaches over the prefill's descriptors
(hardware/kernels/prefill/descriptors), which `arms_gen` writes when the build runs, as the rows file `arm_family` reads (`//csrc/fsla:carry_plan_plan`); a descriptor no arm
covers fails the build. Each arm is its own unit (bazel/arms.bzl's `arm_family` with `unit`): the arm header `carry_plan_arm.cuh` defines
its kernel and launch, and the op's host half (`carry_plan.cu`) dispatches the arm the matcher picks from the call's descriptor over the
selection header's arm set (`arm_switch`).
"""

CARRY_PLAN_KEY = ("levels", "stamp")
#: the arm's kernel, as the toolkit demangles its name up to the parameter list, with its template arguments the key's fields (`@levels@`, `@stamp@`) and the
#: architecture's compute capability (`@cc@`): bazel/arms.bzl generates each arm's exact pattern from it, which the kernel's `:check` holds its
#: units to (every arm carried once) and every allowance beside the kernel (BUILD.bazel's `kernel_checks`) is stated over
CARRY_PLAN_KERNEL = "fsla::carry_plan::detail::carry_plan_kernel<fsla::arch::BuildTag<fsla::arch::Build{(int)@cc@}>, (int)@levels@, (int)@stamp@>"
