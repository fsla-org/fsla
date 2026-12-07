"""THE CARRY'S ARM KEY, kernel and declarations (docs/specs/kernels/carry.md). An arm is a compiled form: the call's levels, 1 to 4 (the ruling:
every pattern at depth 1-4, its levels addressed at compile time), the CTA's channel share, the window (a form parameter,
docs/specs/kernels/window.md) and whether it carries a state (a stateless call runs a form with no state I/O, docs/specs/state/format.md),
each a row in canonical order, its index the row's. Its rows are written nowhere in the tree: they are what `prefill_arms.h`'s `carry_reach` reaches
over the prefill's descriptors (hardware/kernels/prefill/descriptors), which `arms_gen` writes when the build runs, as the rows file `arm_family`
reads (`//csrc/fsla:carry_plan`); a descriptor no arm covers fails the build. Each arm is its own unit (bazel/arms.bzl's `arm_family` with
`unit`): the arm header `carry_arm.cuh` defines its kernel and launch, and the op's host half (`carry.cu`) dispatches the arm the matcher
picks from the call's descriptor.
"""

load("//bazel:arms.bzl", "arm_declaration")

CARRY_KEY = ("levels", "share", "window", "state")

#: the arm's kernel, as the toolkit demangles its name up to the parameter list, with its template arguments the key's fields and the architecture's
#: compute capability (`@cc@`): bazel/arms.bzl generates each arm's exact pattern from it, which the SASS gate holds the binary to (every arm carried
#: once) and every declaration below is stated over
CARRY_KERNEL = ("fsla::carry::detail::carry_cta_kernel<fsla::arch::BuildTag<fsla::arch::Build{(int)@cc@}>, (int)@levels@, (int)@share@, " +
                "(int)@window@, (int)@state@>")

#: the arms' declarations (`arm_declaration`: a rule, the count every arm's kernel may keep, why)
CARRY_DECLARATIONS = []

#: THE STAMPED VARIANT'S, each in place of the shipped one of the same rule and arms (docs/specs/measurement/stamps.md)
CARRY_STAMPED_DECLARATIONS = [
    #: THE STAMPS THEMSELVES: a mark reads the SM's cycle counter and the global timer (warpline's `clock_read`, which the shipped build
    #: refuses and this declaration, strict, requires: a stamped variant whose switch did not reach the kernel is red)
    arm_declaration("clock_read", 64, "the kernel's stamps, its launch's edges and its warps' phases in the call's middle windows: each mark reads " +
                                      "the cycle counter and the global timer (docs/specs/measurement/stamps.md)"),
]
