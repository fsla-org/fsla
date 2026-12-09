"""THE CARRY'S ARM KEY, kernel and declarations (docs/specs/kernels/carry.md). An arm is a compiled form: the call's levels, 1 to 4 (the ruling:
every pattern at depth 1-4, its levels addressed at compile time), the CTA's channel share, the window (a form parameter,
docs/specs/kernels/window.md), whether it carries a state (a stateless call runs a form with no state I/O, docs/specs/state/format.md)
and its stamp level -- none, coarse or detail: the call's descriptor's `stamp`, above none in an internal descriptor alone
(docs/specs/measurement/stamps.md) --, each a row in canonical order, its index the row's. Its rows are written nowhere in the tree: they are what `prefill_arms.h`'s `carry_reach` reaches
over the prefill's descriptors (hardware/kernels/prefill/descriptors), which `arms_gen` writes when the build runs, as the rows file `arm_family`
reads (`//csrc/fsla:carry_plan`); a descriptor no arm covers fails the build. Each arm is its own unit (bazel/arms.bzl's `arm_family` with
`unit`): the arm header `carry_arm.cuh` defines its kernel and launch, and the op's host half (`carry.cu`) dispatches the arm the matcher
picks from the call's descriptor.
"""

CARRY_KEY = ("levels", "share", "window", "state", "stamp")

#: the arm's kernel, as the toolkit demangles its name up to the parameter list, with its template arguments the key's fields and the architecture's
#: compute capability (`@cc@`): bazel/arms.bzl generates each arm's exact pattern from it, which the SASS gate holds the binary to (every arm carried
#: once) and every declaration below is stated over
CARRY_KERNEL = ("fsla::carry::detail::carry_cta_kernel<fsla::arch::BuildTag<fsla::arch::Build{(int)@cc@}>, (int)@levels@, (int)@share@, " +
                "(int)@window@, (int)@state@, (int)@stamp@>")
