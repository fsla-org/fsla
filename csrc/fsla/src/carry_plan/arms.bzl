"""THE PLANNING LAUNCH'S ARM KEY, arms, kernel and declarations (docs/specs/kernels/planning-launch.md). An arm is the call's levels, 1 to 4
(the ruling: every pattern at depth 1-4, its levels addressed at compile time), each a row in canonical order, its index the row's. Its rows
are not written by hand: they are what `prefill_arms.h`'s `carry_plan_reach` reaches over the prefill's descriptors
(hardware/kernels/prefill/descriptors), which `arms_gen` writes when the build runs, as the rows file `arm_family` reads (`//csrc/fsla:carry_plan_plan`); a descriptor no arm
covers fails the build. Each arm is its own unit (bazel/arms.bzl's `arm_family` with `unit`): the arm header `carry_plan_arm.cuh` defines
its kernel and launch, and the op's host half (`carry_plan.cu`) dispatches the arm the matcher picks from the call's descriptor over the
selection header's arm set (`arm_switch`).
"""

load("//bazel:arms.bzl", "arm_declaration")

CARRY_PLAN_KEY = ("levels",)
#: the arm's kernel, as the toolkit demangles its name up to the parameter list, with its template argument the key's field (`@levels@`) and the
#: architecture's compute capability (`@cc@`): bazel/arms.bzl generates each arm's exact pattern from it, which the SASS gate holds the binary to
#: (every arm carried once) and every declaration below is stated over
CARRY_PLAN_KERNEL = "fsla::carry_plan::detail::carry_plan_kernel<fsla::arch::BuildTag<fsla::arch::Build{(int)@cc@}>, (int)@levels@>"

#: the arms' declarations (`arm_declaration`: a rule, the count every arm's kernel may keep, why): the work function's 64-bit counts (`carry_product`'s
#: leaves, the binomial's trials), the one text the host's search shares, up to twelve at three and four levels (none at one and two); and
#: the writers' spin on the search's flag, a load read in its own trip by construction
CARRY_PLAN_DECLARATIONS = [
    arm_declaration("expansion_wide_integer", 12, "the work function's 64-bit counts (carry_product's leaves, the binomial's trials): one text with the " +
                                                 "host's search, a few a box, not a step (docs/specs/kernels/planning-launch.md)",
                    where = {"levels": [3, 4]}, arch = "sm_90a"),
    arm_declaration("load_in_trip", 1, "a writer's one thread spins on the search's flag (ld.acquire.gpu, a nanosleep a trip): the load is the wait " +
                                       "(docs/specs/kernels/planning-launch.md)", arch = "sm_90a"),
]

#: THE STAMPED VARIANT'S, each in place of the shipped one of the same rule and arms (docs/specs/measurement/stamps.md): its warps' phase stamps change
#: the compiler's code; the work function's counts keep no 64-bit expansion at one and two levels, the three- and four-level arms' kept
CARRY_PLAN_STAMPED_DECLARATIONS = [
    #: THE STAMPS THEMSELVES: a mark reads the SM's cycle counter and the global timer (warpline's `clock_read`, which the shipped build
    #: refuses and this declaration, strict, requires: a stamped variant whose switch did not reach the kernel is red)
    arm_declaration("clock_read", 64, "the kernel's coarse stamps, its launch's edges and its phases': each mark reads the cycle counter " +
                                      "and the global timer (docs/specs/measurement/stamps.md)"),
    arm_declaration("expansion_wide_integer", 12, "the work function's 64-bit counts (carry_product's leaves, the binomial's trials), the stamped " +
                                                  "variant's at three and four levels (docs/specs/measurement/stamps.md)",
                    where = {"levels": [3, 4]}, arch = "sm_90a"),
]
