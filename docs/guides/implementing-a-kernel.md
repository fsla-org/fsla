# Implementing a kernel for an architecture's family

How this repository takes a kernel's implementation for an architecture's FAMILY (`blackwell`: sm_100a, the one built). A kernel
is its contract, its op and its declarations, in `csrc/fsla/src/<kernel>/` and `fsla/ops/<kernel>.py`; its implementation for a
family is `csrc/fsla/src/<kernel>/<family>/`. The planning launch, carry, intra, readout, decode and producer have Blackwell
implementations. Where each part lives is
[`specs/kernels/families.md`](../specs/kernels/families.md#layout); this page is the order to build one in, each step naming the rule
or spec that governs it. The design is the owner's ([`rules/kernels/process.md`](../rules/kernels/process.md)): an implementation
builds an approved design and makes no design pick of its own.

## Adding a family

Start from the [family declarations](../specs/kernels/families.md#adding-a-family). Register the device part,
regenerate the flags with `bazel run //:flags_update`, set the gate architecture and select the card in
[`bazel/floor.bzl`](../../bazel/floor.bzl). Follow the steps below for each kernel. Regenerate the summary
with `bazel run //:readme_update` and the full contract with `bazel run //:support_update`.

| What the build checks | Where to look |
| --- | --- |
| The binary contains only built architectures and ships no PTX | [Closed build](../specs/build/closed-world.md), `//:library_checks.closed_world`, [runtime admission](../../csrc/fsla/src/common/arch_runtime.cu) |
| Every supported descriptor selects an implementation | [Descriptors](../specs/interface/descriptors.md) and the family matchers evaluated by `arms_gen` |
| Each arm has its own translation unit | [Build rule](../rules/build/one-arm-per-unit.md), `//csrc/fsla:ast_grep` and `//:lint_standards` |
| An unsupported call fails before that kernel launches | [Entry checks](../rules/interface/seam-refuses.md) and [descriptor validation](../../fsla/ops/descriptor.py) |
| A kernel declares its tests, sanitizer, timing and performance checks | [Checklist](../rules/kernels/checklist.md) and `//:ratchet_coverage` |

## 1. The implementation spec

The owner reviews and approves `docs/specs/kernels/<kernel>/<family>.md` before code. Use the front matter in the
shared documentation rule `documentation/rules-and-specs`. The spec's `applies-to` covers the implementation's
directory (`csrc/fsla/src/<kernel>/<family>/**`). Before the first family source
exists, scope the spec to the kernel's tracked op entry. Add the family glob with its first tracked source. This keeps
every glob resolvable while the owner reviews the design before code. Its What gives the roles
and what each warp does, the pipeline's stages and barriers, the tiling, the registers and shared memory, the architecture
features it rests on ([`rules/kernels/architecture-dependencies.md`](../rules/kernels/architecture-dependencies.md)), and THE
IRREDUCIBLE WORK: on each of the kernel's cells, the HBM bytes that must move, the tensor-core flops and the reductions the
semantics require, as numbers, each with its derivation in a line or two
([`specs/kernels/families.md`](../specs/kernels/families.md#the-irreducible-work)) -- what the compiled kernel's counts are read
against in step 8. Its Why is the owner's words alone, quoted with their dates, never the author's reasoning. What holds on
every family stays in the kernel's own spec, `docs/specs/kernels/<kernel>.md`: what the kernel computes, its operands and outputs,
its oracle's rule, its stamps' sites -- the carry's ([`specs/kernels/carry.md`](../specs/kernels/carry.md)) is the form. A
family's guides (how its implementation is written, the hardware facts it rests on) are `docs/guides/<family>/`.

## 2. The rules that bind it

Run `python3 tools/agent_rules.py PATH...` on the affected paths before starting or changing scope.
The `applies-to` paths in each rule determine which implementations it covers. Shared kernel rules
apply across families. Read any additional rules scoped to the family alongside them.

Start with the [kernel process](../rules/kernels/process.md) and the
[component development order](../rules/kernels/development-order.md). Keep the approved design
and instruction targets fixed through implementation and measurement.

## 3. The device part and the descriptors

The family's architecture is its device part, `hardware/parts/device/<family>_<sm>.json`
(`hardware/parts/device/blackwell_sm100a.json`): its facts read from warpline's architecture file, its SMs and its instruction
capabilities each with its source ([`specs/platform/contract.md`](../specs/platform/contract.md),
[`specs/platform/hardware-facts.md`](../specs/platform/hardware-facts.md)). The contract the kernel serves is its op's
descriptors, `hardware/kernels/<op>/descriptors/<family>_*.json`, each composing the device part and the op's call parts
([`specs/interface/descriptors.md`](../specs/interface/descriptors.md)); a context the kernel does not serve yet is an owed
descriptor (`descriptors/owed/`) naming it. The support table is generated from them:

    bazel run //:support_update        # docs/specs/platform/support.md
    bazel run //:readme_update         # the summary and layer example
    bazel test //hardware/...          # the registry's checks

## 4. The arm key and the matcher

The implementation's compiled axes are its arm key, declared in `csrc/fsla/src/<kernel>/<family>/arms.bzl`: `<KERNEL>_KEY`, the
fields of a row, and `<KERNEL>_KERNEL`, the kernel's name as the toolkit demangles it ([`rules/kernels/axis-law.md`](../rules/kernels/axis-law.md),
[`rules/build/one-arm-per-unit.md`](../rules/build/one-arm-per-unit.md)). Its MATCHER maps a descriptor to an arm: a header of the
planner's, its arm half evaluated by `arms_gen` over the contract, the matcher's tag in `csrc/fsla/src/common/plan/kernel_arms.h`
and its entry in `bazel/arms.bzl`'s `CONTRACT_FAMILIES`; a descriptor no arm covers fails the build
([`rules/kernels/descriptors.md`](../rules/kernels/descriptors.md)). The kernel's `kernel_arms` call in `csrc/fsla/BUILD.bazel`
then states the family in `impls` with the key, the rows file (`:<kernel>_arm_plan`), the arm header and the kernel pattern, and
the kernel joins `KERNELS` in `bazel/arms.bzl` ([`guides/build-graph.md`](build-graph.md#arms)).

    bazel build //csrc/fsla:<kernel>_arm_plan     # the rows the matcher reaches, and the selection record

## 5. The sources and the atoms

The implementation's sources are its directory's, a package of its own (`csrc/fsla/src/<kernel>/<family>/BUILD.bazel`) beside the
kernel's dispatch unit in `csrc/fsla/src/<kernel>/`, which dispatches over the arm set and is the call's seam
([`rules/kernels/uniform-switch.md`](../rules/kernels/uniform-switch.md),
[`rules/interface/seam-refuses.md`](../rules/interface/seam-refuses.md)); the source directories the headers and units come from
are `csrc/fsla/src.bzl`'s. An instruction is an atom, `csrc/fsla/src/common/atoms/<concern>.cuh`, one primitive a job, its body
per family only where the instruction differs ([`rules/kernels/atoms.md`](../rules/kernels/atoms.md),
[`guides/atoms.md`](atoms.md)); a card's facts reach the kernel as constants of its build
([`rules/kernels/facts-in-template.md`](../rules/kernels/facts-in-template.md)). The op module drops its refusal
(`fsla/ops/<kernel>.py`) and the device tests' `requires_kernel` markers come off in the same change
([`guides/testing.md`](testing.md#whole-call-gates)).

    bazel build //:library                        # the library at the built architectures

## 6. The allowances, the check and the SASS

The kernel's `kernel_checks` (`bazel/checks.bzl`) holds its compiled arms to what they may keep, each allowance stated with its
count and reason ([`rules/kernels/linting.md`](../rules/kernels/linting.md)); the SASS is read through warpline
([`guides/census.md`](census.md)).

    bazel test //csrc/fsla/src/<kernel>:check
    bazel build //:listing --output_groups=+sass   # the library's line listing and its SASS

## 7. The oracle, the cells and the tests

The kernel's oracle arms are its `kernel_oracle` in `csrc/fsla/src/<kernel>/BUILD.bazel`: each arm owed today, failing by the
refusal, and live once the kernel serves its cell ([`guides/testing.md`](testing.md#oracle-arms)). Its oracle arms
include a cell of every corner draw ([`rules/kernels/testing.md`](../rules/kernels/testing.md)); its unit tests are in its directory's `tests/`
([`rules/testing/tiers.md`](../rules/testing/tiers.md)), its first device run under a kill timeout
([`rules/testing/first-run.md`](../rules/testing/first-run.md)), its sanitizer rows its `kernel_sanitize`
([`rules/testing/sanitizer.md`](../rules/testing/sanitizer.md)).

    bazel test //csrc/fsla/src/<kernel>:all --build_tests_only --test_tag_filters=oracle --gpu_work

## 8. The time and the floor

The kernel's `kernel_time` times it on its cells, its `kernel_inspect` runs each cell's counters session (what one launch
executed, read off the profiler), and its `kernel_floor` holds each cell's time to the floor of that instruction stream at the
built card (`bazel/floor.bzl`'s `CARD`): every stream it executed at the card's best rate, nothing stalled and every stream
overlapped ([`rules/kernels/measurement.md`](../rules/kernels/measurement.md),
[`guides/floors.md`](floors.md#a-kernels-measurements)). Two gaps are watched: THE TIME AGAINST THE INSTRUCTION STREAM'S FLOOR
(stalls and missed overlap), and THE INSTRUCTION STREAM'S COUNTS AGAINST THE IRREDUCIBLE WORK the implementation spec states
(HBM bytes over the bytes that must move, MMAs over the flops, the warp instructions a unit of work by class and by region):
a kernel near its floor that executes far more than its work is bloated, not fast
([`guides/floors.md`](floors.md#how-a-run-becomes-a-floor)).

    bazel build //csrc/fsla/src/<kernel>:time --gpu_work
    bazel build //csrc/fsla/src/<kernel>:inspect.counters --gpu_work   # the central cell's instruction stream, priced
    bazel test //csrc/fsla/src/<kernel>:floor --gpu_work

## 9. The obligations

Every kernel holds every obligation or says why not, in its `kernel_obligations` in `csrc/fsla/src/<kernel>/BUILD.bazel`
([`rules/kernels/checklist.md`](../rules/kernels/checklist.md)); the coverage gate reads them
([`guides/tools/coverage.md`](tools/coverage.md)).

    bazel run //tools/lint:coverage
    bazel test --config=gate //...
