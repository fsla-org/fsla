---
id: kernels/families
spec: One design, a schedule per family: an instruction difference is an atom, a structure difference a schedule, a size the plan's, the semantics one.
applies-to:
  - "csrc/fsla/src/common/**"
  - "hardware/**"
---
## What

<a id="products-and-families"></a>A PRODUCT is a card (its file in warpline's hardware facts, found by its device name). It runs its architecture's BUILD
(`Build{cc}`), and a build belongs to a FAMILY declared on the architecture's device part, never derived from capability
flags; `blackwell` (sm_100a) is the one built.

| what differs | where it lives | selected by |
|---|---|---|
| the structure: which warps do what, the pipeline's stages and barriers, the tiling | an IMPLEMENTATION, `csrc/fsla/src/<kernel>/<family>/` | the build's family (`kernel_arms`' `impls`) |
| an instruction | an ATOM, `common/atoms/<concern>.cuh`, its body per family where it is defined | the compiling architecture's instruction flags |
| a size: tiles, stages, warps, the window | the kernel's plan at the build | the build's numeric facts and the declaration's arm |
| what the computation is | the kernel's shared semantics, `<kernel>/`, one fp64 oracle | nothing |

The capability rows hold only what is read. Each kernel has ONE ENTRY: it finds the device's card from its tensors'
device (admitted once a process), branches once to the card's build at compile time and launches the family's
implementation; the caller passes no fact. <a id="shared-facts"></a>Kernels that must agree on a fact share its code: the
planning launch, the carry and the intra are compiled at the window the matcher picks, a form parameter of their arms
([window](window.md#compiled-form)).

<a id="layout"></a>WHERE A FAMILY'S PARTS LIVE:

| what | where |
|---|---|
| a kernel's contract, op, declarations and tests | `csrc/fsla/src/<kernel>/`, `fsla/ops/<kernel>.py` |
| its implementation for a family: sources, `arms.bzl` (key, kernel pattern), allowances, matcher, `tests/` | `csrc/fsla/src/<kernel>/<family>/` |
| an atom | `csrc/fsla/src/common/atoms/<concern>.cuh`, a body per family where the instruction differs |
| the architecture | `hardware/parts/device/<family>_<sm>.json` |
| the contract a family serves | `hardware/kernels/<op>/descriptors/<family>_*.json` |
| a kernel's work function | `measure/floors/<family>/` |
| a kernel's implementation spec, a family's guides | `docs/specs/kernels/<kernel>/<family>.md`, `docs/guides/<family>/` |

<a id="adding-a-family"></a>A FAMILY IS ADDED by: its device part (`hardware/parts/device/<family>_<sm>.json`, its facts
warpline's, which puts its architecture in `BUILT_ARCHS`, `bazel run //:flags_update`, and the gate's `--//bazel:cuda_archs`
in `.bazelrc`); warpline's card of it as `CARD` (`bazel/floor.bzl`); for each kernel it implements, `<kernel>/<family>/` and the
family in the kernel's `impls`, the kernel in `KERNELS` (`bazel/arms.bzl`) and its matcher in `CONTRACT_FAMILIES`; and the
descriptors it serves. No other family's files move ([implementing a kernel](../../guides/implementing-a-kernel.md)).

## Why

Blake (2026-12-13): "blackwell should be structured in such a way that its in like blackwell/ and in the future we can extend to
more architectures"; on the layout `<kernel>/<arch>/`, the kernels staying as interfaces: approved ("lgtm").
