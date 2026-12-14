---
id: kernels/architecture-dependencies
rule: A design names each architecture feature it rests on, and architecture choices stay where each primitive is defined, never a wider-type emulation.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //tools/lint:primitives_census_sm_100a, the census of each built architecture (an emulated primitive); review: a design's named dependencies
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

A dependency the next generation changes cites a documented fact, never an invented design. An operation an architecture lacks is a declared fact with its cost, never an `#if` branch.

## Good

The kernel's implementation spec names its tensor instruction's shapes, its register reallocation and TMA; the atoms select the instruction.

## Bad

`#if __CUDA_ARCH__ >= 900` at a call site; a bf16 multiply done in fp32 where the native instruction exists.
