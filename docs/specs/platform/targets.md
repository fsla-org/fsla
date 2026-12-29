---
id: platform/targets
spec: The library builds for Blackwell (sm_100a) only, its kernels' implementations Blackwell's; Hopper's are on the branch `hopper`, Ampere's on `ampere`.
applies-to:
  - "hardware/**"
  - "bazel/flags.bzl"
  - "csrc/fsla/src/**"
---
## What

The build is sm_100a and every GPU test and measurement runs on a B200. A kernel is its contract, its op and its declarations
on master; its implementation for an architecture's family is `csrc/fsla/src/<kernel>/<family>/`
([families](../kernels/families.md)). The [build registry](../../../bazel/arms.bzl) maps each descriptor to its Blackwell
implementations. Prefill uses planning, carry, intra and readout. Decode has its own kernel. The two producers
prepare the operands for prefill and decode respectively. The [distributed contract](support.md) lists the four
operations and their accepted call parameters. A request outside that contract fails without a fallback.
The Hopper implementations and their specs, guides and measurements are the branch `hopper` (and the carry's climb `hopper-carry`);
the Ampere family is the branch `ampere`. Neither is an input to a Blackwell design. A design names the architecture features
it rests on ([`rules/kernels/architecture-dependencies.md`](../../rules/kernels/architecture-dependencies.md)), so a later port
swaps primitives and the designs above them stay.

## Why

Blake (2026-12-13): "i think what we will do is make a remote branch with all our hopper work, clean up the hopper work, and
then make blackwell fresh"; "even though the repo today is 'hopper only' thats not how its supposed to be, the way its supposed
to work is the repo has like blackwell/ even if there is no other supported platform"; "'Hopper code off master and kept only
on a hopper branch' is what i want, but blackwell should be structured in such a way that its in like blackwell/ and in the
future we can extend to more architectures".
