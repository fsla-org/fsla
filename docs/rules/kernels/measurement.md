---
id: kernels/measurement
rule: Each kernel is measured in its own runs -- its stamps in its stamped arm, its timing entry -- and its time is held to warpline's floor of its own instruction stream at the time's clock, its counts read against the irreducible work its implementation spec states.
applies-to:
  - "csrc/fsla/src/**"
  - "measure/**"
enforced-by: //:ratchet_coverage (every kernel's stamped run and floor), each kernel's `:floor` (`kernel_floor`, bazel/floor.bzl) and review: the counts against the irreducible work
guide: docs/guides/building-with-warpline.md
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

Count times rate is a floor, never a prediction. Real-world time is measured at the card's own clocks.

## Good

A kernel's time read against warpline's floor of what its launch executed, at the time's clock; its HBM bytes and MMAs read against the bytes and flops its implementation spec says the cell requires.

## Bad

A component timed in a stand-alone harness, a floor priced from a stored rate table, or a floor computed from a model of the design.
