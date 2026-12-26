---
id: kernels/measurement
rule: Each kernel is measured in its own runs -- its timing entry and its counters -- and its time is held to warpline's floor of its own instruction stream at the time's clock, its counts read against the irreducible work its implementation spec states.
applies-to:
  - "csrc/fsla/src/**"
  - "measure/**"
enforced-by: //:ratchet_coverage (every kernel's timing entry and floor), each kernel's `:floor` (`kernel_floor`, bazel/floor.bzl) and review: the counts against the irreducible work
guide: docs/guides/building-with-warpline.md
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

A kernel is measured by its time, its counters and warpline's floor of its own instruction stream. A stamped run is optional: a kernel has one when a question needs real wait durations on the card, and none is required of a kernel.

Count times rate is a floor, never a prediction. Real-world time is measured at the card's own clocks.

## Comparing timings during a climb

Use the fast timing cells to guide iteration. Runs on different physical GPUs of the same model can
support a decision when the workloads and settings are comparable. Keep the device and spread with
each result. A change of GPU alone is no reason to repeat a control. If noise or a change in conditions
could reverse the decision, repeat only the comparison needed to resolve it.

Reserve same-card runs primarily for final head-to-head numbers, such as comparisons with FlashAttention.

## Good

A kernel's time read against warpline's floor of what its launch executed, at the time's clock; its HBM bytes and MMAs read against the bytes and flops its implementation spec says the cell requires.

## Bad

A component timed in a stand-alone harness, a floor priced from a stored rate table, or a floor computed from a model of the design.

## Why

Blake, 2026-12-17: "is the warpline stamping even a useful thing we use anymore? should we keep it in the kernels if it jsut
increases compile times and ocmpelxity / spills? i think it can stay as a mainmtinaned feature, but requiring adoption for all
checked in code seems to not be how we are iterating well"; and, on the plan to keep it a maintained feature and require it of
no kernel: "sounds fine".
