---
id: kernels/mma
rule: A tensor step is one block whose width is chosen for its operands, not tied to the execution tile, within the registers and shared memory it needs; an accumulator becomes the next GEMM's operand by relayout, and an MMA phase decides coarsely then bursts statically.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //:ratchet_burst_tier; each kernel's `:check` (a branch inside a step)
guide: docs/guides/mma.md
---
## Good

An attention kernel's P relaid in place as its value step's A; the carry readout's 72-wide step, the value columns and the den's in one step.

## Bad

An accumulator moved between roles through shuffles.

## Why

Blake (2026-12-10): "64 column rule is fine to change, the point wasn't being specifically 64 it's about that we don't need to couple our wgmma execution with the execution tile size. if it fits registers and smem etc in our regimes fine with me".
