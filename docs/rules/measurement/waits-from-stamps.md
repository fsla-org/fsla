---
id: measurement/waits-from-stamps
rule: A claim that one role waits on another cites either the waiting role's stamped wait at the barrier the other arrives on or warpline's per-region stall counters at the waiting instruction, never the span of a stamped phase and never a model alone.
applies-to:
  - "measure/**"
  - "csrc/fsla/src/**"
enforced-by: review: whether a claim's receipt is a stamped wait or a stall counter at the waiting instruction is a reading (warpline's `summary` names no longest chain while a role's waits are unstamped)
guide: docs/guides/measuring.md
---
A phase's span holds whatever its warps did between its stamps. A wait is read from the waiting role's own wait stamps at
the barrier and the releasing role's arrival there: `warpline summary`'s waits by barrier, `warpline path`'s blocking waits
and their releasers. Where the kernel has no stamped run, warpline's per-region stall counters at the waiting instruction (the stall reasons it counts in the waiter's region of the instruction stream) are the receipt.

## Good

The folds' waits at their slots' full barriers, read in `warpline summary` beside the supply's arrivals on them, are the
receipt for "the folds wait on the supply"; so are the folds' stall counters at the instruction that waits on that barrier.

## Bad

"The supply idles at its empty barriers": its `wait empty` phase is long, and the phase spans the slot's close; so is a claim from a model of the pipeline with no stamp or counter behind it.

## Why

Blake, 2026-12-17: "is the warpline stamping even a useful thing we use anymore? should we keep it in the kernels if it jsut
increases compile times and ocmpelxity / spills? i think it can stay as a mainmtinaned feature, but requiring adoption for all
checked in code seems to not be how we are iterating well"; and, on the plan to keep it a maintained feature and require it of
no kernel: "sounds fine".
