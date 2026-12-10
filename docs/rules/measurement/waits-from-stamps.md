---
id: measurement/waits-from-stamps
rule: A claim that one role waits on another cites the waiting role's stamped wait at the barrier the other arrives on, never the span of a stamped phase.
applies-to:
  - "measure/**"
  - "csrc/fsla/src/**"
enforced-by: review: whether a claim's receipt is a stamped wait is a reading (warpline's `summary` names no longest chain while a role's waits are unstamped)
guide: docs/guides/measuring.md
---
A phase's span holds whatever its warps did between its stamps. A wait is read from the waiting role's own wait stamps at
the barrier and the releasing role's arrival there: `warpline summary`'s waits by barrier, `warpline path`'s blocking waits
and their releasers.

## Good

The folds' waits at their slots' full barriers, read in `warpline summary` beside the supply's arrivals on them, are the
receipt for "the folds wait on the supply".

## Bad

"The supply idles at its empty barriers": its `wait empty` phase is long, and the phase spans the slot's close.
