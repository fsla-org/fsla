# Debugging a hang or a race

How a device hang, a race or a run-to-run-varying count is found. The rules are
[`rules/kernels/warp-collectives.md`](../rules/kernels/warp-collectives.md),
[`rules/testing/sanitizer.md`](../rules/testing/sanitizer.md) and [`rules/testing/first-run.md`](../rules/testing/first-run.md).

## Diagnose with the instruments, within the first hour

No GPU program runs by hand: a hang or a race is diagnosed by graph actions, each routed by its needs and its worker
holding the card.

- `compute-sanitizer --tool synccheck|racecheck|memcheck` on the kernel's one-CTA cells (`bazel test --gpu_work //csrc/fsla/src/<kernel>:sanitize`)
  for barrier misuse, shared-memory hazards and addressing;
- the kernel's stamped run (warpline's records, its `:inspect`, [floors](floors.md#a-kernels-measurements)) for where each warp stood.

Device `printf` flushes only on kernel completion, useless for a hang; a bounded loop with `__trap()` turns a hang into a
fault but skips barriers. A hang or a varying count is diagnosed with the sanitizer or a trace, never by inspection
alone, and the run's output is kept with the finding.

## The first run

New or changed device code first runs under a kill timeout (a test target's timeout, its waits bounded); a hang is
killed, never waited on. A shuffle placed as an operand of a short-circuit `||` ran on only the lanes that evaluated it;
the warp hung, the display driver stopped answering, and the host had to be restarted.

## Warp collectives and fences

- Never a warp collective (`__shfl_sync`, `__ballot_sync`, `ldmatrix`, `__syncwarp`) inside a short-circuit (`&&`, `||`,
  `?:`) or a lane-divergent predicate: `part && lane_broadcast(x)` splits the warp at an instruction that needs every
  lane, and the split never completes -- a hang that survives removing every explicit wait. Hoist the collective;
  predicate its result.
- Trace the payload separately from the flag. Identify each writer, the publication, the matching
  acquire and each reader. A leader's fence alone cannot publish peer writes. A shuffle alone
  cannot make its acquire visible to peers. If lanes rely on their own fences, check that each
  writer fences before publishing and each reader fences before loading.
- For example, in the prefill producer each CTA finishes its counter updates and synchronizes.
  One lane increments the writer's completion count with a GPU-scope acquire-release atomic.
  The final increment observes the preceding increments through that atomic chain. The warp
  synchronizes after the increment, then broadcasts the count. Its participating lanes can read
  the completed counters. The barrier orders these accesses. The broadcast selects the last run.
  This argument covers ordinary global accesses within that warp. Check asynchronous completion
  and proxy fences separately for tensor and copy operations.
- Shared stores handed to another warp's step are fenced (`publish_fence()`) before the arrival that hands them over; a
  four-producer form without it failed by a different count each run.
- A region marked `//: @barrier-free <reason>` ... `//: @barrier-free-end` holds no CTA or grid barrier.

## Races the sanitizer finds

Zero hazards: a benign race (every warp storing the same word) is not tolerated -- one warp writes and the readers stand
behind an edge. A target killed under the sanitizer is a failing gate, never a resource problem: racecheck exhausting the
host on `cp.async` was a hazard's own signature. Racecheck does not finish on mbarrier pipelines; the lane runs memcheck,
synccheck and initcheck.

A pad that overruns into a neighbour's words stays in bounds, so memcheck passes, and even a zero atomic add is a
read-modify-write that races the next window's copy; the kernel's exact oracle check is what fails on it.
