---
id: measurement/stamps
spec: A kernel's stamp level is a fact of its call's descriptor that its matcher maps to an arm; an unstamped arm has none, and only an internal descriptor states a level above none.
applies-to:
  - "csrc/fsla/src/common/stamp_rows.cuh"
  - "csrc/fsla/src/*/*_stamps.cuh"
  - "csrc/fsla/src/*/arms.bzl"
---
## What

A kernel's STAMP LEVEL is a fact of its call's descriptor (`stamp`, a call fact of the prefill's schema: 0 none, 1 coarse,
2 detail), which each kernel's matcher maps to an arm: the kernel takes the level as a template argument
(`carry_plan_kernel<Build, LEVELS, STAMP>`), so a stamped kernel and an unstamped one are arms of one source and no build
switch exists. THE OP HANDS ITS ONE DESCRIPTOR TO EVERY KERNEL OF THE CALL, and each kernel states the levels it is
compiled at and the call's level each serves up to (`prefill_arms.h`'s `stamp_levels`): a call above a kernel's highest
level stamps that kernel at its highest (the planning launch has its coarse set alone, at coarse and at detail). COARSE is a
launch's edges and its phases' starts; DETAIL the finer marks a kernel declares for its climb, in its spec.

<a id="internal"></a>EVERY DISTRIBUTED DESCRIPTOR STATES NONE (the part `unstamped`); a level above none is an INTERNAL
descriptor's alone (`hardware/kernels/<kernel>/descriptors/internal/`, the part `stamped`: the few measured cases, a
descriptor each), so the tree's own library links the stamped arms and the distributed library, a wheel's, links none and
refuses a stamped call as outside its contract ([`build-graph.md`](../../guides/build-graph.md#two-libraries)). An unstamped
arm carries no clock read: warpline's clock rule (`clock_read`, in `//:library_sass`) refuses any but the clock instrument's,
declared beside it, and a stamped kernel's family declares its stamps' reads on its arms at a stamp level
(`arm_declaration("clock_read", ..., where = {"stamp": [1]})` in `<FAMILY>_DECLARATIONS`), which the comparison, strict,
requires in the stamped arm, so a stamped arm whose level did not reach the kernel is red. No list names the stamped
kernels. The level is the arm's, never a run-time flag: a stamp switched off by a run-time branch costs more than the
stamp. A stamped arm is for measurement alone -- a kernel's `:inspect` stamped sessions, on the same library as its
`:time`, their entry asking for it by its call's stamp level (`measure/provider.py`'s `timed`, `params["stamp_level"]`); a
timing entry's call states none. <a id="own-declarations"></a>Each arm is gated against its family's declarations, a
stamped arm's among them selected on its level.

## The API

A kernel stamps with warpline's recorder itself (`warpline/stamp.cuh`: `Cursor`, `mark`, `stamp`; its entry kinds: `kLaunchBegin`/
`kLaunchEnd`, `kPhaseBegin` and a named region's site, `kWaitBegin`/`kWaitEnd`/`kArrive` and `kIssue` for an asynchronous operation),
in its stamped arms; the library wraps none of it. Fsla keeps only the level and the rows' binding, which warpline lacks (it
has no per-library, per-launch binding of a buffer's rows to the launches of several kernels):

- the level: the kernel's template argument `STAMP`, a field of its arm key; its cursor's type follows it (`Stamps<STAMP>`:
  warpline's `Cursor` above none, a cursor that stamps nothing at none, so a phase's `stamps.mark(...)` is one text) and what
  only a stamped arm does is under `if constexpr (STAMP > 0)`; warpline's headers are `//csrc/fsla:stamp_headers`;
- a kernel DECLARES ITS ROW: `inline constexpr std::uint32_t kStampCap`, the entries a warp's row holds past warpline's head (a
  mark is two entries, a stamp one; the launch's two edges are 4, a region adds what its stamps do). A warp's row is `kHead + kStampCap`
  entries, so a launch's rows are sized from what its kernel declares, never from a fixed row;
- in the kernel: `auto stamps = stamp_rows::warp_cursor<kStampCap>(blockIdx, gridDim, blockDim, threadIdx);` (this warp's cursor over its row of the running launch), then
  `stamps.mark(warpline::id(warpline::kLaunchBegin, 0))`, its regions' `stamps.stamp(warpline::id(kind, site))`, and at its exit
  `stamps.mark(kLaunchEnd)` then `stamps.close()` (the count and capacity at the row's head). A warp that never closes its row
  stamped nothing;
- a kernel at its register budget PARKS the cursor (`stamps.park(&slot[warp])`, `stamps.resume(&slot[warp])`, the whole warp converged): the 16-byte
  `Cursor<kStampCap>::Parked` is the caller's, a named tile of a stamped arm's shared-memory layout only (an unstamped arm's
  has none). The producer's math warps hold the cursor in their slot between their stamps (each stamp is the cursor back, the stamp, the
  cursor to its slot again), so the solve holds none of it in registers: the stamped LO kernel has no spill and no stack frame, as the
  shipped one; a job's window holds it in registers (a job's accumulators, under the solve's peak), where it stamps each stage's wait
  and release;
- at the launch's host site, before it on its stream: `stamp_rows::bind(stream, "kernel_name", grid, threads, kStampCap)` takes the
  launch's rows from the bound buffer (refused with no buffer, or a full one) and points the unit's row base at them (a copy into
  the unit's constant, on the stream), and says whether the site launches now (`if constexpr (STAMP > 0) { if
  (!stamp_rows::bind(...)) return; }`: an unstamped arm's launch never calls it);
- <a id="bound-before-the-first-launch"></a>A CALL OF SEVERAL LAUNCHES BINDS EVERY LAUNCH'S ROWS BEFORE ITS FIRST LAUNCH, host copies
  only, so no copy sits between two of its launches and its dependent launches overlap as an unstamped call's do. Its op runs its
  launches' host halves in the call's passes (`for _ in fsla.ops._ext.call_passes(descriptor):`, the prefill's planning launch, carry and intra,
  the carry's planning launch and carry): one for a call at the stamp level none; for a stamped call two, the first (`fsla_trace_hold`) taking
  and binding every launch's rows and launching none, the second (`fsla_trace_play`) launching each on the rows the first took and
  binding none, refused where it is not the first's call, and `fsla_trace_done` refusing a call whose second pass left a launch out
  (`stamp_rows::reach`, `hold`, `play`, `done`). A unit's row base is one constant, so a unit launched twice in one call is refused;
  a call made inside another's passes runs in them, and `fsla_trace_bind` ends a held call;
- <a id="trace-operators"></a>THE TRACE OPERATORS (`fsla_trace_*`, `csrc/fsla/trace_api.cpp`) are a registration unit of their
  own, linked by the tree's own library alone: where no stamped arm is linked, none exists. A run binds `fsla_trace_bind(entries)` (a CUDA int32 `[entries, 2]` tensor, zeroed), lists the launches since with
  `fsla_trace_launches()` (one `kernel first blocks warps cap` line each, `first` in entries) and writes a launch's record with
  `fsla_trace_write(host_entries, launch, name, plain, recorded)`. The entries a call needs are the sum over its launches of
  `blocks * warps * (kHead + cap)` (`measure/provider.py`'s `_stamped`, a stamped entry's `ready`). A stamped entry's build binds scratch rows first (`measure/provider.py`'s `_bind_scratch`): a subject's build calls its launch once, and a stamped arm refuses a launch with no rows bound. <a id="across-launches"></a>A call of several launches (the prefill's
  planning launch, carry and intra) is placed on the device's one nanosecond timer from its rows: each launch from its warps' earliest launch-begin mark to their latest launch-end mark, the call from its
  first launch's begin, and each launch's time under the one before it -- what a launch's own record cannot say, its nanosecond axis
  starting at its earliest tie. A kernel's regions are named for the record by the `declare` hook of
  `stamp_rows::write_record` (warpline's `rec.name`, `barrier`, `operation`): a kernel that stamps its edges alone declares none.
  Its `role` hook names a warp's role from its CTA and its warp, the record's `roles/<role>` its phases are under, so a kernel
  of several roles meets its work function's `role/phase` keys (the producer's and the carry's by warp, the planning launch's `search` and
  `writers` by CTA: each kernel's sites, names and roles in its `<kernel>_stamps.cuh`); a kernel of one role is `warp`.

A kernel at its register cap keeps its cursor out of the peak: `cursor.park(slot)` before a role's body and `cursor.resume(slot)` after it
(warpline's, its stamping guide's park and resume; the slot a warp's own 16 bytes in shared memory a stamped arm alone carries, in a tile's
slack so its tiles and rings are the unstamped arm's). The planning launch carries the coarse set alone: each warp marks its launch's edges and each phase's start (the search's `cell`, `keys`, `chunks`, `entries`, `boxes`, `least`; a writer's `stage`, `wait`, `write`), nothing inside a loop: its sites, names and roles in its stamps header. The carry stamps each warp's role phase (`fold`, `read`, `supply`, after the plan is read) and,
inside it, its regions, waits and arrivals a window, the cursor parked across the role's body and each group of stamps taking it back and parking it
again ([carry](../kernels/carry.md#the-stamps)): its sites, names, barriers and roles in its stamps header. The producer stamps
each warp's phases (`load`; a job's `window`, `solve`, `epilogue`) and every wait and arrival beside them: a stage's FULL wait
and EMPTY release by the math warps, the loader's EMPTY wait and the copies it issues (an operation each stage, its landing
the FULL wait's end), the CTA's two `__syncthreads` and a bias row's rendezvous (each a rendezvous, its end after
`after_wait`), so the record's waits, arrivals and path are measured, not inferred: its sites, names and barriers in its
stamps header. The intra stamps its roles'
phases and, inside them, its regions (a trip, a consumer's level and value steps, the producer's writer factors: warpline's user
kinds named `X.begin` and `X.end`), its waits on each barrier, its arrivals and its copies' issues, its row sized for a whole
window of trips: its sites, names, barriers and operations in its stamps header.

## Why

Blake (2026-11-29): "i thought they are supposed to generally eb controlled by a compile flag so in actual prod they arent
used". Blake (2026-12-02), on binding a call's launches' rows: "'Make all the copies before the first launch' is ok".
Blake (2026-12-07), on the form: "we should make stamping part of the descriptor (a list of enums stamp level or something we
match to compile against)"; "could we support like 'internal' descriptors that are not distributed, and then just have a few
custom descriptors ... just for the cases we want to test"; "build the superset, filter the internal ones for the
distributed, rather than build twice".
