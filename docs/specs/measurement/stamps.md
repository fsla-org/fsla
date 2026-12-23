---
id: measurement/stamps
spec: A kernel's stamp level is a fact of its call's descriptor that its matcher maps to an arm; an unstamped arm has none, and only an internal descriptor states a level above none.
applies-to:
  - "csrc/fsla/src/common/stamp_rows.cuh"
---
## What

A kernel's STAMP LEVEL is a fact of its call's descriptor (`stamp`, a call fact of the prefill and decode schemas: 0 none, 1 coarse,
2 detail), which each kernel's matcher maps to an arm: the kernel takes the level as a template argument
(a key field of its arm, `stamp`), so a stamped kernel and an unstamped one are arms of one source and no build
switch exists. THE OP HANDS ITS ONE DESCRIPTOR TO EVERY KERNEL OF THE CALL, and each kernel states the levels it is
compiled at and the call's level each serves up to, in its implementation's matcher: a call above a kernel's highest level
stamps that kernel at its highest. COARSE is a
launch's edges and its phases' starts; DETAIL the finer marks a kernel declares for its climb, in its spec.

<a id="internal"></a>EVERY DISTRIBUTED DESCRIPTOR STATES NONE (the part `unstamped`); a level above none is an INTERNAL
descriptor's alone (`hardware/kernels/<kernel>/descriptors/internal/`, the part `stamped`: the few measured cases, a
descriptor each), so the tree's own library links the stamped arms and the distributed library, a wheel's, links none and
refuses a stamped call as outside its contract ([`build-graph.md`](../../guides/build-graph.md#two-libraries)). An unstamped
arm carries no clock read: warpline's clock rule (`clock_read`, in each kernel's `:check`) refuses any but the clock instrument's,
declared beside it, and a stamped kernel's family declares its stamps' reads on its arms at a stamp level
(`allow("clock_read", ..., where = {"stamp": [1]})` in its `kernel_checks`), which the comparison, strict,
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
- every computational arm calls `stamp_rows::launch_kernel<Stamp, kStampCap>(config, kernel, name, args)` in its own
  compilation unit. A stamped arm takes rows and copies their base into the unit's constant on the launch stream. An
  unstamped arm uses `launch_kernel<Stamp>` and takes no rows. Outside a held call both launch immediately;
- <a id="bound-before-the-first-launch"></a>**Bind before the first launch.** Prepare operands once and call
  `fsla.ops._ext.call_passes(descriptor, launch)`. An ordinary call runs once without trace operators. The outermost
  traced call owns two passes on its host thread. Nested calls participate in the current pass. During
  `fsla_trace_hold` only stamped arms bind rows and **no arm launches**. During `fsla_trace_play` every arm launches
  once in order, with no row copies between launches. In prefill the planning launch and carry bind their rows
  before all four launches. Intra and readout consume no positions in the stamped list. Replay checks
  each stamped unit, kernel, grid size, warp count and capacity. A repeated stamped unit would overwrite its own base
  and is refused. `fsla_trace_done` checks the count before returning the play result. An exception in either pass
  calls `fsla_trace_reset` to discard the incomplete recording and restore live execution before propagating the error;
- a recording owns its row tensor and the shared unit constants exclusively from bind to reset or rebind. Another
  thread cannot bind concurrently. A stamped launch uses the binding's device and stream outside graph capture.
  Rebinding during a held call is refused. Reset, rebind and thread exit drain queued work on that stream before
  releasing the tensor and copy sources. Ordinary calls on other threads remain independent;
- <a id="trace-operators"></a>THE TRACE OPERATORS (`fsla_trace_*`, `csrc/fsla/trace_api.cpp`) are a registration unit of their
  own, linked by the tree's own library alone: where no stamped arm is linked, none exists. A run binds `fsla_trace_bind(entries)`
  (a zeroed, contiguous CUDA int32 `[entries, 2]` tensor with an 8-byte aligned base), lists the launches since with
  `fsla_trace_launches()` (one `kernel first blocks warps cap` line each, `first` in entries) and writes a launch's record with
  `fsla_trace_write(host_entries, launch, name, plain, recorded)`. The entries a call needs are the sum over its launches of
  `blocks * warps * (kHead + cap)` (`measure/provider.py`'s `_stamped`, a stamped entry's `ready`). A stamped entry's build binds scratch rows first (`measure/provider.py`'s `_bind_scratch`): a subject's build calls its launch once, and a stamped arm refuses a launch with no rows bound. <a id="across-launches"></a>A call of several launches (the prefill's
  stamped planning launch and carry) is placed on the device's one nanosecond timer from its rows: each launch from its warps' earliest launch-begin mark to their latest launch-end mark, the call from its
  first launch's begin, and each launch's time under the one before it -- what a launch's own record cannot say, its nanosecond axis
  starting at its earliest tie. A kernel's regions are named for the record by the `declare` hook of
  `stamp_rows::write_record` (warpline's `rec.name`, `barrier`, `operation`): a kernel that stamps its edges alone declares none.
  Its `role` hook names a warp's role from its CTA and its warp, the record's `roles/<role>` its phases are under, so a kernel
  of several roles records each phase under its role, `role/phase` (the producer's and the carry's by warp, the planning launch's `search` and
  `writers` by CTA: each kernel's sites, names and roles in its `<kernel>_stamps.cuh`); a kernel of one role is `warp`.

A kernel at its register cap keeps its cursor out of the peak: `cursor.park(slot)` before a role's body and `cursor.resume(slot)` after it
(warpline's, its stamping guide's park and resume; the slot a warp's own 16 bytes in shared memory a stamped arm alone carries, in a tile's
slack so its tiles and rings are the unstamped arm's). Each kernel's implementation names what it stamps -- its roles' phases and, inside them, its regions, waits, arrivals and copies -- and its sites, names, barriers and roles in its stamps header; the carry's sites are its spec's ([carry](../kernels/carry.md#the-stamps)).

## Why

Blake (2026-11-29): "i thought they are supposed to generally eb controlled by a compile flag so in actual prod they arent
used". Blake (2026-12-02), on binding a call's launches' rows: "'Make all the copies before the first launch' is ok".
Blake (2026-12-07), on the form: "we should make stamping part of the descriptor (a list of enums stamp level or something we
match to compile against)"; "could we support like 'internal' descriptors that are not distributed, and then just have a few
custom descriptors ... just for the cases we want to test"; "build the superset, filter the internal ones for the
distributed, rather than build twice".
