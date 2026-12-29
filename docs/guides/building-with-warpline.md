# Building a kernel with warpline

<a id="in-the-kernel"></a>A kernel's component is built in the kernel, in the form it will live in, and the kernel reports what it measures itself.
The loop is the same for every kernel: CHECK it statically, COUNT it from its SASS, and read its DEVICE RUNS against
its floor (and STAMP it, optionally, when a question needs real wait durations on the card), then track both work and execution gaps during the climb. <a id="warpline-owns"></a>warpline (the module `MODULE.bazel` pins) owns
the stamps, the static checkers, the run layer and the floor; this tree owns the kernel, its declarations, its implementation
spec's irreducible work and the wiring. The rules are [`rules/kernels/process.md`](../rules/kernels/process.md) and
[`rules/kernels/measurement.md`](../rules/kernels/measurement.md).

## The timeline

A composed kernel is read by its TIMELINE -- each warp's instructions on its multiprocessor's clock, what each waits on
and what releases it, the roles beside one another -- stepped through like a debugger. It is warpline's trace: each
warp's stamps through the kernel's tracer, compiled into the kernel's stamped arm alone, recorded by the kernel's `:inspect`
stamped runs and read with warpline's `path`, `window` and `rates`. A floor is quoted from warpline's floor of the
kernel's instruction stream ([floors](floors.md)): what its launch executed at the card's best rates, which says how far the
run is from its own instructions, not how little a form could execute; the irreducible work its implementation spec states
says that.

## 1. Stamp, at a stamp level (optional)

A stamped run is optional, never required of a kernel ([`rules/kernels/measurement.md`](../rules/kernels/measurement.md)): a kernel is measured by its time, its counters and warpline's floor of its own instruction stream, and takes a stamp level when a question needs real wait durations on the card. warpline maintains the stamps either way.

A kernel takes its STAMP LEVEL as a template argument, a field of its arm key ([`stamps.md`](../specs/measurement/stamps.md)):
warpline's stamps are compiled into its arms above none and to nothing in its arm at none, one source. The level is the
call's descriptor's, never a run-time flag and no build switch, so the unstamped arm's SASS is the plain twin's, the
library's clock rule refuses any clock read in it, and the stamped arm's cost is read beside it in the same library. Only an
internal descriptor states a level above none, so the tree's own library links a kernel's stamped arm and a wheel links
none. A stamped arm marks every warp's launch entry and exit at fixed slots of its row; a component's own region is
further stamps at the same or a finer level.

## 2. Check statically, in the gate

Each kernel's `:check` (declared beside it by `kernel_checks`) runs warpline's comparison of the kernel's own units against
its declarations ([ptxas signatures](ptxas-signatures.md)); `bazel test --config=gate //...` runs it with no device, so a
commit that breaks a kernel's static checks is refused.

## 3. Count from SASS

A component's counts are stated before code ([components](components.md#stating-a-component): instructions by warpline's opcode
classes, wavefronts, the tensor floor) and then read from the build with no device: `bazel run @warpline//:cli -- manifest <binary> --text
--kernel REGEX` prints a kernel's figures, a path a line (each loop's class counts among them), and `-- held` what each
loop holds live. A listing is read by its views: `bazel run @warpline//:cfg -- <listing>` prints a function's control-flow graph
(blocks, edges and loops priced in instructions, with `--counters DIR` the profiler's counts on them), `bazel run @warpline//:chain -- <listing> --at PC|FILE:LINE`
follows one dependency to its producers and consumers, and `bazel run @warpline//:sass_diff -- OLD NEW` prints what a change did
to a kernel, its loops matched across the two builds; `--encoding` and `chain` read the scheduling bits from the listing's `encoded` output group
(`bazel build //:listing --output_groups=+encoded`). A count that misses its line restates the line with its cause, in the commit that reads it. A stated line
names the region it is read against: a component's `@region` in the kernel's instruction stream, its phase where its stamps
are.

## 4. The device runs, against the floor

The device runs are the kernel's measurements next to it ([floors](floors.md#a-kernels-measurements)): `bazel build
--gpu_work //csrc/fsla/src/<kernel>:time` times it on its cells, one session (each call's GPU time, one CUDA graph replay of it, and its kernels' windows where the session traces; `:time.<cell>` a cell's own, `:time.store` stores the session),
`bazel build --gpu_work //csrc/fsla/src/<kernel>:inspect` runs the unstamped arm profiled and the stamped arm, the call's reps back
to back, overlapped into one view, on a platform its needs route it to; `python -m warpline summary` reads a stamped launch's
record. The time is read against the kernel's FLOOR: warpline's floor of what the cell's launch executed (its counters
session, `inspect.counters`), at the time's clock (`:floor` and `:floor.<cell>`, `kernel_floor`: warpline's
`warpline_run_floor_test` over each cell's record of the `:time` session and its counters session), and the instruction
stream's counts against the irreducible work ([floors](floors.md#how-a-run-becomes-a-floor)).

## 5. Hill climb

Check each change against the fixed instruction budget and the execution floor. Identify
which stream binds, which phase idles it and which counts exceed the work the cell requires.
Check both ends of the regime. Before proceeding with a gap or accepting a release, follow
the [component gates](../rules/kernels/development-order.md#moving-on).

Use small timings to guide iteration. Profile when they disagree with predictions or expose a
bottleneck. Run the full oracle and sanitizer at the batch correctness checkpoint. Preserve the
first-run timeout and targeted checks for changed handoffs. Keep individual steps reproducible.
Blake (2026-12-19): "We don't need to run the oracles every time if we are just hill climbing just
time and we can find correctness at the end as one batch pass".
