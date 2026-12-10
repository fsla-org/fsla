# Floors: a kernel's work, its time and its bound

How a kernel's floor gate is built (`bazel/floor.bzl`, declared next to the kernel by `bazel/measurements.bzl`). The floor is
a lower bound and predicts nothing; this tree's part is each kernel's work function and the wiring -- which cell, which card,
which time, and the line. The pricing and the judging are warpline's (`warpline.floor`, at the commit `MODULE.bazel` pins). The rule is
[`rules/kernels/measurement.md`](../rules/kernels/measurement.md).

## How work becomes a floor

- A kernel's WORK is declared by phase, each phase the whole launch's work on each stream: HBM bytes read and written,
  L2 bytes (each SM's own lines, or a table every CTA shares, by its footprint), shared-memory bytes, MMAs of a shape and
  dtype, and warp instructions by class. The instructions are stated before the component is written, each component's
  warp instructions a trip by class times its trips on the cell, and read after the build from the shipped SASS
  (`bazel run @warpline//:cli -- manifest <binary> --text --kernel REGEX`): the planning launch's and the decode step's
  are the tables beside their work functions (`measure/floors/carry_plan_instructions.json`,
  `decode_step_instructions.json`). A kernel's regions (`:inspect`) are read against them
  ([components](components.md#checking-it)).
- The card's FACTS are warpline's, in their canonical units: an SM's own streams (tensor, issue, shared) a cycle an SM
  with no clock, the device's streams (HBM, L2) a nanosecond. A floor is therefore a function of the SM clock, and
  warpline.floor names the binding stream and the crossover clock where it changes; a stamped run records its effective
  clock (cycles over nanoseconds) and is compared with the floor at that clock.
- A PHASE'S FLOOR is the largest of its streams' times, and that stream BINDS it. Phases declared to run at once (an
  overlap set) take the largest of their summed work on each stream.
- THE LAUNCH'S FLOOR is the larger of the SMs' own streams' phase floors summed in sequence and each device stream's work
  over the whole launch. Its stream binds the launch, and the idle check reads its family.

## <a id="a-kernels-measurements"></a>A kernel's measurements

A kernel's measurements live next to it, in its own `BUILD.bazel` (`csrc/fsla/src/<kernel>/`). `:time` is the iterative run and
the canonical time: a devtools timing session (`device_session(..., split_store = True)`) over the kernel's timing entry
(`//measure:<arm>_<cell>`), on a card to itself at its own clock, which the session records; Modal or a box runs it,
whichever the router places it on. devtools' one stopwatch gives every call its host time, its GPU time (its kernels' own
device time, from activity tracing) and its breakdown (each kernel's window in the call's host window, and where the device
waited on the host). `bazel build :time` measures and prints them, its rounds' spread, the clock and the box, storing
nothing, so a tree with uncommitted changes is measured; `bazel build :time.store` stores the same measurement at its label,
refusing uncommitted changes and a kernel its own `:check` refuses (the store requires the kernel's `check.passed`,
`kernel_checks`, so the store step does not run unless its compiled code's check held): the store is the record of what was run, and no gate reads it. The op's own `:time` is the same session over the
whole call, and has no warpline run.

`:floor` is the gate on the kernel's time (`kernel_floor`, bazel/floor.bzl: warpline's `warpline_floor_test` handed the
kernel's declarations): the `:time` session's output, a build output (`:time.measured`, the device action whose sample
directory holds its median GPU time and the clock it ran at, read by warpline), and the kernel's work function priced by
warpline's floor at that clock (`warpline floor --timing`): within the project's factor (`FACTOR`) of the floor and not under
it. A kernel known to be over its bound has an OWED gate (`owed = "<why>"`,
warpline's `--owed`, a strict expected failure): it passes while the kernel is over and fails once it is within, so a
kernel that arrives flips it.

`:run_floor` (`kernel_run_floor`, bazel/measurements.bzl) is the time against what the launch executed: `inspect.counters`' run priced at the card's best rates (warpline's `floor --run`: each stream's usage, rate and cycles, the binding one, each region's floor) and `:time` judged within the project's factor of it. Where `:floor` holds and `:run_floor` does not, the time over it is stalls and missed overlap.

`:inspect` is for debugging and inspection, never a gate: warpline's SESSIONS of the kernel's
call on its cell, each one build under one setting of the instruments, its reps run by devtools' harness over a timing entry
(a device action of its own, routed by its own needs, its kept directory the session's), and their OVERLAP (a CPU action):
`inspect.plain` (the unstamped arm profiled: its time-sampled series), `inspect.coarse` (the coarse-stamped arm's twin entry, `inspect.entry_stamped`, profiled: its records and series) and
`inspect.coarse_bare` (the stamped arm outside the profiler, the L2 flushed before each rep as `:time`'s: the timeline of
a real run) -- one library, the stamped sessions' entry asking for its arm by its call's stamp level
([`stamps.md`](../specs/measurement/stamps.md)); every session names one kernel, warpline's `kernel` (the macro's
`kernel`, its stamp level's template argument left as `@stamp@`), and its build's place (the level filled in: 0 plain, 1
coarse, 2 detail) --, overlapped into one view (warpline's set: each build's cost against plain, the samples folded over each build's
segments -- its whole call where it stamps none -- beside every record's phases, every session's conditions beside it). <a id="counters"></a>THE PER-INSTRUCTION COUNTERS are a short session of their own, `inspect.counters`, no part of the overlap: the unstamped
arm's source page (each instruction's executions and its warps' states) grouped into THE KERNEL'S REGIONS, a few reps
(`counter_reps`) -- a rep's counters are the rep before's, and the profiler replays a launch about eleven times for them
against four or five for the sampling, each replay saving and restoring the process's device memory. <a id="regions"></a>THE
REGIONS ARE MARKERS IN THE KERNEL'S SOURCE, named for its phases as its stamps and its work function name them: a comment
line `//: @region NAME` opens a region, which runs to the file's next marker or `//: @region end` (a marker at a header's
top is the whole header; markers inside a long function split it into its steps). There is no regions file and nothing to
keep in step: warpline finds the markers in the sources the binary's line info names (the listing is `nvdisasm -gi`'s) and
groups the samples; an instruction of an inlined helper no region marks -- an atom -- is counted in the region of the line
that called it. `python -m warpline regions` prints the regions, the most sampled first, each with its samples, executions, wavefronts and stall reasons, and `python -m warpline lines` a region's source lines by samples (`--instructions` its instructions, each with its stall reasons); both refuse a profile and a listing of two builds. A profiled rep is the kernel's
call alone: its reset, its rows' binding and a flush are outside the profiler's region (fsla-devtools' harness). `:inspect` is a target a clock of `kernel_inspect`'s `clocks` (`:inspect.<mhz>` locked by the router; the unsuffixed one at the card's
own clock); `:time` is a `device_session`, and a locked one is a call of its own.

    bazel test //csrc/fsla/src/carry_plan/...            # its checks: :check (its compiled arms, the summary printed) and :lint
    bazel build //csrc/fsla/src/carry_plan:time          # the planning launch, timed and printed
    bazel build //csrc/fsla/src/carry_plan:time.store    # the same, stored at @fsla//csrc/fsla/src/carry_plan:time
    bazel test //csrc/fsla/src/carry_plan:floor          # the tree's time against the floor, where a GPU is served
    bazel build //csrc/fsla/src/carry_plan:inspect       # the sessions and their overlap, in .bazel/bin/.../inspect

## <a id="the-gate-on-the-tree"></a>The gate on the tree

`:floor` depends on the `:time` session's device action directly, so it judges THE TREE AS IT IS: where a platform serves the
session's needs, the test builds the session (cached for its inputs: an unchanged tree reruns nothing) and judges its time.
Where none is served -- the gate, `bazel test --config=gate //...`, serves no GPU platform (`--@fsla_devtools//platforms:served=`)
-- the session is incompatible and so is the test, which the gate reports SKIPPED, never failed. No store is read: a stored
sample is the record of a run, which may be of older sources. A session that traced nothing (`trace = []`) holds no GPU time and
is refused by name.

## <a id="the-obligation"></a>The obligation

a kernel's `kernel_obligations` `time`, `stored` and `floor` obligations: a kernel points at its `:time`
(`//csrc/fsla/src/<kernel>:time`), its stored record (`@fsla//csrc/fsla/src/<kernel>:time`) and its gate's test
(`//csrc/fsla/src/<kernel>:floor`), which `tools/lint/coverage.py` resolves to the call that makes it (`device_session` named `time`, `kernel_floor`, `kernel_sanitize`) in that package's
`BUILD.bazel`, or states why it has none. Beside them are the rest of a kernel's warpline setup: `manifest`, its package's
`:check` (a `kernel_checks` call in the same `BUILD.bazel`), and `stamps`, which every library kernel meets at the build. A launch too small to have a stream to bound (the stamp and clock kernels) is
exempt.
