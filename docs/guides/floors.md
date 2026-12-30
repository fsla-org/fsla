# Floors: a kernel's instruction stream, its time and its bound

How a kernel's floor is built (`bazel/floor.bzl`, declared next to the kernel beside its measurements, `bazel/measurements.bzl`).
The floor is a lower bound and predicts nothing; this tree's part is the wiring -- which cells, which card, which time, which
run, and the line. The counting, the pricing and the judging are warpline's (`warpline.floor`'s run's floor, at the commit
`MODULE.bazel` pins). The rule is [`rules/kernels/measurement.md`](../rules/kernels/measurement.md).

## <a id="how-a-run-becomes-a-floor"></a>How a run becomes a floor

- THE FLOOR IS THE INSTRUCTION STREAM'S: what one launch of the kernel on the cell executed, read off a profiled run (the cell's
  counters session) -- its warp instructions by class, its MMAs by shape and dtype, its shared-memory reads and writes, its
  asynchronous copies' landings, its L2 bytes and, from the profiler's counters, its HBM bytes read and written and the
  hardware's count of every instruction issued. No model of the design is written: the counts are the compiled kernel's own.
- EACH STREAM IS PRICED AT THE CARD'S BEST RATE, nothing stalled and every stream overlapped, at the run's SM clock over the SMs
  its grid occupied; the stream that takes longest BINDS. The card's FACTS are warpline's, in their canonical units: an SM's own
  streams (tensor, issue, shared) a cycle an SM with no clock, the device's streams (HBM, L2) a nanosecond, so the floor is a
  function of the SM clock and is priced again at the clock the time ran at. A card whose facts hold no rates is refused by name:
  warpline prices nothing it has not measured.
- THE TIME OVER IT IS THE STALL-AND-OVERLAP RATIO: how far the launch is from its own instructions at their best. A ratio near 1
  says nothing stalls and the streams overlap; it does not say the kernel executes no more than it needs. That is read from the
  counts themselves, against THE IRREDUCIBLE WORK its implementation spec states for the cell -- the HBM bytes that must move,
  the tensor-core flops, the reductions the semantics require ([families](../specs/kernels/families.md#the-irreducible-work)):
  HBM bytes over the irreducible bytes, MMAs over the irreducible flops, and the warp instructions a unit of work (a window, a
  token) by class beside them. The two gaps are the climb's: time against the floor, and the counts against the work.
- THE REGIONS are the launch's decomposition: each region's own usage and floor (the `@region` markers below), the launch's
  page summed. A region's counts are read against what its component must do ([components](components.md#checking-it)).

## <a id="a-kernels-measurements"></a>A kernel's measurements

The kernel package selects the implementation. Use `:time` and `:inspect` in each producer package.
To select both producer sessions in Bash, run

```sh
bazel build --gpu_work //csrc/fsla/src/{produce_prefill,produce_decode}:time
```

For fast iteration, `climb_cells` on a canonical `kernel_time` declaration generates its own
`_climb` session. For example, `intra:time_climb` runs four cells. Selecting `intra:time.<cell>`
extracts a member after running the whole suite. Verify performance claims on the complete suite.
Restore local changes to the selection and remove temporary diagnostics before submission.

Prefill has `:time_sweep_geometry`, `:time_sweep_heads16`, `:time_sweep_state` and `:time_sweep_length`.
Decode has `:time_breakdown` for separate traces. Each suite retains its own cells and store label.
For example, `produce_decode:time_breakdown.<cell>` selects a member of the traced session.

Each package declares its measurements over central cells in its own `BUILD.bazel`.
For inspection and floors the bare target selects the first cell. For timing it selects the
entire session. Every cell, including the first, has a `<name>.<cell>` target.

`:time` runs one devtools timing session over the kernel's entries (`//measure:<arm>_<cell>`).
The `kernel_time` macro in `bazel/measurements.bzl` uses `device_session(..., members = ..., split_store = True)`.
One device action holds the card exclusively at its own clocks. Each cell runs in a fresh process
that exits before the next cell starts. Development uses one pass, so the time the floor reads from
`pooled.gpu_ms` is that worker's median. The session also records the observed SM clock.
The stopwatch gives every call its GPU time (the span of one CUDA graph replay of it) and, where the session
traces, its breakdown (each kernel's window in a traced replay's span, and where the device idled). `bazel
build --gpu_work :time` measures and prints them for every cell, its rounds' spread, the clock and the box, storing nothing, so a tree
with uncommitted changes is measured; `:time.<cell>` is the cell's own record of that one session (a CPU slice of its sample,
printed as the session is); `bazel build --gpu_work :time.store` stores the session once, at the label `:time` has always had, its
members the cells (a member names its cell, so a record stored there before, of the central cell alone, reads beside the new
ones), refusing uncommitted changes and a kernel its own `:check` refuses (the store requires the kernel's `check.passed`,
`kernel_checks`, so the store step does not run unless its compiled code's check held): the store is the record of what was
run, and no gate reads it.

`:floor` and `:floor.<cell>` are the gates on the kernel's time, a test a cell (`kernel_floor`, bazel/floor.bzl: warpline's
`warpline_run_floor_test` handed the kernel's declarations): the cell's record of the `:time` session, a build output
(`:time.<cell>`, a slice of the device action's sample directory holding the cell's median GPU time and the clock it ran at,
read by warpline), against the floor of what the cell's launch executed (its counters session, `inspect.counters` or
`inspect.<cell>.counters`, its run priced at the card, `CARD`), priced again at the time's clock (warpline's `floor --run
--timing`): within the project's factor (`FACTOR`) of the floor and not under it. The test prints, pass or fail, each stream's
usage, rate and cycles, the binding one, the ratio, the instructions a unit of work by class and each region's floor. A kernel
known to be over its bound has an OWED gate (`owed = "<why>"`, warpline's `--owed`, a strict expected failure): it passes
while the kernel is over and fails once it is within, so a kernel that arrives flips it.

`:inspect` is for debugging and inspection, never a gate: warpline's SESSIONS of the kernel's
call on each of its cells, one cell a run (the profiler's passes are a session's cost, and a profile is one cell's): the first
cell's under `inspect` (`inspect.<first cell>` an alias of the default inspection), each other's under `inspect.<cell>` (`inspect.<cell>.counters`,
`inspect.<cell>.coarse`, ...), for the cells in `kernel_inspect`.
Every cell has plain and counters sessions. At level zero `inspect` aliases the plain session.
At coarse or higher the default inspection also collects stamps and builds the overlap. Every session of a cell names its IDENTITY, the kernel's
package and the cell (`csrc/fsla/src/carry@carry-alt-k4-16x16-T1024-s59245`: `kernel_inspect`'s `session_identity`), the caller's
own text, never a kernel's name: no kernel's name is declared in a kernel's measurements, and the kernel a session is of, its
place, is warpline's, read from what ran (the profile's one kernel; a stamped-only run's, the harness's probe of its launch). Each session is one build under one setting of the instruments, its reps run by devtools' harness over a timing entry
(a device action of its own, routed by its own needs, its kept directory the session's), and their OVERLAP (a CPU action):
`inspect.plain` (the unstamped arm profiled: its time-sampled series), `inspect.coarse` (the coarse-stamped arm's twin entry, `inspect.entry_stamped`, profiled: its records and series) and
`inspect.coarse_bare` (the stamped arm outside the profiler, the L2 flushed before each rep as `:time`'s: the timeline of
a real run) -- one library, the stamped sessions' entry asking for its arm by its call's stamp level
([`stamps.md`](../specs/measurement/stamps.md)); every session of the cell is of its one identity, its builds at the places
warpline read (the plain, coarse and detail arms the stamp levels 0, 1 and 2 launch) --, overlapped into one view (warpline's set: each build's cost against plain, the samples folded over each build's
segments -- its whole call where it stamps none -- beside every record's phases, every session's conditions beside it). <a id="counters"></a>THE PER-INSTRUCTION COUNTERS are a short session of their own, `inspect.counters`, no part of the overlap: the unstamped
arm's source page (each instruction's executions and its warps' states) grouped into THE KERNEL'S REGIONS, a few reps
(`counter_reps`) -- a rep's counters are the rep before's, and the profiler replays a launch about eleven times for them
against four or five for the sampling, each replay saving and restoring the process's device memory. <a id="regions"></a>THE
REGIONS ARE MARKERS IN THE KERNEL'S SOURCE, named for its phases as its stamps name them: a comment
line `//: @region NAME` opens a region, which runs to the file's next marker or `//: @region end` (a marker at a header's
top is the whole header; markers inside a long function split it into its steps). There is no regions file and nothing to
keep in step: warpline finds the markers in the sources the binary's line info names (the listing is `nvdisasm -gi`'s) and
groups the samples; an instruction of an inlined helper no region marks -- an atom -- is counted in the region of the line
that called it. `python -m warpline regions` prints the regions, the most sampled first, each with its samples, executions, wavefronts and stall reasons, and `python -m warpline lines` a region's source lines by samples (`--instructions` its instructions, each with its stall reasons); both refuse a profile and a listing of two builds. A profiled rep is the kernel's
call alone: its reset, its rows' binding and a flush are outside the profiler's region (fsla-devtools' harness). `:inspect` is a target a clock of `kernel_inspect`'s `clocks` (`:inspect.<mhz>` locked by the router; the unsuffixed one at the card's
own clock); `:time` is `kernel_time`'s session, and a locked one is a `device_session` call of its own.

    bazel test //csrc/fsla/src/carry_plan/...            # its checks: :check (its compiled arms, the summary printed) and :lint
    bazel build --gpu_work //csrc/fsla/src/carry_plan:time          # the planning launch on every cell, one session, timed and printed
    bazel build --gpu_work //csrc/fsla/src/carry_plan:time.carry-alt-k4-16x16-T1024-s59245   # the same session, that cell's record printed
    bazel build --gpu_work //csrc/fsla/src/carry_plan:time.store    # the session, stored at @fsla//csrc/fsla/src/carry_plan:time
    bazel test --gpu_work //csrc/fsla/src/carry_plan:floor          # the central cell's time against its instruction stream's floor, where a GPU is served
    bazel test --gpu_work //csrc/fsla/src/carry_plan:floor.carry-alt-k4-16x16-T1024-s59245   # another cell's
    bazel build --gpu_work //csrc/fsla/src/carry_plan:inspect       # the central cell's sessions and their overlap, in .bazel/bin/.../inspect
    bazel build --gpu_work //csrc/fsla/src/carry_plan:inspect.carry-alt-k4-16x16-T1024-s59245.counters   # another cell's counters session

## <a id="the-gate-on-the-tree"></a>The gate on the tree

`:floor` depends on the `:time` session's device action through its cell's record and on the cell's counters session, so it
judges THE TREE AS IT IS (every cell's floor reads the one timing session, which runs once for all of them, and its own cell's
counters): where a platform serves the sessions' needs, the test builds them (cached for their inputs: an unchanged tree reruns
nothing) and judges the time.
Where none is served -- the gate, `bazel test --config=gate //...`, serves no GPU platform (`--@fsla_devtools//platforms:served=`)
-- the sessions are incompatible and so is the test, which the gate reports SKIPPED, never failed. No store is read: a stored
sample is the record of a run, which may be of older sources.

## <a id="the-obligation"></a>The obligation

a kernel's `kernel_obligations` `time`, `stored` and `floor` obligations: a kernel points at its `:time`
(`//csrc/fsla/src/<kernel>:time`), its stored record (`@fsla//csrc/fsla/src/<kernel>:time`) and its gate's test
(`//csrc/fsla/src/<kernel>:floor`), which `tools/lint/coverage.py` resolves to the call that makes it (`kernel_time` named `time`, `kernel_floor`, `kernel_sanitize`) in that package's
`BUILD.bazel`, or states why it has none. Beside them are the rest of a kernel's warpline setup: `manifest`, its package's
`:check` (a `kernel_checks` call in the same `BUILD.bazel`), and `stamps`, which every library kernel meets at the build. A launch too small to have a stream to bound (the stamp and clock kernels) is
exempt.
