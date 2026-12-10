"""A KERNEL'S MEASUREMENTS (docs/guides/floors.md#a-kernels-measurements), declared next to the kernel by one macro: `:time` (the
iterative run and the canonical time: a devtools timing session over the kernel's timing entry, printed by `bazel build`,
stored by `.store`, which requires the kernel's own `:check` to have passed: its `check.passed`, `kernel_checks`), `:inspect` (warpline's SESSIONS of the kernel and their OVERLAP, for debugging and inspection) and `:floor`
(the gate on the `:time` session's output, skipped where no GPU is served). Each of `:time` and `:inspect` is a target a clock of `clocks`: the card's own clock (`None`:
the unsuffixed target, served anywhere, Modal for the fast loop) and each locked level (`.<mhz>`: `gpu_clock_lock` at that
level, served where a lock is), `.clocks` building them all.

`:inspect` is three sessions (`warpline_session`: one build under one setting of the instruments, its reps run by devtools'
harness over a timing entry, a device action of its own) and their overlap (`warpline_overlap`, a CPU action):
`inspect.plain` (the unstamped arm profiled: its time-sampled series),
`inspect.coarse` (the coarse-stamped arm's twin entry profiled: its records and series) and `inspect.coarse_bare` (the stamped
arm outside the profiler, the L2 flushed before each rep as `:time`'s: a real run's timeline). One box serves the three
(their affinity key). Beside them, and no part of the overlap, `inspect.counters`: the unstamped arm's per-instruction
counters grouped into the kernel's regions (the `//: @region NAME` markers in its sources, which warpline finds from the
binary's line info: no regions file), a few reps (a rep's counters are the rep before's, and the profiler replays a
launch eleven-odd times for them). ONE LIBRARY SERVES THEM ALL, the tree's own (`//:library`, the timing bundle's): a stamped session's entry
asks for its arm by its call's descriptor (`params["stamp_level"]`, the stamp level an internal descriptor states:
docs/specs/measurement/stamps.md), never for another binary. `:lines` is the library's line listing and its SASS (warpline's
`warpline_listing`), for a person reading the kernel's code.

`:sanitize` is the kernel's compute-sanitizer lane (fsla-devtools' `device_sanitize`, which reads each tool's whole report): the
tests it launches under each tool (`sanitize`) and the exceptions the kernel declares beside it (`sanitize_exceptions`), run by a
person when the kernel's stage completes and never part of a suite a commit runs. A kernel with no such test declares its
exemption in its `kernel_obligations`."""

load("@fsla_devtools//bazel:defs.bzl", devtools_timing_entry = "timing_entry")
load("@fsla_env//:flags.bzl", "VENV")
load("@warpline//:defs.bzl", "warpline_listing", "warpline_overlap", "warpline_run_floor_test", "warpline_session")
load("//bazel:defs.bzl", "device_sanitize", "device_session")
load("//bazel:flags.bzl", "BUILT_ARCHS")
load("//bazel:floor.bzl", "CARD", "FACTOR", "TIME", "kernel_time_floor")

#: what a kernel's timing needs: the timing architecture and the device to itself
TIME_NEEDS = ["sm_90a", "gpu_exclusive"]
#: what a profiled session of its inspection needs beside them: the profiler's counters
INSPECT_NEEDS = TIME_NEEDS + ["gpu_counters"]
#: what the counters session's profile collects: the source page the regions group (each instruction's executions and its
#: warps' states). The profiler replays a launch a pass a counter group -- about eleven for these, each saving and restoring the
#: process's device memory --, and a rep's counters are the rep before's, so the session is a few reps (`counter_reps`). The
#: profiler locks no clock of its own (`clock-control=none`): the clock is the card's own, or the one the router locked
COUNTERS = "SourceCounters,WarpStateStats,clock-control=none"
#: what a sampled session's profile collects: its time-sampled series (four or five passes a launch), the plain session's and
#: the coarse one's overlaid over the reps
SAMPLED = "PmSampling,clock-control=none"
#: the library every measurement runs, and the toolkit warpline lists it with (`warpline_listing`)
LIBRARY = "//:library"
#: what a stored time requires: the kernel's own `:check` passed (`kernel_checks`' `check.passed`, which exists only where its compiled
#: code's comparison refused nothing), so `:time.store` is refused for a kernel its check refuses
CHECK_PASSED = ":check.passed"
TOOLKIT = "@cuda_tools//:toolkit"
#: the sources the library's line info names, whose `@region` markers are a kernel's regions
SOURCES = ["//csrc/fsla:sources"]

#: what the sanitizer lane's tests read: the built library, the checkout's tree, the planner's tool and warpline's hardware facts
#: (`hardware/registry.py`'s `warpline_facts_dir`)
SANITIZE_DATA = ["//:library", "//:tree", "//csrc/fsla:plan_tool", "@warpline//:facts_files"]
#: the lane's tests run beside a torch process under the tools' instrumentation, which holds far more than a worker slot's share
#: (an estimate: the lane's first run on a device reads its peak)
SANITIZE_MEMORY_GB = 4

def _suffix(clock):
    return "" if clock == None else ".%d" % clock

def kernel_measurements(arm, cell, kernel, work, clocks = [None], owed = None, reps = 30, counter_reps = 3, detail = False, sanitize = [], sanitize_exceptions = {}):
    """`:time`, `:inspect` (a target a clock each), `:floor` and, where the kernel has tests to sanitize, `:sanitize` of the kernel `arm` on the central cell `cell`.

    Args:
      arm: the kernel's timing subject (`measure/subjects.py`), its timing entry `//measure:<arm>_<cell>`.
      cell: the central cell it is measured on.
      kernel: the kernel's name as the profiler prints it, with `@stamp@` for its stamp level's template argument: as given,
        the kernel every `:inspect` session is of (warpline's `kernel`, one for the builds its overlap composes); with the
        level, each session's place (0 in the plain and the counters' session, 1, coarse, and 2, detail, in the stamped ones).
      work: the kernel's work function, `<stem>_work:work`, which `:floor` prices.
      clocks: `None` (the card's own clock) and the levels to lock, MHz: a `:time` and an `:inspect` each.
      owed: why the kernel is known to be over its bound (`:floor` an owed gate).
      reps: the call's repetitions in each session the overlap stacks (the sampled and the stamped ones).
      counter_reps: the call's repetitions in `inspect.counters`, the per-instruction counters' own short session.
      detail: the kernel has a detail stamp level (a phase's steps, its climb's: docs/specs/measurement/stamps.md):
        `inspect.detail_bare`, its arm at detail outside the profiler, the L2 flushed, is made beside the three. It is no
        part of the overlap: the steps' marks are read from its records while the kernel is climbed.
      sanitize: the pytest node ids `:sanitize` runs under compute-sanitizer, each a test of the kernel; none: no `:sanitize`.
      sanitize_exceptions: the kernel's declared exceptions (`fsla_devtools.sanitize.exceptions_of`: `allowed_api`, `asserted`).
    """
    entry = "//measure:%s_%s" % (arm, cell)
    warpline_listing(name = "lines", library = LIBRARY, toolkit = TOOLKIT)

    #: THE STAMPED TWIN ENTRY: the timing entry at the stamp level coarse, the arm the stamped sessions run
    devtools_timing_entry(
        name = "entry_stamped",
        bundle = "//measure:bundle",
        cells = ["@fsla_cells//:" + cell],
        executor = "measure.provider:timed",
        params = json.encode({"arm": arm, "stamp_level": 1}),
        tags = ["manual"],
    )
    if detail:
        devtools_timing_entry(
            name = "entry_detailed",
            bundle = "//measure:bundle",
            cells = ["@fsla_cells//:" + cell],
            executor = "measure.provider:timed",
            params = json.encode({"arm": arm, "stamp_level": 2}),
            tags = ["manual"],
        )
    for clock in clocks:
        locked = [] if clock == None else ["gpu_clock_lock"]
        suffix = _suffix(clock)
        device_session(
            name = "time" + suffix,
            clock = "//measure:clock",
            claim = "" if clock == None else "locked",
            clock_mhz = clock,
            entries = [entry],
            needs = TIME_NEEDS + locked,
            requires = [CHECK_PASSED],
            split_store = True,
        )
        common = {
            "affinity": "%s:inspect%s" % (native.package_name(), suffix),
            "clock_mhz": clock,
            "tags": ["manual"],
            "venv": VENV,
        }
        warpline_session(
            name = "inspect%s.plain" % suffix,
            entry = entry,
            kernel = kernel,
            place = kernel.replace("@stamp@", "0"),
            needs = INSPECT_NEEDS + locked,
            plain = True,
            profile = [SAMPLED],
            reps = reps,
            **common
        )

        #: THE PER-INSTRUCTION COUNTERS, a short session of their own and no part of the overlap: the kernel's regions table
        warpline_session(
            name = "inspect%s.counters" % suffix,
            entry = entry,
            kernel = kernel,
            place = kernel.replace("@stamp@", "0"),
            launch = 0,
            library = LIBRARY,
            needs = INSPECT_NEEDS + locked,
            profile = [COUNTERS],
            #: the run's floor: what the launch executed, priced at the card's best rates (warpline's, in the run manifest)
            rates = CARD,
            reps = counter_reps,
            #: the kernel's regions are the `@region` markers of the sources its line info names: warpline finds them
            sources = SOURCES,
            toolkit = TOOLKIT,
            **common
        )
        warpline_session(
            name = "inspect%s.coarse" % suffix,
            entry = ":entry_stamped",
            kernel = kernel,
            place = kernel.replace("@stamp@", "1"),
            needs = INSPECT_NEEDS + locked,
            profile = [SAMPLED],
            stamps = True,
            reps = reps,
            **common
        )
        warpline_session(
            name = "inspect%s.coarse_bare" % suffix,
            entry = ":entry_stamped",
            flush = True,
            kernel = kernel,
            place = kernel.replace("@stamp@", "1"),
            needs = TIME_NEEDS + locked,
            stamps = True,
            reps = reps,
            **common
        )
        if detail:
            warpline_session(
                name = "inspect%s.detail_bare" % suffix,
                entry = ":entry_detailed",
                flush = True,
                kernel = kernel,
                place = kernel.replace("@stamp@", "2"),
                needs = TIME_NEEDS + locked,
                stamps = True,
                reps = reps,
                **common
            )
        warpline_overlap(
            name = "inspect" + suffix,
            sessions = [":inspect%s.%s" % (suffix, s) for s in ("plain", "coarse", "coarse_bare")],
            tags = ["manual"],
        )
    native.filegroup(name = "time.clocks", srcs = [":time" + _suffix(c) for c in clocks], tags = ["manual"])
    native.filegroup(name = "inspect.clocks", srcs = [":inspect" + _suffix(c) for c in clocks], tags = ["manual"])
    kernel_time_floor(name = "floor", cell = cell, owed = owed, work = work)

    #: THE RUN'S FLOOR: the kernel's time against what its launch executed at the card's best rates (`inspect.counters`' priced
    #: run), within the project's factor -- nothing stalled, where `:floor` says the design's budget is met; owed with it
    warpline_run_floor_test(
        name = "run_floor",
        factor = FACTOR,
        owed = owed,
        rates = CARD,
        run = ":inspect.counters",
        tags = ["manual"],
        time = TIME,
    )
    if sanitize:
        device_sanitize(
            name = "sanitize",
            tests = sanitize,
            needs = ["sm_%s" % arch for arch in BUILT_ARCHS],
            exceptions = json.encode(sanitize_exceptions),
            data = SANITIZE_DATA,
            memory_gb = SANITIZE_MEMORY_GB,
        )

def kernel_obligations(kernel, oracle, sanitizer, phases, manifest, stamps, time, stored, floor, unit, integration, first_run, layout):
    """HOW A KERNEL MEETS EACH OBLIGATION, declared beside it (docs/guides/tools/coverage.md): per obligation a POINTER to the
    artifact that meets it, `{"exempt": reason}` or `{"owed": reason}`. It makes no target: `tools/lint/coverage.py` reads the call
    and the signature's obligations from this file, and fails a kernel the source defines that no call names, a pointer to
    nothing, and an obligation a call leaves out (Bazel refuses a missing argument)."""
