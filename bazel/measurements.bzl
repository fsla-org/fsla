"""A KERNEL'S MEASUREMENTS (docs/guides/floors.md#a-kernels-measurements), declared next to the kernel by one macro: `:time` (the
iterative run and the canonical time: a devtools timing session over the kernel's timing entry, printed by `bazel build`,
stored by `.store`), `:inspect` (warpline's SESSIONS of the kernel and their OVERLAP, for debugging and inspection) and `:floor`
(the gate on the stored `:time`). Each of `:time` and `:inspect` is a target a clock of `clocks`: the card's own clock (`None`:
the unsuffixed target, served anywhere, Modal for the fast loop) and each locked level (`.<mhz>`: `gpu_clock_lock` at that
level, served where a lock is), `.clocks` building them all.

`:inspect` is three sessions (`warpline_session`: one build under one setting of the instruments, its reps run by devtools'
harness over a timing entry, a device action of its own) and their overlap (`warpline_overlap`, a CPU action):
`inspect.plain` (the unstamped arm profiled: its time-sampled series),
`inspect.coarse` (the coarse-stamped arm's twin entry profiled: its records and series) and `inspect.coarse_bare` (the stamped
arm outside the profiler, the L2 flushed before each rep as `:time`'s: a real run's timeline). One box serves the three
(their affinity key). Beside them, and no part of the overlap, `inspect.counters`: the unstamped arm's per-instruction
counters grouped into the kernel's regions, a few reps (a rep's counters are the rep before's, and the profiler replays a
launch eleven-odd times for them). ONE LIBRARY SERVES THEM ALL, the tree's own (`//:library`, the timing bundle's): a stamped session's entry
asks for its arm by its call's descriptor (`params["stamp_level"]`, the stamp level an internal descriptor states:
docs/specs/measurement/stamps.md), never for another binary."""

load("@fsla_devtools//bazel:defs.bzl", devtools_timing_entry = "timing_entry")
load("@fsla_env//:flags.bzl", "VENV")
load("@warpline//:defs.bzl", "warpline_overlap", "warpline_session")
load("//bazel:defs.bzl", "device_session")
load("//bazel:floor.bzl", "kernel_time_floor")
load("//bazel:lines.bzl", "library_lines")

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
#: the pinned profiler, a profiled session's
NCU = ["@nsight_compute//:files", "@nsight_compute//:ncu"]

def _suffix(clock):
    return "" if clock == None else ".%d" % clock

def kernel_measurements(arm, cell, kernel, regions, work, clocks = [None], owed = None, reps = 30, counter_reps = 3, detail = False):
    """`:time`, `:inspect` (a target a clock each) and `:floor` of the kernel `arm` on the central cell `cell`.

    Args:
      arm: the kernel's timing subject (`measure/subjects.py`), its timing entry `//measure:<arm>_<cell>`.
      cell: the central cell it is measured on.
      kernel: the kernel's name as the profiler prints it, `:inspect`'s place, with `@stamp@` for its stamp level's template
        argument: 0 in the plain session, 1 (coarse) in the stamped ones.
      regions: the kernel's regions, declared by the functions they hold (`fsla-regions/1`, tools/regions.py): `:regions`
        is warpline's file (`warpline-regions/1`) written from it and the sources when the build runs -- a line range kept by
        hand is wrong after the next edit above it --, which `:inspect` groups its samples by.
      work: the kernel's work function, `<stem>_work:work`, which `:floor` prices.
      clocks: `None` (the card's own clock) and the levels to lock, MHz: a `:time` and an `:inspect` each.
      owed: why the kernel is known to be over its bound (`:floor` an owed gate).
      reps: the call's repetitions in each session the overlap stacks (the sampled and the stamped ones).
      counter_reps: the call's repetitions in `inspect.counters`, the per-instruction counters' own short session.
      detail: the kernel has a detail stamp level (a phase's steps, its climb's: docs/specs/measurement/stamps.md):
        `inspect.detail_bare`, its arm at detail outside the profiler, the L2 flushed, is made beside the three. It is no
        part of the overlap: the steps' marks are read from its records while the kernel is climbed.
    """
    entry = "//measure:%s_%s" % (arm, cell)
    library_lines(name = "lines", library = "//:library")
    native.genrule(
        name = "regions",
        srcs = [regions, "//csrc/fsla:sources"],
        outs = ["regions.warpline.json"],
        cmd = "$(execpath @fsla_env//:python) $(execpath //tools:regions.py) --declared $(execpath %s) " % regions +
              "--root csrc/fsla/src --root csrc/fsla/src/common --out $@",
        tools = ["//tools:regions.py", "@fsla_env//:python", "@fsla_env//:python_stdlib"],
    )

    #: THE STAMPED TWIN ENTRY: the timing entry at the stamp level coarse, the arm the stamped sessions run
    devtools_timing_entry(
        name = "entry_stamped",
        bundle = "//measure:bundle",
        cells = ["@fsla_cells//:" + cell],
        executor = "measure.provider:timed",
        params = {"arm": arm, "stamp_level": 1},
        tags = ["manual"],
    )
    if detail:
        devtools_timing_entry(
            name = "entry_detailed",
            bundle = "//measure:bundle",
            cells = ["@fsla_cells//:" + cell],
            executor = "measure.provider:timed",
            params = {"arm": arm, "stamp_level": 2},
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
            kernel = kernel.replace("@stamp@", "0"),
            ncu = NCU,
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
            kernel = kernel.replace("@stamp@", "0"),
            launch = 0,
            lines = ":lines",
            ncu = NCU,
            needs = INSPECT_NEEDS + locked,
            profile = [COUNTERS],
            regions = ":regions",
            reps = counter_reps,
            **common
        )
        warpline_session(
            name = "inspect%s.coarse" % suffix,
            entry = ":entry_stamped",
            kernel = kernel.replace("@stamp@", "1"),
            ncu = NCU,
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
            kernel = kernel.replace("@stamp@", "1"),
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
                kernel = kernel.replace("@stamp@", "2"),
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
