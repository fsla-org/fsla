"""A KERNEL'S MEASUREMENTS (docs/guides/floors.md#a-kernels-measurements), declared next to the kernel by one macro: `:time` (the
iterative run and the canonical time: a devtools timing session over the kernel's timing entry, printed by `bazel build`,
stored by `.store`), `:inspect` (warpline's SESSIONS of the kernel and their OVERLAP, for debugging and inspection) and `:floor`
(the gate on the stored `:time`). Each of `:time` and `:inspect` is a target a clock of `clocks`: the card's own clock (`None`:
the unsuffixed target, served anywhere, Modal for the fast loop) and each locked level (`.<mhz>`: `gpu_clock_lock` at that
level, served where a lock is), `.clocks` building them all.

`:inspect` is three sessions (`warpline_session`: one build under one setting of the instruments, its reps run by devtools'
harness over a timing entry, a device action of its own) and their overlap (`warpline_overlap`, a CPU action):
`inspect.plain` (the unstamped arm profiled: its source page in the kernel's regions -- the `//: @region NAME` markers of its
sources, which warpline finds from the library's line info: no regions file --, its time-sampled series),
`inspect.coarse` (the coarse-stamped arm's twin entry profiled: its records and series) and `inspect.coarse_bare` (the stamped
arm outside the profiler, the L2 flushed before each rep as `:time`'s: a real run's timeline). One box serves the three
(their affinity key). ONE LIBRARY SERVES THEM ALL, the tree's own (`//:library`, the timing bundle's): a stamped session's entry
asks for its arm by its call's descriptor (`params["stamp_level"]`, the stamp level an internal descriptor states:
docs/specs/measurement/stamps.md), never for another binary. `:lines` is the library's line listing and its SASS (warpline's
`warpline_listing`), for a person reading the kernel's code."""

load("@fsla_devtools//bazel:defs.bzl", devtools_timing_entry = "timing_entry")
load("@fsla_env//:flags.bzl", "VENV")
load("@warpline//:defs.bzl", "warpline_listing", "warpline_overlap", "warpline_session")
load("//bazel:defs.bzl", "device_session")
load("//bazel:floor.bzl", "kernel_time_floor")

#: what a kernel's timing needs: the timing architecture and the device to itself
TIME_NEEDS = ["sm_90a", "gpu_exclusive"]
#: what a profiled session of its inspection needs beside them: the profiler's counters
INSPECT_NEEDS = TIME_NEEDS + ["gpu_counters"]
#: what the plain session's profile collects: the source page the regions group, and the time-sampled series; the profiler locks
#: no clock of its own (`clock-control=none`): the clock is the card's own, or the one the router locked for the target
PLAIN_PROFILE = "SourceCounters,WarpStateStats,PmSampling,clock-control=none"
#: what the coarse session's profile collects: its time-sampled series, overlaid with the plain one's
SAMPLED = "PmSampling,clock-control=none"
#: the pinned profiler, a profiled session's
NCU = ["@nsight_compute//:files", "@nsight_compute//:ncu"]
#: the library every measurement runs, and the toolkit warpline lists it with (`warpline_listing`)
LIBRARY = "//:library"
TOOLKIT = "@cuda_tools//:toolkit"
#: the sources the library's line info names, whose `@region` markers are a kernel's regions
SOURCES = ["//csrc/fsla:sources"]

def _suffix(clock):
    return "" if clock == None else ".%d" % clock

def kernel_measurements(arm, cell, kernel, work, clocks = [None], owed = None, reps = 30):
    """`:time`, `:inspect` (a target a clock each) and `:floor` of the kernel `arm` on the central cell `cell`.

    Args:
      arm: the kernel's timing subject (`measure/subjects.py`), its timing entry `//measure:<arm>_<cell>`.
      cell: the central cell it is measured on.
      kernel: the kernel's name as the profiler prints it, `:inspect`'s place, with `@stamp@` for its stamp level's template
        argument: 0 in the plain session, 1 (coarse) in the stamped ones.
      work: the kernel's work function, `<stem>_work:work`, which `:floor` prices.
      clocks: `None` (the card's own clock) and the levels to lock, MHz: a `:time` and an `:inspect` each.
      owed: why the kernel is known to be over its bound (`:floor` an owed gate).
      reps: the call's repetitions in each `:inspect` session.
    """
    entry = "//measure:%s_%s" % (arm, cell)
    warpline_listing(name = "lines", library = LIBRARY, toolkit = TOOLKIT)

    #: THE STAMPED TWIN ENTRY: the timing entry at the stamp level coarse, the arm the stamped sessions run
    devtools_timing_entry(
        name = "entry_stamped",
        bundle = "//measure:bundle",
        cells = ["@fsla_cells//:" + cell],
        executor = "measure.provider:timed",
        params = {"arm": arm, "stamp_level": 1},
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
            "reps": reps,
            "tags": ["manual"],
            "venv": VENV,
        }
        warpline_session(
            name = "inspect%s.plain" % suffix,
            entry = entry,
            kernel = kernel.replace("@stamp@", "0"),
            launch = 0,
            library = LIBRARY,
            ncu = NCU,
            needs = INSPECT_NEEDS + locked,
            plain = True,
            profile = [PLAIN_PROFILE],
            sources = SOURCES,
            toolkit = TOOLKIT,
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
            **common
        )
        warpline_session(
            name = "inspect%s.coarse_bare" % suffix,
            entry = ":entry_stamped",
            flush = True,
            kernel = kernel.replace("@stamp@", "1"),
            needs = TIME_NEEDS + locked,
            stamps = True,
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
