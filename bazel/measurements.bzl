"""A KERNEL'S MEASUREMENTS (docs/guides/floors.md#a-kernels-measurements), declared next to the kernel, each by the call that makes it (a
symbolic macro names its targets under its own name, and its internal targets are private to it, so a target another call reads is made at the
BUILD file): `kernel_time` makes `:time`, the iterative run and the canonical time, ONE devtools timing session (`device_session`, `split_store`)
over the kernel's timing entries on its cells, printed by `bazel build`, stored once by `:time.store`, which requires the kernel's own
`:check.passed`, its needs `TIME_NEEDS`, and `:time.<cell>` each cell's own record of it; `:lines`, the library's line listing and its SASS, a person's reading of the kernel's code, is warpline's
`warpline_listing`; `kernel_inspect` makes `:inspect`, warpline's SESSIONS of the kernel and their OVERLAP, for debugging and inspection,
and beside them each cell's counters session, the instruction stream the floor prices; `kernel_sanitize` `:sanitize`, the kernel's
compute-sanitizer lane (fsla-devtools' `device_sanitize`, which reads each tool's whole report, run by a person when the kernel's stage
completes and never part of a suite a commit runs); and `:floor` and `:floor.<cell>`, each cell's time against the floor of what its launch
executed, are `kernel_floor` (bazel/floor.bzl). The first cell keeps the unsuffixed names. A kernel with no sanitizer test declares its
exemption in its `kernel_obligations`."""

load("@fsla_env//:flags.bzl", "VENV")
load("@warpline//:defs.bzl", "warpline_overlap", "warpline_session")
load("//bazel:defs.bzl", "device_sanitize", "device_session", "timing_entry")
load("//bazel:flags.bzl", "BUILT_ARCHS")
load("//bazel:floor.bzl", "CARD", "CARD_NEED", "cell_target", "checked_cells")
load("//bazel:kernel_targets.bzl", "check_kernel_target", "timing_suites")

#: what a kernel's timing needs: the card the floors price (`CARD_NEED`: a timing is of one card, never of any card of the built
#: architecture) and the device to itself
TIME_NEEDS = [CARD_NEED, "gpu_exclusive"]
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
TOOLKIT = "@cuda_tools//:toolkit"
#: the sources the library's line info names, whose `@region` markers are a kernel's regions
SOURCES = ["//csrc/fsla:sources"]

#: what the sanitizer lane's tests read: the built library, the checkout's tree, the planner's tool and warpline's hardware facts
#: (`hardware/registry.py`'s `warpline_facts_dir`)
SANITIZE_DATA = ["//:library", "//:tree", "//csrc/fsla:plan_tool", "@warpline//:facts_files"]
#: the lane's tests run beside a torch process under the tools' instrumentation, which holds far more than a worker slot's share
#: (an estimate: the lane's first run on a device reads its peak)
SANITIZE_MEMORY_GB = 4

def time_members(arm, cells):
    """THE TIMING SESSION'S MEMBERS: each cell's timing entry of the kernel's subject `arm` (`//measure:<arm>_<cell>`,
    measure/entries.bzl), keyed by the cell, in the cells' order."""
    return {cell: "//measure:%s_%s" % (arm, cell) for cell in cells}

def _kernel_time_impl(name, visibility, arm, cells, climb_cells, requires):
    for suite, selection in timing_suites(name, arm, native.package_name(), cells, climb_cells).items():
        device_session(
            name = suite,
            visibility = visibility,
            members = time_members(arm, checked_cells(suite, selection)),
            needs = TIME_NEEDS,
            requires = requires,
            split_store = True,
            trace = ["cuda"] if suite.endswith("_breakdown") else [],
        )

kernel_time = macro(
    doc = """`:time`, the iterative run and the canonical time: ONE timing session (devtools' `device_session`, `split_store`) whose members are
    the kernel's subject `arm` on each of `cells`, each in a fresh process in one device action on one box. `bazel build --gpu_work :time` measures and prints every
    cell; `:time.store` stores the session once, at `@fsla//<package>:time`; `:time.<cell>` is each cell's own record of that one session (a CPU
    slice of `:time.measured`), what the cell's `:floor` reads. A `_breakdown` suite adds separate CUDA traces. Every target is `manual`: a pattern never measures.""",
    implementation = _kernel_time_impl,
    attrs = {
        "arm": attr.string(mandatory = True, configurable = False, doc = "the kernel's timing subject (`measure/subjects.py`)"),
        "cells": attr.string_list(mandatory = True, configurable = False, doc = "the central cells it is timed on, the first the kernel's central one"),
        "climb_cells": attr.string_list(configurable = False, doc = "Optional representative subset for a separate <name>_climb session. Use the complete suite to accept a performance claim."),
        "requires": attr.label_list(configurable = False, doc = "what the store requires built: the kernel's own `:check.passed`"),
    },
)

def _suffix(clock):
    return "" if not clock else ".%d" % clock

def session_identity(package, cell):
    """THE IDENTITY OF A KERNEL'S SESSIONS ON A CELL (warpline's `identity`, the caller's own text, never read as a kernel's name):
    the kernel's package and the cell. Each session's place, the kernel it is of, is warpline's, read from what ran."""
    return "%s@%s" % (package, cell)

def _kernel_inspect_impl(name, visibility, arm, cells, package, clocks, reps, counter_reps, stamp_level):
    check_kernel_target(name, "inspect", arm, package)
    for cell in checked_cells(name, cells):
        _cell_sessions(cell_target(name, cells, cell), visibility, arm, cell, package, clocks, reps, counter_reps, stamp_level)

    #: The first cell also has a fully qualified name.
    native.alias(name = "%s.%s" % (name, cells[0]), visibility = visibility, actual = ":" + name)

def _cell_sessions(name, visibility, arm, cell, package, clocks, reps, counter_reps, stamp_level):
    """One cell's sessions and their overlap, `name` the cell's target (`cell_target`): its timing entry's arm `arm`, every
    session of the cell's identity (`session_identity`)."""
    identity = session_identity(package, cell)
    entry = "//measure:%s_%s" % (arm, cell)

    if stamp_level:
        timing_entry(
            name = name + ".entry_stamped",
            cells = ["@fsla_cells//:" + cell],
            executor = "measure.provider:timed",
            params = json.encode({"arm": arm, "stamp_level": 1}),
            tags = ["manual"],
        )
    if stamp_level == 2:
        timing_entry(
            name = name + ".entry_detailed",
            cells = ["@fsla_cells//:" + cell],
            executor = "measure.provider:timed",
            params = json.encode({"arm": arm, "stamp_level": 2}),
            tags = ["manual"],
        )
    for clock in clocks:
        locked = [] if not clock else ["gpu_clock_lock"]
        suffix = _suffix(clock)
        session = name + suffix
        common = {
            "affinity": "%s:%s" % (package, session),
            "clock_mhz": clock or None,
            "tags": ["manual"],
        }
        warpline_session(
            name = session + ".plain",
            entry = entry,
            identity = identity,
            needs = INSPECT_NEEDS + locked,
            plain = True,
            profile = [SAMPLED],
            reps = reps,
            venv = VENV,
            **common
        )

        #: THE PER-INSTRUCTION COUNTERS, a short session of their own and no part of the overlap: the kernel's regions table and
        #: the instruction stream its floor prices (`kernel_floor`, bazel/floor.bzl)
        warpline_session(
            name = session + ".counters",
            visibility = visibility,
            entry = entry,
            arch = "sm_%s" % BUILT_ARCHS[0],
            identity = identity,
            launch = 0,
            library = LIBRARY,
            needs = INSPECT_NEEDS + locked,
            profile = [COUNTERS],
            #: the floor of what the launch executed, each stream at the card's best rates (warpline's, in the run manifest)
            rates = CARD,
            reps = counter_reps,
            #: the kernel's regions are the `@region` markers of the sources its line info names: warpline finds them
            sources = SOURCES,
            toolkit = TOOLKIT,
            venv = VENV,
            **common
        )
        if not stamp_level:
            native.alias(name = session, actual = ":" + session + ".plain", visibility = visibility)
            continue
        warpline_session(
            name = session + ".coarse",
            entry = ":%s.entry_stamped" % name,
            identity = identity,
            needs = INSPECT_NEEDS + locked,
            profile = [SAMPLED],
            stamps = True,
            reps = reps,
            venv = VENV,
            **common
        )
        warpline_session(
            name = session + ".coarse_bare",
            entry = ":%s.entry_stamped" % name,
            flush = True,
            identity = identity,
            needs = TIME_NEEDS + locked,
            stamps = True,
            reps = reps,
            venv = VENV,
            **common
        )
        if stamp_level == 2:
            warpline_session(
                name = session + ".detail_bare",
                entry = ":%s.entry_detailed" % name,
                flush = True,
                identity = identity,
                needs = TIME_NEEDS + locked,
                stamps = True,
                reps = reps,
                venv = VENV,
                **common
            )
        warpline_overlap(
            name = session,
            visibility = visibility,
            sessions = [":%s.%s" % (session, s) for s in ("plain", "coarse", "coarse_bare")],
            tags = ["manual"],
        )

kernel_inspect = macro(
    doc = """`:inspect`, warpline's SESSIONS of the kernel and their OVERLAP, for debugging and inspection, on each of its cells, one cell a run:
    the first cell's under `inspect` (`inspect.<first cell>` an alias), each other's under `inspect.<cell>`, and under each a
    target a clock of `clocks` (0: the card's own clock; a level in MHz: `.<mhz>`). Every session of a cell names its IDENTITY, the
    kernel's package and the cell (`session_identity`), the caller's own text: the kernel it is of, its place, is warpline's, read from
    what ran (the profile's one kernel; a stamped-only run's, the harness's probe of its launch). No kernel's name is declared here.

    At level zero `:inspect` aliases `:inspect.plain`. Counters are available at every level.
    At coarse and above `:inspect` is three sessions (`warpline_session`: one build under one setting of the instruments, its reps run by devtools' harness over a
    timing entry, a device action of its own) and their overlap (`warpline_overlap`, a CPU action): `inspect.plain` (the unstamped arm
    profiled: its time-sampled series), `inspect.coarse` (the coarse-stamped arm's twin entry, `inspect.entry_stamped`, profiled: its records and
    series) and `inspect.coarse_bare` (the stamped arm outside the profiler, the L2 flushed before each rep as `:time`'s: a real run's
    timeline). One box serves the three (their affinity key). Beside them, and no part of the overlap, `inspect.counters`: the unstamped
    arm's per-instruction counters grouped into the kernel's regions (the `//: @region NAME` markers in its sources, which warpline finds
    from the binary's line info: no regions file) and priced at the card (`CARD`), a few reps: the instruction stream the kernel's
    `:floor` judges its time against (`kernel_floor`, bazel/floor.bzl). ONE LIBRARY SERVES THEM ALL, the tree's own (`//:library`, the timing bundle's), the counters' line listing reading the image of the architecture it is built for (`BUILT_ARCHS`):
    a stamped session's entry asks for its arm by its call's descriptor (`params["stamp_level"]`, the stamp level an internal descriptor
    states: docs/specs/measurement/stamps.md), never for another binary.""",
    implementation = _kernel_inspect_impl,
    attrs = {
        "arm": attr.string(mandatory = True, configurable = False, doc = "the kernel's timing subject (`measure/subjects.py`)"),
        "cells": attr.string_list(mandatory = True, configurable = False, doc = "the cells it runs on, `:time`'s list, in its order"),
        "package": attr.string(mandatory = True, configurable = False, doc = "the kernel's package, from the root (`package_name()`): the sessions' affinity key and the first part of their identity"),
        "clocks": attr.int_list(default = [0], configurable = False, doc = "0, the card's own clock, and the levels to lock, MHz: an `:inspect` each"),
        "reps": attr.int(default = 30, configurable = False, doc = "the call's repetitions in each session the overlap stacks (the sampled and the stamped ones)"),
        "counter_reps": attr.int(default = 3, configurable = False, doc = "the call's repetitions in `inspect.counters`, the per-instruction counters' own short session"),
        "stamp_level": attr.int(default = 0, values = [0, 1, 2], configurable = False, doc = "Highest inspection level supported on these cells. 0 plain, 1 coarse, 2 detail."),
    },
)

def _kernel_sanitize_impl(name, visibility, tests, exceptions, tool_options, timeout):
    check_kernel_target(name, "sanitize")
    device_sanitize(
        tags = ["release"],
        name = name,
        visibility = visibility,
        tests = tests,
        needs = ["sm_%s" % arch for arch in BUILT_ARCHS],
        exceptions = exceptions,
        tool_options = tool_options,
        timeout = timeout,
        data = SANITIZE_DATA,
        memory_gb = SANITIZE_MEMORY_GB,
    )

kernel_sanitize = macro(
    doc = """`:sanitize`, the kernel's compute-sanitizer lane (fsla-devtools' `device_sanitize`, which reads each tool's whole report): the
    tests it launches under each tool (`tests`) and the exceptions the kernel declares beside it (`exceptions`, JSON text: `allowed_api`,
    `asserted`) and the options a tool needs of compute-sanitizer for this kernel (`tool_options`: a tool to its option list, each option
    with its reason in the kernel's BUILD), run by a person when the kernel's stage completes and never part of a suite a commit runs. A kernel with no such test
    declares its exemption in its `kernel_obligations`.""",
    implementation = _kernel_sanitize_impl,
    attrs = {
        "tests": attr.string_list(mandatory = True, configurable = False, doc = "the pytest node ids it runs under compute-sanitizer, each a test of the kernel"),
        "exceptions": attr.string(configurable = False, doc = "the kernel's declared exceptions (`fsla_devtools.sanitize.exceptions_of`), as JSON text"),
        "tool_options": attr.string_list_dict(configurable = False, doc = "for a tool (memcheck, racecheck, synccheck, initcheck), the options passed to compute-sanitizer for that tool's run alone, as given"),
        "timeout": attr.string(default = "eternal", configurable = False, values = ["short", "moderate", "long", "eternal"], doc = "the lane's kill timeout, about three times its slowest measured run (docs/rules/testing/first-run.md): the router reserves a start at it"),
    },
)

def kernel_obligations(kernel, oracle, sanitizer, phases, manifest, time, stored, floor, unit, integration, first_run, layout, stamps = None):
    """HOW A KERNEL MEETS EACH OBLIGATION, declared beside it (docs/guides/tools/coverage.md): per obligation a POINTER to the
    artifact that meets it, `{"exempt": reason}` or `{"owed": reason}`. It is no macro: it makes no target and holds a declaration, read by
    AST: `tools/lint/coverage.py` reads the call
    and the signature's obligations from this file, and fails a kernel the source defines that no call names, a pointer to
    nothing, and an obligation a call leaves out (Bazel refuses a missing argument). `stamps`, the kernel's stamped run, is the one
    optional parameter: a kernel that has a stamped arm points it at `//:library`, and one without leaves it out."""
