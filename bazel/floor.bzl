"""THE FLOOR GATE (docs/guides/floors.md#a-kernels-measurements, docs/specs/performance/targets.md): a kernel's `:floor`, declared
next to it by `kernel_floor`: warpline's `warpline_floor_test` over the kernel's `:time` OUTPUT --
the timing session's device action, whose sample directory holds its GPU time and the clock it ran at -- against warpline's floor
of its work function at that clock, within the project's factor and not under it, an owed bound a strict expected failure. It
depends on the device action, so where no GPU platform is served it is skipped, and where one is it judges the tree; it reads no
store, which is the record of what was run. fsla writes no pricing: the work function, the cell, the card and the factor are its
declarations, the reading and the floor warpline's. a kernel's `kernel_obligations` `floor` (bazel/measurements.bzl) points at
the test, or says why a kernel has none."""

load("@bazel_skylib//rules:write_file.bzl", "write_file")
load("@fsla_cells//:cells.bzl", "CELLS")
load("@warpline//:defs.bzl", "warpline_floor_test")

#: THE LINE (docs/guides/pipelining.md): a kernel's time at most 1.15x the largest of its floors
FACTOR = "1.15"

#: THE SM CLOCK THE FLOOR IS ASKED AT, GHz (warpline's floor is a function of it): the H100's highest clock, the one its rates' table
#: was a single row's at; the bound judges each run at the clock the run ran at, and this one prices the counters' bands
CLOCK_GHZ = "1.98"

#: THE CARD THE FLOORS AND THE CARRY'S CARVE PRICE WITH: warpline's H100 card, its facts and measured rates; the carve reads it at `CLOCK_GHZ`
#: through the hardware descriptor's card header (`//hardware:card`, `plan/card.h`)
CARD = "@warpline//warpline/facts/cards:h100-80gb-hbm3.json"

#: THE WORK FUNCTIONS: every kernel's `<name>_work.py` in measure/floors, `work(descriptor, cell)` its work on a descriptor and a cell's facts
WORKS = "//measure/floors:works"

#: THE KERNEL'S TIME THE GATE READS: its `:time` session's device action (the split session's `:time.measured`), whose output is the
#: sample directory -- its one member's median GPU time and the SM clock it ran at
TIME = ":time.measured"

def cell_facts(cell):
    """A central cell's facts (`@fsla_cells//:cells.bzl`'s `CELLS`: its sizes, routing and names), the object a work function
    is called with; a cell no central registry has fails."""
    if cell not in CELLS:
        fail("kernel_floor: no central cell %r (@fsla_cells//:cells.bzl)" % cell)
    return CELLS[cell]

def _kernel_floor_impl(name, visibility, work, cell, rates, factor, owed):
    write_file(
        name = name + "_cell",
        out = name + ".cell.json",
        content = [json.encode(cell_facts(cell))],
    )
    warpline_floor_test(
        name = name,
        visibility = visibility,
        tier = "integration",
        size = "medium",
        work_function = work,
        time = TIME,
        rates = rates,
        factor = factor,
        parameters = ":%s.cell.json" % name,
        deps = [Label(WORKS)],
        owed = owed or None,
    )

kernel_floor = macro(
    doc = """A kernel's floor gate on its `:time` output (docs/guides/floors.md#a-kernels-measurements), declared in the kernel's own
    package next to its `:time`, named `floor`: `floor` the test (warpline's `warpline_floor_test`), `floor.time` the timing session's
    output it reads (`TIME`), `floor.cell.json` the cell's facts.""",
    implementation = _kernel_floor_impl,
    attrs = {
        "work": attr.string(mandatory = True, configurable = False, doc = "the kernel's work function, `<stem>_work:work` (measure/floors/<stem>_work.py)"),
        "cell": attr.string(mandatory = True, configurable = False, doc = "the central cell its `:time` runs on (`@fsla_cells//:cells.bzl`'s `CELLS`)"),
        "rates": attr.label(default = CARD, allow_single_file = True, configurable = False, doc = "the card's facts and rates (`CARD`)"),
        "factor": attr.string(default = FACTOR, configurable = False, doc = "the project's factor over the floor (`FACTOR`)"),
        "owed": attr.string(configurable = False, doc = "why the kernel is known to be over its bound: the gate then passes while it is over and fails once it is within, so a kernel that arrives flips it"),
    },
)
