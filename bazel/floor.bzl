"""THE FLOOR GATE (docs/guides/floors.md#a-kernels-measurements, docs/specs/performance/targets.md): a kernel's `:floor` and
`:floor.<cell>`, a test a cell of its `:time` session, declared next to it by `kernel_floor`: warpline's `warpline_floor_test`
over the cell's own record of the kernel's ONE `:time` session (`:time.<cell>`, a CPU slice of the session's device action,
whose sample directory holds the cell's GPU time and the clock it ran at) against warpline's floor of its work function on
the cell at that clock, within the project's factor and not under it, an owed bound a strict expected failure. It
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

#: THE KERNEL'S TIMING SESSION, one device action over its cells (`kernel_time`, bazel/measurements.bzl)
TIME_SESSION = "time"

def cell_time(cell):
    """THE TIME A CELL'S GATE READS: the cell's record of the one `:time` session (`:time.<cell>`, devtools' member record), whose
    sample directory holds that member alone -- its median GPU time and the SM clock it ran at."""
    return ":%s.%s" % (TIME_SESSION, cell)

def cell_target(name, cells, cell):
    """A cell's target of a measurement named `name` over `cells`: the first cell keeps the unsuffixed name, every other is
    `<name>.<cell>` (the first cell's `<name>.<cell>` an alias of it)."""
    return name if cell == cells[0] else "%s.%s" % (name, cell)

def checked_cells(macro, cells):
    """`cells`, each a central cell once, at least one: a measurement's cells, its first the one its unsuffixed names are of."""
    if not cells:
        fail("%s: a kernel's measurements name at least one cell" % macro)
    for at, cell in enumerate(cells):
        if cell in cells[:at]:
            fail("%s: the cell %s is named twice" % (macro, cell))
        cell_facts(cell)
    return cells

def cell_facts(cell):
    """A central cell's facts (`@fsla_cells//:cells.bzl`'s `CELLS`: its sizes, routing and names), the object a work function
    is called with; a cell no central registry has fails."""
    if cell not in CELLS:
        fail("kernel_floor: no central cell %r (@fsla_cells//:cells.bzl)" % cell)
    return CELLS[cell]

def _kernel_floor_impl(name, visibility, work, cells, rates, factor, owed):
    for cell in checked_cells(name, cells):
        target = cell_target(name, cells, cell)
        write_file(
            name = target + "_cell",
            out = target + ".cell.json",
            content = [json.encode(cell_facts(cell))],
        )
        warpline_floor_test(
            name = target,
            visibility = visibility,
            tier = "integration",
            size = "medium",
            tags = ["gpu"],
            work_function = work,
            time = cell_time(cell),
            rates = rates,
            factor = factor,
            parameters = ":%s.cell.json" % target,
            deps = [Label(WORKS)],
            owed = owed or None,
        )

    #: the first cell's suffixed name, the unsuffixed test's
    native.alias(name = "%s.%s" % (name, cells[0]), visibility = visibility, actual = ":" + name, tags = ["manual"])

kernel_floor = macro(
    doc = """A kernel's floor gates on its `:time` session's cells (docs/guides/floors.md#a-kernels-measurements), declared in the
    kernel's own package next to its `:time`, named `floor`: a test a cell (warpline's `warpline_floor_test`), `floor` the first
    cell's and `floor.<cell>` each other's (`floor.<first cell>` an alias of `floor`), each reading the cell's record of the one
    session (`:time.<cell>`, `cell_time`) and its cell's facts (`<test>.cell.json`). No test needs a device of its own: the
    session's one device action is the only measurement.""",
    implementation = _kernel_floor_impl,
    attrs = {
        "work": attr.string(mandatory = True, configurable = False, doc = "the kernel's work function, `<stem>_work:work` (measure/floors/<stem>_work.py)"),
        "cells": attr.string_list(mandatory = True, configurable = False, doc = "the central cells its `:time` runs on, its first the unsuffixed `floor`'s (`@fsla_cells//:cells.bzl`'s `CELLS`)"),
        "rates": attr.label(default = CARD, allow_single_file = True, configurable = False, doc = "the card's facts and rates (`CARD`)"),
        "factor": attr.string(default = FACTOR, configurable = False, doc = "the project's factor over the floor (`FACTOR`)"),
        "owed": attr.string(configurable = False, doc = "why the kernel is known to be over its bound: the gate then passes while it is over and fails once it is within, so a kernel that arrives flips it"),
    },
)
