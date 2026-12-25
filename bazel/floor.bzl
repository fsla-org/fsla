"""THE KERNEL'S FLOOR (docs/guides/floors.md#a-kernels-measurements, docs/specs/performance/targets.md): a kernel's `:floor` and
`:floor.<cell>`, a test a cell, declared next to it by `kernel_floor`: warpline's `warpline_run_floor_test`, the cell's record of
the kernel's ONE `:time` session (`:time.<cell>`, a CPU slice of the session's device action, whose sample directory holds the
cell's GPU time and the clock it ran at) against THE INSTRUCTION STREAM'S FLOOR, what the cell's launch executed (its counters
session, `:inspect.counters` or `:inspect.<cell>.counters`, `kernel_inspect`'s, priced at `CARD`): each stream's usage at the
card's best rates, nothing stalled and every stream overlapped, priced again at the time's clock -- the time within the project's
factor and not under it, an owed bound a strict expected failure. It depends on the device actions, so where no GPU platform is
served it is skipped, and where one is it judges the tree; it reads no store, which is the record of what was run. fsla writes
no pricing: the cells, the card and the factor are its declarations, the counts, the price and the verdict warpline's. A
kernel's `kernel_obligations` `floor` (bazel/measurements.bzl) points at the test, or says why a kernel has none."""

load("@fsla_cells//:cells.bzl", "CELLS")
load("@warpline//:defs.bzl", "warpline_run_floor_test")
load("//bazel:kernel_targets.bzl", "check_kernel_target")

#: THE LINE (docs/guides/pipelining.md): a kernel's time at most 1.15x the floor of what it executed
FACTOR = "1.15"

#: THE CARD THE FLOORS AND THE SESSIONS PRICE WITH: warpline's card of the built architecture's family (the B200's)
CARD = "@warpline//warpline/facts/cards:b200.json"

#: THE NEED OF THAT CARD (fsla-devtools' `card_<model>`, the card file's name): a session or a recording that must run on that one card
#: declares it, where a correctness test names the architecture alone
CARD_NEED = "card_" + CARD.rsplit(":", 1)[1].removesuffix(".json")

#: THE KERNEL'S TIMING SESSION, one device action over its cells (`kernel_time`, bazel/measurements.bzl)
TIME_SESSION = "time"
#: THE KERNEL'S INSPECTION (`kernel_inspect`, bazel/measurements.bzl), whose cells' counters sessions the floors price
INSPECT = "inspect"

def cell_time(cell):
    """THE TIME A CELL'S FLOOR READS: the cell's record of the one `:time` session (`:time.<cell>`, devtools' member record), whose
    sample directory holds that member alone -- its median GPU time and the SM clock it ran at."""
    return ":%s.%s" % (TIME_SESSION, cell)

def cell_target(name, cells, cell):
    """A cell's target of a measurement named `name` over `cells`: the first cell keeps the unsuffixed name, every other is
    `<name>.<cell>` (the first cell's `<name>.<cell>` an alias of it)."""
    return name if cell == cells[0] else "%s.%s" % (name, cell)

def checked_cells(macro, cells):
    """`cells`, each a central cell (`@fsla_cells//:cells.bzl`'s `CELLS`) once, at least one: a measurement's cells, its first the
    one its unsuffixed names are of."""
    if not cells:
        fail("%s: a kernel's measurements name at least one cell" % macro)
    for at, cell in enumerate(cells):
        if cell in cells[:at]:
            fail("%s: the cell %s is named twice" % (macro, cell))
        if cell not in CELLS:
            fail("%s: no central cell %r (@fsla_cells//:cells.bzl)" % (macro, cell))
    return cells

def _kernel_floor_impl(name, visibility, cells, owed):
    check_kernel_target(name, "floor")
    for cell in checked_cells(name, cells):
        warpline_run_floor_test(
            name = cell_target(name, cells, cell),
            visibility = visibility,
            tier = "integration",
            size = "medium",
            factor = FACTOR,
            owed = owed or None,
            rates = CARD,
            run = ":%s.counters" % cell_target(INSPECT, cells, cell),
            time = cell_time(cell),
        )

    #: the first cell's suffixed name, the unsuffixed test's
    native.alias(name = "%s.%s" % (name, cells[0]), visibility = visibility, actual = ":" + name)

kernel_floor = macro(
    doc = """A kernel's floor on its cells (docs/guides/floors.md#a-kernels-measurements), declared in the kernel's own package next to
    its `:time` and its `:inspect`, named `floor`: a test a cell (warpline's `warpline_run_floor_test`), `floor` the first cell's and
    `floor.<cell>` each other's (`floor.<first cell>` an alias of `floor`), each the cell's record of the one `:time` session
    (`:time.<cell>`, `cell_time`) against the floor of what the cell's launch executed (its counters session,
    `:inspect.counters` or `:inspect.<cell>.counters`, priced at `CARD`), within `FACTOR` and not under it. Its cells are
    `:time`'s and `:inspect`'s, in their order.""",
    implementation = _kernel_floor_impl,
    attrs = {
        "cells": attr.string_list(mandatory = True, configurable = False, doc = "the central cells `:time` and `:inspect` run on, in their order, its first the unsuffixed `floor`'s"),
        "owed": attr.string(configurable = False, doc = "why the kernel is known to be over its bound: the test then passes while it is over and fails once it is within, so a kernel that arrives flips it"),
    },
)
