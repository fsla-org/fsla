"""THIS TREE'S TIMING ENTRIES AND DIFF SIDES, generated from the central cells' fields (`@fsla_cells//:cells.bzl`'s
`CELLS`, docs/guides/measurement.md#entries): every subject of `measure/subjects.py` on every cell of its kind it takes, and
each diff surface of `tests/oracle/sides.py` on the cells it runs on -- selected by the cells' facts, never by a name's
spelling, and each a label, so a name this tree does not have fails the analysis of whatever names it."""

load("@fsla_cells//:cells.bzl", "CELLS")
load("//bazel:defs.bzl", "diff_side", "timing_entry")

#: THE SUBJECTS, the one roster: each one's cell kind, whether it takes only a cell with decode steps, and whether it takes
#: only a cell with a context (a layer cell that continues a prefill: every other layer subject takes a cell without one;
#: `measure/subjects.py` reads this literal by AST for each subject's kind, decodes and continues)
SUBJECTS = {
    "op_prefill_synthetic_stateless": ("carry", False, False),
    "op_prefill_synthetic_retaining": ("carry", False, False),
    "kernel_carry": ("carry", False, False),
    "kernel_carry_plan": ("carry", False, False),
    "kernel_intra": ("carry", False, False),
    "kernel_readout": ("carry", False, False),
    "kernel_produce_prefill": ("layer", False, False),
    "kernel_produce_decode": ("layer", False, False),
    "kernel_readout_backward": ("layer", False, False),
    "kernel_carry_backward_plan": ("layer", False, False),
    "kernel_carry_backward_plan_write": ("layer", False, False),
    "kernel_carry_backward_read": ("layer", False, False),
    "kernel_carry_backward_write": ("layer", False, False),
    "kernel_intra_backward": ("layer", False, False),
    "kernel_produce_prefill_backward": ("layer", False, False),
    "projected_prefill_stateless": ("layer", False, False),
    "projected_prefill_retaining": ("layer", False, False),
    "op_prefill_stateless": ("layer", False, False),
    "op_prefill_retaining": ("layer", False, False),
    "op_prefill_continued": ("layer", False, True),
    "op_decode_empty": ("layer", True, False),
    "op_decode_populated": ("layer", True, False),
    "layer_prefill_stateless": ("layer", False, False),
    "layer_training_forward_stateless": ("layer", False, False),
    "layer_training_backward_stateless": ("layer", False, False),
    "layer_training_step_stateless": ("layer", False, False),
    "layer_prefill_retaining": ("layer", False, False),
    "layer_prefill_continued": ("layer", False, True),
    "layer_decode_empty": ("layer", True, False),
    "layer_decode_populated": ("layer", True, False),
    "op_decode_synthetic": ("decode", False, False),
    "kernel_decode": ("decode", False, False),
    "projected_decode_empty": ("layer", True, False),
    "projected_decode_populated": ("layer", True, False),
    "projected_prefill_continued": ("layer", False, True),
}

#: THE DIFF SURFACES (`tests/oracle/sides.py`): the side executor, the cells it runs on (a cell kind and, where it has
#: one, a tier), and whether it runs on the device. The oracle runs `naive_fsla` forward AND backward in fp64, and
#: autograd retains the recurrence's state at every token: MEASURED (2026-09-16) a peak above nine times
#: `B * H * T * N * (DV + 1) * 8` bytes, so it admits only the cells whose retained state at B 1, H 2 is under
#: `RETAINED_STATE_BUDGET`, and the excluded cells are a consequence a reader can compute.
SURFACES = {
    "oracle": ("tests.oracle.sides:oracle", "carry", "oracle", False),
    "producer": ("tests.oracle.sides:producer", "producer", None, False),
    "carry-kernel": ("tests.oracle.sides:carry_kernel", "carry", "oracle", True),
}
RETAINED_STATE_BUDGET = 512 * 1024 * 1024
BACKWARD_SURFACES = ["oracle"]

def _states(cell):
    n = 1
    for width in cell["routing"]["topology"]:
        n *= width
    return n

def _retained_state_bytes(cell, batch = 1, heads = 2):
    return batch * heads * cell["tokens"] * _states(cell) * (cell["dv"] + 1) * 8

def surface_cells(surface):
    """The cells one surface runs on: its kind, at its tier where it has one, under the backward's budget where it runs
    a backward."""
    _executor, kind, tier, _device = SURFACES[surface]
    return sorted([name for name, cell in CELLS.items() if cell["kind"] == kind and
                   (tier == None or cell["tier"] == tier) and
                   (surface not in BACKWARD_SURFACES or _retained_state_bytes(cell) < RETAINED_STATE_BUDGET)])

def entry_name(arm, cell):
    """A timing entry's name: its arm and its cell."""
    return "%s_%s" % (arm, cell)

def timing_entries():
    """Declare every timing entry. Return just the forward names for the inference memory session."""
    names = []
    for arm, (kind, decodes, continues) in SUBJECTS.items():
        for cell, fields in sorted(CELLS.items()):
            if fields["kind"] != kind or (decodes and fields["decode_steps"] == 0):
                continue
            if (fields["context"] > 0) != continues:
                continue
            timing_entry(
                name = entry_name(arm, cell),
                visibility = ["//:__subpackages__"],
                cells = ["@fsla_cells//:" + cell],
                executor = "measure.provider:timed",
                params = json.encode({"arm": arm, "scope": arm.split("_")[0]}),
            )
            if "backward" not in arm.split("_") and not arm.startswith("layer_training_"):
                names.append(entry_name(arm, cell))
    return names

def diff_sides():
    """One diff side a surface (`side_<surface>`), over the cells it runs on."""
    for surface, (executor, _kind, _tier, device) in SURFACES.items():
        diff_side(
            name = "side_" + surface,
            visibility = ["//:__subpackages__"],
            cells = ["@fsla_cells//:" + c for c in surface_cells(surface)],
            device = device,
            executor = executor,
        )
