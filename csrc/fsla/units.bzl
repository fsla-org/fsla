"""THE RUNTIME UNITS: the hand units under `src/common/` that define no kernel -- the card's facts and the
selection that every kernel's host side calls. The library links them. `tests/integration/test_units_list.py` holds this list to
`tools/kernels.py`'s `runtime_units`, which derives it from the source."""

RUNTIME_UNITS = [
    "src/common/arch_runtime.cu",
    "src/common/plan/environment.cu",
    "src/common/select.cu",
]

#: EVERY HAND UNIT of `src/` (the runtime's and the dispatch units, the device stamp's and the planner's), which the scoped units'
#: test reads (`tests/integration/test_scoped_units.py`); `tests/integration/test_units_list.py` holds this list to the sources
HAND_UNITS = [
    "src/carry/carry.cu",
    "src/carry_plan/dispatch.cu",
    "src/common/arch_runtime.cu",
    "src/common/build_stamp.cu",
    "src/common/plan/environment.cu",
    "src/common/select.cu",
    "src/intra/intra.cu",
    "src/produce/produce.cu",
]

#: THE UNITS THE BUILD'S SCOPE DECIDES (`--//:distributed`, docs/guides/build-graph.md#arms): the hand units that read the contract
#: (`plan/<kernel>/contract.h`) or an arm family's selection header -- a family's dispatch unit, the planner's environment unit --
#: compiled once a scope and named by the library's `scoped_deps`; every other unit is compiled once and linked by the tree's own
#: library and the distributed one. `tests/integration/test_scoped_units.py` holds this list, and the library's two lists, to the sources
SCOPED_UNITS = [
    "src/carry/carry.cu",
    "src/carry_plan/dispatch.cu",
    "src/common/plan/environment.cu",
    "src/intra/intra.cu",
    "src/produce/produce.cu",
]
