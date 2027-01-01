"""THE RUNTIME UNITS: the hand units under `src/common/` that define no kernel -- the card's facts and the
selection that every kernel's host side calls. The library links them. `tests/integration/test_units_list.py` holds this list to
`tools/kernels.py`'s `runtime_units`, which derives it from the source."""

RUNTIME_UNITS = [
    "src/common/arch_runtime.cu",
    "src/common/plan/backward.cu",
    "src/common/plan/environment.cu",
    "src/common/select.cu",
]

#: EVERY HAND UNIT of `src/` (the runtime's and the dispatch units, the device stamp's and the planner's), which the scoped units'
#: test reads (`tests/integration/test_scoped_units.py`, which derives the units the scope decides from these); `tests/integration/test_units_list.py` holds this list to the sources
HAND_UNITS = [
    "src/carry/carry.cu",
    "src/carry_backward_plan/carry_backward_plan.cu",
    "src/carry_backward_read/carry_backward_read.cu",
    "src/carry_backward_write/carry_backward_write.cu",
    "src/carry_plan/dispatch.cu",
    "src/common/arch_runtime.cu",
    "src/common/build_stamp.cu",
    "src/common/plan/backward.cu",
    "src/common/plan/environment.cu",
    "src/common/select.cu",
    "src/decode/decode.cu",
    "src/intra/intra.cu",
    "src/produce_decode/produce_decode.cu",
    "src/produce_prefill/produce_prefill.cu",
    "src/produce_prefill_backward/produce_prefill_backward.cu",
    "src/readout/readout.cu",
    "src/readout_backward/readout_backward.cu",
]
