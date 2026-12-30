"""Matched backward kernel suites over the registered BF16 layer cells."""

#: Two full windows and a partial third. The small state keeps the explicit FP64 leaf products tractable.
_WINDOWS = "layer-alt-entmax1.5-16x16x16-T8256-w2048-q4-h4-g4-s7605"
#: Dense and alternating routing at equal extents for the fast climb.
_DENSE = "layer-dense-softmax-16x16x16x16-T16384-w2048-q4-h4-g4-dec1-s7430"
_MIXED = "layer-alt-entmax1.5-16x16x16x16-T16384-w2048-q4-h4-g4-dec1-s7430"

BACKWARD_CLIMB = [_DENSE, _MIXED]
BACKWARD_TIMING = BACKWARD_CLIMB + [
    _WINDOWS,
    "layer-alt-entmax1.5-16x16x16x16-T65536-w2048-q4-h4-g4-s7401",
    "layer-alt-entmax1.5-256x256-T65536-w256-h4-g16-s11",
]

#: One window, narrow logical widths, ties, both sparse activations, sixteen terms and cross-window contributions.
BACKWARD_ORACLE = [
    "layer-dense-softmax-4-T40-w96-b3-dv32-h2-s7",
    "layer-w.entmax1.5.softmax-r.tied.entmax1.5-r.softmax.softmax-r.entmax1.5.tied-4x5-T300-w64-b2-q3-h3-s7",
    "layer-w.entmax2.softmax-r.tied.entmax2-r.softmax.softmax-r.entmax2.tied-4x5-T40-w96-b3-q3-dv32-h2-s7",
    "layer-alt-entmax1.5-16x16-T300-w192-q16-h3-g4-s7322",
    _WINDOWS,
]
