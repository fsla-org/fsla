# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Private activation and reduction calls. Only verification copies the panel for inspection."""
import ctypes
from pathlib import Path

import torch

from fsla.ops.produce import _routing


def image_launch():
    image = Path(__file__).resolve().parents[5] / "tests" / "pullback_probe.so"
    run = ctypes.CDLL(str(image)).pullback
    run.restype = ctypes.c_char_p
    run.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int64] + [ctypes.c_void_p] * 5
    return run


def bind(run, routing, made, gradients, logical, edges, capacity, *, verify=True, bias_only=False, bias_allowance=0):
    layout = routing.layout()
    widths, codes, slots = _routing(layout)
    b, h, t = made.routes.batch, made.routes.write_heads, made.routes.tokens
    r, j = layout.packed_router_width, layout.gain_columns
    shape = (b, h, t, logical, len(widths), layout.read_terms, r, j, made.maxima.shape[2], edges, 0, -1)
    pitch = -(-(h * (r + j)) // 16) * 16 if edges & 3 else 0
    bias = (r if edges & 4 else 0) + (j if edges & 8 else 0)
    size = capacity * (2 * 64 * pitch + 4 * h * bias)
    split_bytes = 4 * h * bias * 4
    extra = split_bytes if split_bytes <= bias_allowance and capacity >= 4 else 0
    scratch = torch.full((size + extra,), 255, device="cuda", dtype=torch.uint8)
    trace = torch.full((b, t, pitch if verify else 0), torch.nan, device="cuda", dtype=torch.bfloat16)
    db = torch.full((h, r), 0.25, device="cuda") if edges & 4 else None
    dg = torch.full((h, j), 0.25, device="cuda") if edges & 8 else None
    held = []

    def store(x):
        if x is None:
            return None
        held.append(x.cuda())
        return held[-1].data_ptr()

    cotangents = [x.cuda() for x in gradients]
    planes = []
    for i in range(len(widths)):
        for read in (0, 1):
            block = (made.routes.read if read else made.routes.write)[i]
            planes.extend((store(block.data), store(made.lo[1 - read][i]), store(block.scale),
                           cotangents[2 * i + read].data_ptr()))
    masks = [store(mask) for row in (*made.masks.read, made.masks.write) for mask in row]
    args = ((ctypes.c_int * len(shape))(*shape), (ctypes.c_int * len(widths))(*widths),
            (ctypes.c_int * len(codes))(*codes), (ctypes.c_int8 * len(slots))(*slots),
            (ctypes.c_void_p * len(planes))(*planes), (ctypes.c_void_p * len(masks))(*masks),
            store(made.gain), store(made.maxima), scratch.data_ptr(), size,
            db.data_ptr() if db is not None else None, dg.data_ptr() if dg is not None else None)

    storage = held, cotangents, scratch, trace, db, dg

    def call(panel=-1):
        args[0][-1] = panel
        output = storage[3]
        error = run(*args, output.data_ptr() if output.numel() else None,
                    scratch.data_ptr() + size if extra else None, torch.cuda.current_stream().cuda_stream)
        if error:
            raise RuntimeError(error.decode())

    if bias_only:
        if verify or capacity != b * t // 64 or (db is None and dg is None):
            raise ValueError("bias-only timing requires one prepared panel")
        call()
        args[0][-2] = 1

    return call, scratch, trace, db, dg, cotangents


def timed(cell, params):
    """One whole-segment panel. The projections and the verification copy are absent."""
    from fsla_devtools.timing import Timed

    from measure.backward import prepare
    from measure.cells.layer import build

    with torch.no_grad():
        entry = prepare("produce_prefill_backward", build(cell))
    inputs = entry.inputs
    gradients = [v for pair in zip(inputs["write"], inputs["read"], strict=True) for v in pair]
    capacity = entry.made.routes.batch * entry.made.routes.tokens // 64
    call, scratch, _, db, dg, _ = bind(image_launch(), inputs["routing"], entry.made, gradients,
                                        entry.tokens, 15, capacity, verify=False,
                                        bias_only=params.get("bias_only", False),
                                        bias_allowance=params.get("bias_allowance", 0))

    def reset():
        db.zero_()
        dg.zero_()

    reset()
    facts = dict(subject=params["arm"], cell=cell.name, tokens=entry.tokens, panel_bytes=scratch.numel(),
                 device=torch.cuda.get_device_name(), torch=torch.__version__)
    return Timed(launch=call, built=facts, reset=reset)
