# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Bind the hidden projection over the actual scratch produced by activation."""
import ctypes
from pathlib import Path

import torch

from csrc.fsla.src.produce_prefill_backward.tests.activation_subject import bind, image_launch


def check_value_panel(packed, dv, values, rows=None):
    if packed is None:
        return
    pitch = (values + 15) // 16 * 16
    shape = (*dv.shape[:2], pitch) if rows is None else (rows, pitch)
    if (packed.shape != shape or packed.device != dv.device
            or packed.dtype != torch.bfloat16 or not packed.is_contiguous()
            or packed.data_ptr() % 16):
        raise ValueError("invalid packed value panel")


def projection(z, dv, wr, wv, dx, capacity, *, packed=None, panel=None):
    image = Path(__file__).resolve().parents[5] / "tests" / "pullback_probe.so"
    run = ctypes.CDLL(str(image)).hidden_pullback
    run.restype = ctypes.c_char_p
    run.argtypes = [ctypes.c_void_p, ctypes.c_int64] + [ctypes.c_void_p] * 7
    b, tokens = dv.shape[:2] if panel is not None else z.shape[:2]
    pitch = z.shape[-1]
    if panel is not None and (z.ndim != 2 or not 0 <= panel[0] < panel[0] + panel[1] <= b * tokens // 64
                              or z.shape[0] < panel[1] * 64):
        raise ValueError("invalid hidden panel range")
    routed, hidden = wr.view(-1, dx.shape[-1]).shape
    values = wv.shape[0]
    check_value_panel(packed, dv, values, None if panel is None else z.shape[0])
    if (not dx.is_cuda or min(b, tokens, capacity) < 1
            or max(b * tokens, pitch, values, hidden, routed, dx.shape[1]) >= 2 ** 31
            or dv.shape[:2] != (b, tokens) or dv.numel() != b * tokens * values or dx.shape[0] != b
            or wv.shape != (values, hidden) or dx.stride()[-2:] != (hidden, 1)
            or any(t.dtype != torch.bfloat16 for t in (wr, wv, z))
            or any(t.dtype != torch.float32 for t in (dx, dv))
            or any(t.device != dx.device or not t.is_contiguous() for t in (z, dv, wr, wv))
            or any(t.data_ptr() % 16 for t in (z, wr, wv))):
        raise ValueError("invalid hidden projection operands")
    start = dx.data_ptr()
    end = start + ((b - 1) * dx.stride(0) + dx.shape[1] * hidden) * dx.element_size()
    for t in (z, dv, wr, wv, packed):
        if t is None:
            continue
        if start < t.data_ptr() + t.numel() * t.element_size() and t.data_ptr() < end:
            raise ValueError("hidden destination overlaps a source")
    tiles = b * tokens // 64
    panels = (tiles + capacity - 1) // capacity
    calls = []
    if panel is None:
        ranges = [(i * (tiles // panels) + min(i, tiles % panels),
                   tiles // panels + (i < tiles % panels)) for i in range(panels)]
    else:
        ranges = [panel]
    for first, count in ranges:
        rows = count * 64
        local = 0 if panel is not None else first * 64
        args = (ctypes.c_int * 9)(tokens, dx.shape[1], routed, values, hidden, pitch, first * 64, rows, b)
        calls.append((args, dx.stride(0), z.data_ptr() + local * pitch * z.element_size(),
                      wr.data_ptr(), wv.data_ptr(), dv.data_ptr(), dx.data_ptr(),
                      packed.data_ptr() + local * packed.shape[-1] * 2 if packed is not None else None))
    storage = z, dv, wr, wv, dx, packed

    def call():
        stream = torch.cuda.current_stream(storage[0].device).cuda_stream
        for args in calls:
            error = run(*args, stream)
            if error:
                raise RuntimeError(error.decode())

    return call


def prepared(cell):
    from measure.backward import prepare
    from measure.cells.layer import build

    with torch.no_grad():
        entry = prepare("produce_prefill_backward", build(cell))
    inputs = entry.inputs
    weights = inputs["weights"]
    gradients = [v for pair in zip(inputs["write"], inputs["read"], strict=True) for v in pair]
    b, t = entry.made.values.shape[:2]
    capacity = b * t // 64
    activate, scratch, _, db, dg, _ = bind(image_launch(), inputs["routing"], entry.made,
                                          gradients, entry.tokens, 15, capacity, verify=False)
    activate()
    pitch = (weights.route_W.numel() // inputs["x"].shape[-1] + 15) // 16 * 16
    z = scratch[:2 * b * t * pitch].view(torch.bfloat16).view(b, t, pitch)
    dx = entry.outputs["x"]
    operands = z, inputs["values"], weights.route_W, weights.v_W, dx
    project = projection(*operands, capacity)

    def reset():
        db.zero_()
        dg.zero_()
        dx.zero_()

    return activate, project, reset, operands


def timed(cell, params):
    """The timed region excludes the producer of the packed rows."""
    from fsla_devtools.timing import Timed

    _, project, reset, operands = prepared(cell)
    z, _, _, _, dx = operands
    reset()
    facts = dict(subject=params["arm"], cell=cell.name, tokens=dx.shape[1], panel_bytes=z.numel() * z.element_size(),
                 device=torch.cuda.get_device_name(), torch=torch.__version__)
    return Timed(launch=project, built=facts, reset=reset)
