# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Bind the hidden projection over the actual scratch produced by activation."""
import ctypes
from pathlib import Path

import torch

from csrc.fsla.src.produce_prefill_backward.tests.activation_subject import bind, image_launch


def check_value_panel(packed, dv, values):
    if packed is None:
        return
    pitch = (values + 15) // 16 * 16
    if (packed.shape != (*dv.shape[:2], pitch) or packed.device != dv.device
            or packed.dtype != torch.bfloat16 or not packed.is_contiguous()
            or packed.data_ptr() % 16):
        raise ValueError("invalid packed value panel")


def projection(z, dv, wr, wv, dx, capacity, *, packed=None):
    image = Path(__file__).resolve().parents[5] / "tests" / "pullback_probe.so"
    run = ctypes.CDLL(str(image)).hidden_pullback
    run.restype = ctypes.c_char_p
    run.argtypes = [ctypes.c_void_p, ctypes.c_int64] + [ctypes.c_void_p] * 7
    b, tokens, pitch = z.shape
    routed, hidden = wr.view(-1, dx.shape[-1]).shape
    values = wv.shape[0]
    check_value_panel(packed, dv, values)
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
    first = 0
    for index in range(panels):
        rows = (tiles // panels + int(index < tiles % panels)) * 64
        args = (ctypes.c_int * 9)(tokens, dx.shape[1], routed, values, hidden, pitch, first, rows, b)
        calls.append((args, dx.stride(0), z.data_ptr() + first * pitch * z.element_size(),
                      wr.data_ptr(), wv.data_ptr(), dv.data_ptr(), dx.data_ptr(),
                      packed.data_ptr() + first * packed.shape[-1] * 2 if packed is not None else None))
        first += rows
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
