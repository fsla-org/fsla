# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Isolated weight projection with the same packed input as the hidden projection."""
import ctypes
from pathlib import Path

import torch

from csrc.fsla.src.produce_prefill_backward.tests.activation_subject import bind, image_launch
from csrc.fsla.src.produce_prefill_backward.tests.hidden_subject import check_value_panel


def projection(x, z, dv, dr, dw, width, capacity, routed, *,
               slices=1, route_slices=1, allowance=0, packed=None, panel=None, workspace=None):
    image = Path(__file__).resolve().parents[5] / "tests" / "pullback_probe.so"
    run = ctypes.CDLL(str(image)).weight_pullback
    run.restype = ctypes.c_char_p
    run.argtypes = ([ctypes.c_void_p, ctypes.c_int64] + [ctypes.c_void_p] * 6
                    + [ctypes.c_int64, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p])
    b, logical, hidden = x.shape
    tokens = dv.shape[1] if panel is not None else z.shape[1]
    pitch = z.shape[-1]
    if panel is not None and (z.ndim != 2 or not 0 <= panel[0] < panel[0] + panel[1] <= b * tokens // 64
                              or z.shape[0] < panel[1] * 64):
        raise ValueError("invalid weight panel range")
    values = dv.flatten(2).shape[-1]
    check_value_panel(packed, dv, values, None if panel is None else z.shape[0])
    if (min(capacity, b, logical, hidden, values, routed) < 1 or width not in (64, 128)
            or max(b * tokens, logical, hidden, routed, values, pitch) >= 2 ** 31
            or tokens != (logical + 63) // 64 * 64 or not x.is_cuda or x.dtype != torch.bfloat16 or x.stride(-1) != 1
            or (logical > 1 and x.stride(1) != hidden) or x.data_ptr() % 16 or z.data_ptr() % 16
            or (panel is None and z.shape[0] != b) or dv.shape[:2] != (b, tokens) or z.dtype != x.dtype
            or dv.dtype != torch.float32 or not z.is_contiguous() or not dv.is_contiguous()
            or z.device != x.device or dv.device != x.device):
        raise ValueError("invalid projection sources")
    sources = [x, z, dv] + ([] if packed is None else [packed])
    for dst, rows in ((dr, routed), (dw, values)):
        if dst is None:
            continue
        if (dst.device != x.device or not dst.is_contiguous() or dst.dtype != torch.float32
                or dst.numel() != rows * hidden
                or any(dst.untyped_storage().data_ptr() == t.untyped_storage().data_ptr() for t in sources)):
            raise ValueError("invalid weight accumulator")
        sources.append(dst)
    stride = x.stride(0) if b > 1 else logical * hidden
    if not (1 <= slices <= 8 and 1 <= route_slices <= 8) or allowance < 0:
        raise ValueError("invalid value split request")
    plane = values * hidden * 4
    route_plane = routed * hidden * 4
    desired = (min(capacity, slices) - 1) * plane if dw is not None else 0
    if dr is not None:
        desired += (min(capacity, route_slices) - 1) * route_plane
    allocated = min(desired, allowance) // 4
    partials = torch.empty(allocated, device=x.device, dtype=torch.float32) if workspace is None else workspace
    if (partials.device != x.device or partials.dtype != torch.float32 or not partials.is_contiguous()
            or partials.numel() < allocated):
        raise ValueError("invalid weight workspace")
    sources.append(partials)
    ranges = ([panel] if panel is not None else
              [(first, min(capacity, b * tokens // 64 - first)) for first in range(0, b * tokens // 64, capacity)])
    calls = []
    for first, count in ranges:
        local = 0 if panel is not None else first * 64
        args = (ctypes.c_int * 9)(b, logical, hidden, routed, values, pitch, first, count, width)
        calls.append((args, stride, z.data_ptr() + local * pitch * z.element_size(),
                      x.data_ptr(), dv.data_ptr(), None if dr is None else dr.data_ptr(),
                      None if dw is None else dw.data_ptr(),
                      partials.data_ptr() if allocated else None, allocated * 4, slices, route_slices,
                      packed.data_ptr() + local * packed.shape[-1] * 2 if packed is not None else None))

    def call():
        stream = torch.cuda.current_stream(sources[0].device).cuda_stream
        for args in calls:
            error = run(*args, stream)
            if error:
                raise RuntimeError(error.decode())

    return call


def timed(cell, params):
    if params.get("fixed_budget"):
        from csrc.fsla.src.produce_prefill_backward.tests.budget_subject import timed_budget

        return timed_budget(cell, params)

    if params.get("both"):
        return timed_projections(cell, params)

    from fsla_devtools.timing import Timed

    from measure.backward import prepare
    from measure.cells.layer import build

    with torch.no_grad():
        entry = prepare("produce_prefill_backward", build(cell))
    inputs = entry.inputs
    gradients = [v for pair in zip(inputs["write"], inputs["read"], strict=True) for v in pair]
    b, t = entry.made.values.shape[:2]
    capacity = b * t // 64
    activate, scratch, _, _, _, _ = bind(image_launch(), inputs["routing"], entry.made,
                                        gradients, entry.tokens, 15, capacity, verify=False)
    activate()
    dr, dw = entry.outputs["route_W"], entry.outputs["v_W"]
    routed = dr.numel() // dr.shape[-1]
    pitch = (routed + 15) // 16 * 16
    z = scratch[:2 * b * t * pitch].view(torch.bfloat16).view(b, t, pitch)
    slices = params.get("slices", 1)
    route_slices = params.get("route_slices", 1)
    split_bytes = (slices - 1) * dw.numel() * dw.element_size() + (route_slices - 1) * dr.numel() * dr.element_size()
    call = projection(inputs["x"], z, inputs["values"], dr, dw, params["width"], capacity, routed,
                      slices=slices, route_slices=route_slices, allowance=split_bytes)

    def reset():
        dr.zero_()
        dw.zero_()

    reset()
    facts = dict(subject="producer_weight", cell=cell.name, width=params["width"], slices=slices,
                 device=torch.cuda.get_device_name(), torch=torch.__version__)
    return Timed(launch=call, built=facts, reset=reset)


def value_panel(dv):
    flat = dv.flatten(2)
    pitch = (flat.shape[-1] + 15) // 16 * 16
    packed = torch.zeros((*flat.shape[:2], pitch), device=dv.device, dtype=torch.bfloat16)

    def pack():
        packed[..., :flat.shape[-1]].copy_(flat)

    return packed, pack


def timed_projections(cell, params):
    from fsla_devtools.timing import Timed

    from csrc.fsla.src.produce_prefill_backward.tests.hidden_subject import projection as hidden_projection
    from measure.backward import prepare
    from measure.cells.layer import build

    with torch.no_grad():
        entry = prepare("produce_prefill_backward", build(cell))
    inputs = entry.inputs
    gradients = [v for pair in zip(inputs["write"], inputs["read"], strict=True) for v in pair]
    b, t = entry.made.values.shape[:2]
    capacity = b * t // 64
    activate, scratch, _, _, _, _ = bind(image_launch(), inputs["routing"], entry.made,
                                        gradients, entry.tokens, 15, capacity, verify=False)
    activate()
    dr, dw, dx = (entry.outputs[k] for k in ("route_W", "v_W", "x"))
    routed = dr.numel() // dr.shape[-1]
    pitch = (routed + 15) // 16 * 16
    z = scratch[:2 * b * t * pitch].view(torch.bfloat16).view(b, t, pitch)
    dv = inputs["values"]
    weights = inputs["weights"]
    packed, pack = value_panel(dv) if params["packed"] else (None, None)
    slices = params["slices"]
    hidden = hidden_projection(z, dv, weights.route_W, weights.v_W, dx, capacity, packed=packed)
    weight = projection(inputs["x"], z, dv, dr, dw, 128, capacity, routed,
                        slices=slices, allowance=(slices - 1) * dw.numel() * dw.element_size(), packed=packed)

    def call():
        if pack is not None:
            pack()
        hidden()
        weight()

    def reset():
        dx.zero_()
        dr.zero_()
        dw.zero_()

    reset()
    return Timed(launch=call, reset=reset,
                 built=dict(cell=cell.name, slices=slices,
                            value_panel_bytes=packed.numel() * packed.element_size() if packed is not None else 0))
