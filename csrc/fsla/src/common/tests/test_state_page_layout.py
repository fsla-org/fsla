# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE STATE'S VALUE LAYOUT HAS ONE ACCESSOR (docs/specs/state/format.md#value-layout, ruling 2026-12-02: the mirrored
record): `csrc/fsla/src/common/state_page.cuh`'s `Geometry` is the only code that computes a page offset, and every
mirror of it -- the host codec (`fsla.ops.fmt.PageLayout`, the oracle's seam) -- is held here to the accessor's own
numbers, which its probe prints (tests/BUILD.bazel `state_page_probe`, host code, no device). Then the record's facts the
ruling rests on, and the codec placing each field where the accessor says. No device.

Symbols: ``dv`` the stored width; ``r`` a leaf's place in its atom (0 to 15); a record ``2 dv + 8`` bytes.
"""
from __future__ import annotations

import json
import pathlib
import subprocess

import pytest
import torch

REPO = pathlib.Path(__file__).resolve().parents[5]
from fsla.ops import state_format as fmt  # noqa: E402

PROBE = REPO / "tests" / "state_page_probe"
WIDTHS = (32, 64, 96, 128)


@pytest.fixture(scope="module")
def accessor() -> dict:
    site = pathlib.Path(torch.__file__).parent.parent
    env = {"LD_LIBRARY_PATH": f"{site / 'torch' / 'lib'}:{site / 'nvidia' / 'cu13' / 'lib'}"}
    run = subprocess.run([str(PROBE)], capture_output=True, text=True, timeout=120, env=env)
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(run.stdout)


@pytest.mark.parametrize("dv", WIDTHS)
def test_the_codecs_layout_is_the_accessors(accessor, dv):
    want, layout = accessor["widths"][str(dv)], fmt.page_layout(dv)
    assert (accessor["tail"], accessor["mass_at"], accessor["exp_at"]) == (fmt.TAIL, fmt.MASS_AT, fmt.EXP_AT)
    assert (layout.record, layout.records, layout.bytes) == (want["record"], want["records"], want["atom"])
    for r, leaf in enumerate(want["leaves"]):
        assert (layout.hi(r), layout.tail(r), layout.lo(r), layout.window(r)) == (
            leaf["hi"], leaf["tail"], leaf["lo"], leaf["window"])


@pytest.mark.parametrize("dv", WIDTHS)
def test_the_mirrored_record_is_what_the_ruling_states(accessor, dv):
    """A record ``2 dv + 8``; every hi and window on 16 bytes; a window is its record's chunks, its hi and its tail inside
    it; a pair's tails share one chunk; the atom whole 64-byte blocks; a read atom's chunks live exactly where a record they
    touch is."""
    want = accessor["widths"][str(dv)]
    assert want["record"] == 2 * dv + 8 and want["atom"] == 16 * want["record"] + 16 * dv and want["atom"] % 64 == 0
    assert want["window_bytes"] == 2 * dv + 16
    for r, leaf in enumerate(want["leaves"]):
        start, end = r * want["record"], (r + 1) * want["record"]
        assert leaf["hi"] % 16 == 0 and leaf["window"] % 16 == 0
        assert leaf["window"] == start // 16 * 16 and leaf["window"] + want["window_bytes"] == -(-end // 16) * 16
        assert leaf["hi"] == leaf["window"] + leaf["window_hi"] and leaf["tail"] == leaf["window"] + leaf["window_tail"]
        assert start <= leaf["hi"] and leaf["hi"] + 2 * dv <= end and start <= leaf["tail"] and leaf["tail"] + 8 <= end
        assert leaf["lo"] == 16 * want["record"] + r * dv
        if r % 2:
            assert leaf["tail"] // 16 == want["leaves"][r - 1]["tail"] // 16
    for c, bits in enumerate(want["chunk_leaves"]):
        touched = {r for r in range(16) if r * want["record"] < 16 * (c + 1) and 16 * c < (r + 1) * want["record"]}
        assert bits == sum(1 << r for r in touched)
    if "chunks" in want:
        assert want["chunks"] == {"atom": want["atom"] // 16, "read": want["records"] // 16,
                                  "window": want["window_bytes"] // 16, "lo": dv // 16}


@pytest.mark.parametrize("dv", WIDTHS)
def test_the_codec_places_each_field_where_the_accessor_says_and_round_trips(dv):
    """A leaf's hi s16s at ``hi(r)``, its lo bytes at ``lo(r)``, its mass at ``tail(r)`` and its group exponents after
    it, pads zero. A read-only load drops the low byte and stays within the encoder's range."""
    layout = fmt.page_layout(dv)
    torch.manual_seed(dv)
    logical = torch.randn(2, 16, dv + 1) * torch.logspace(-6, 6, dv + 1)
    logical[1, 5, :dv] = 0
    stored = fmt.encode_pages(logical)
    again = fmt.decode_pages(stored, dv)
    assert torch.equal(fmt.encode_pages(again), stored)
    assert torch.equal(again[..., dv], logical[..., dv])
    page = stored[0]
    for r in range(16):
        tail = layout.tail(r)
        assert page[tail:tail + 4].view(torch.float32).item() == logical[0, r, dv].item()
        assert not page[tail + 4 + dv // 32:tail + 8].any()
        e = page[tail + 4:tail + 4 + dv // 32].view(torch.int8).to(torch.int32)
        hi = page[layout.hi(r):layout.hi(r) + 2 * dv].view(torch.int16).to(torch.int32)
        lo = page[layout.lo(r):layout.lo(r) + dv].to(torch.int32)
        m = ((hi << 8) | lo).reshape(-1, 32).double()
        assert torch.equal((m * torch.pow(2.0, e.double()).unsqueeze(-1)).float().reshape(-1), again[0, r, :dv])
    assert not stored[1, layout.tail(5) + 4:layout.tail(5) + 8].any()
    read = fmt.decode_pages(stored, dv, hi_only=True)
    expected = stored.clone()
    for r in range(16):
        hi = stored[:, layout.hi(r):layout.hi(r) + 2 * dv].view(torch.int16)
        # The lowest high word needs a low byte of one to stay in range.
        expected[:, layout.lo(r):layout.lo(r) + dv] = (hi == -32768).byte()
    assert torch.equal(read, fmt.decode_pages(expected, dv))


@pytest.mark.parametrize("dv", WIDTHS)
@pytest.mark.parametrize("exponent", [0, 105])
def test_high_only_negative_endpoint_stays_in_the_encoders_range(dv, exponent):
    """Dropping the low byte can create -2**23, which overflows fp32 at exponent 105."""
    limit = (1 << 23) - 1
    page = torch.zeros(1, 16, dv + 1)
    page[..., :-1] = -limit * 2.0**exponent
    page[..., -1] = 1
    stored = fmt.encode_pages(page)
    assert torch.equal(fmt.decode_pages(stored, dv), page)
    assert torch.equal(fmt.decode_pages(stored, dv, hi_only=True), page)
