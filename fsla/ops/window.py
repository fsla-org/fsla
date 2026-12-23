# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Window size selected by the native prefill matcher."""
from __future__ import annotations

import functools

from fsla.ops._ext import device_index, extension


@functools.cache
def _window_of(index: int) -> int:
    return int(extension().fsla_prefill_window(index))


def window_of() -> int:
    """The current device's window in tokens, selected by the prefill matcher."""
    return _window_of(device_index(None))
