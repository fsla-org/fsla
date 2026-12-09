# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE ONE ORACLE TEST: the arm a kernel's `kernel_oracle` declares beside it (bazel/oracle.bzl) is handed to this test by
its target, and the arm's pair runs it (`fsla_devtools.compare.pair.check`): the cell's call prepared once, the kernel and
its fp64 reference run once each and every slot compared under its rule, or the refusal its arm expects matched, or its
owed failure expected."""
from __future__ import annotations

import pytest
import torch
from fsla_devtools.compare.pair import Arm, check

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda required")


def test_the_subject_is_the_reference():
    check(Arm.from_env())
