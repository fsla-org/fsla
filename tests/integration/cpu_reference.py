# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Check a two-token, two-level read by hand with the core wheel."""

import torch

import fsla


def main() -> None:
    values = torch.tensor([2.0, 6.0]).reshape(1, 2, 1, 1)
    outer = torch.tensor([[1.0, 0.0], [1.0, 0.0]]).reshape(1, 2, 1, 2)
    inner = torch.eye(2).reshape(1, 2, 1, 2)
    eps = 1e-5
    output, state = fsla.naive_fsla(
        values,
        read_levels=(outer, torch.ones_like(inner)),
        write_levels=(outer, inner),
        topology=fsla.Topology(widths=(2, 2)),
        decay=None,
        eps=eps,
        output_final_state=True,
    )
    expected = torch.tensor([2 / (1 + eps), 8 / (2 + eps)], dtype=torch.float64)
    torch.testing.assert_close(output, expected.reshape(1, 2, 1, 1))
    rows = torch.tensor([[2, 1], [6, 1], [0, 0], [0, 0]], dtype=torch.float64)
    torch.testing.assert_close(state, rows.reshape(1, 1, 4, 2))
    print("CPU reference passed")


if __name__ == "__main__":
    main()
