# Source and licensing

FSLA is a standalone implementation distributed under the [Apache License 2.0](../../LICENSE).
Its CUDA kernels, routing producers, planner and numerical validation tools are original
work of the FSLA project.

[NOTICE](../../NOTICE) records the package's origins in a fork of
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention) and includes
the upstream MIT notice. The [flash-linear-attention integration](https://github.com/fsla-org/flash-linear-attention/tree/fsla)
imports this package.

## CUTLASS and CuTe

The repository includes NVIDIA's unmodified CUTLASS and CuTe headers from
[release v3.5.1](https://github.com/NVIDIA/cutlass/tree/v3.5.1/include) under the
[BSD 3-Clause License](../../csrc/third_party/cutlass/LICENSE.txt).
The [pin](../../csrc/third_party/cutlass/PIN.json) identifies the upstream commit
and records a digest of the headers and license.

To verify the vendored files, the build calls `vendored_pin` in
`tools/build_record.py`. The installed wheel records the tag, commit and digest
in `fsla_cu13/_build_config.py`.
