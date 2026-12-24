---
id: kernels/entmax
spec: The fused producer solves sparse routing on CUDA. CPU and FP64 use sorted row solves.
applies-to:
  - "fsla/routing/composition.py"
  - "fsla/ops/produce.py"
  - "tests/oracle/entmax.py"
---
## What

<a id="one-forward"></a>CUDA inference projects and solves each row in the fused producer.
A sparse activation selects entmax at alpha 1.5 or sparsemax at alpha 2. Tied terms read
the write side's factors. The fused producer packs the prefill masks with its outputs.

The torch composition computes the closed form by sorting each row. Its analytic derivative
subtracts the weighted mean of the incoming gradient on the support. CPU and FP64 tests compare
values, exact support where specified and derivatives with the separately pinned third-party
implementation in `tests/oracle/entmax.py`.

<a id="backward-unbuilt"></a>The fused CUDA producer refuses a gradient-bearing call.

## Why

Blake (approved 2026-12-01): "Hand-written CUDA, one row per warp."
