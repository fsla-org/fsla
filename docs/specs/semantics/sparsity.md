---
id: semantics/sparsity
spec: A skip is an exact zero the routing activation produced, never a threshold, an epsilon floor or a straight-through operator.
applies-to:
  - "fsla/routing/**"
  - "csrc/fsla/src/**"
---
## What

The fused producer uses one support definition for inference and training. A sparse solve
sets a bit for a logical digit exactly when its logit exceeds the final threshold. An exact
tie is inactive. This comparison precedes normalization, squaring, gains and storage rounding.
Softmax has implicit dense support. Token and digit padding are inactive. The native solve
uses its computed threshold. Near a boundary, compare its classification separately to FP64.

An inactive sparse activation has a zero Jacobian row. A positive activation can round to
zero in both saved planes and still have a nonzero derivative. The [residual](../precision/lo-plane.md)
refines its magnitude. The support bit determines membership. Sparsemax counts every active
digit when subtracting the mean gradient, even when its reconstructed magnitude is zero.

Storage rounding transports the incoming gradient unchanged to the weighted floating
level. The activation derivative still applies. The derivative of a product with respect
to one factor uses all the other factors, including when the differentiated factor itself
is zero. The fused pullback can omit inactive destinations because the activation and gain
derivatives there are zero. A custom [forward mask](../interface/masks.md) only certifies
stored zeros at cleared bits. It grants no such permission for arbitrary floating inputs.

## Why

Blake (approved 2026-12-01): "Sparsity is the activation's exact zeros, nothing else."
