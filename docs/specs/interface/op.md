---
id: interface/op
spec: The op is `prefill(routes, values, masks, density, *, state)` and `decode_step(routes, values, state)`, each returning `(y, state)`.
applies-to:
  - "fsla/ops/prefill.py"
  - "fsla/ops/decode.py"
  - "fsla/__init__.py"
---
## What

```python
prefill(routes: RouteFactors, values: Tensor, masks: Masks, density: Tensor, *, state=None) -> (y, state)
decode_step(routes: RouteFactors, values: Tensor, state) -> (y, state)
```

`routes` is the bundle ([bundle](bundle.md)); `values` the `[B, T, H_w, d_v]` bf16 projection as `v_proj` writes it;
`masks` and `density` the prefill's own inputs ([masks](masks.md), [density](density.md)); decode takes neither.
<a id="bf16-output"></a>Both calls return bf16 `y` of shape `[B, T, H_w, d_v]`, with T = 1 for decode.
The finish weights each term's numerator and mass by its scale product, sums all G contributions in fp32
and normalizes once per write head ([recurrence](../semantics/recurrence.md)). The bundle fixes the number of read terms G.
All terms of a head share one normalization.

A call carries ALL ITS INPUTS and nothing else -- the rows, the values, the masks, the density and the state. Each call builds its own descriptor and workspace internally
([descriptors](descriptors.md)); <a id="state-argument"></a>the state is its own argument, in and out. The caller supplies no internal plan,
hardware configuration or performance statistics.

Direct `decode_step` calls take `d_v` in multiples of eight from 8 through 128. The caller supplies the same
width for the values and state. The layer arranges any padding in the projection weights so its producer
writes that width directly.

`decode_step` reads and updates the state in place. A warm eager call reuses the descriptor and scratch
for its shape, allocates the output and dispatches the kernel. CUDA graph replay reuses the captured
buffers and launches without re-entering the Python operation. A step serves `B H_w` write heads from 1 to 536870911 (`2^29 - 1`),
with term count `G` in {1, 2, 4, 8, 16}. The descriptor's `batch_heads` counts these write heads. Scratch holds
one joint row and one arrival count per write head. A step whose addressing passes 32 bits is refused by name
at the entry.

All operands of a call share one device. Independent calls can use different devices within a process.
Each entry admits its operand device and uses that device's current stream. Callers order successive
uses of a mutable state. Prefill and decode protect private storage through the last queued use.

Direct calls supply ready operands. Values and scales are contiguous with effective 16-byte aligned
bases. A present mask also requires contiguous storage and a 16-byte aligned base. Density must be
contiguous. The ops pass these tensors to the kernels as supplied and reject incompatible layouts.
The routing digit planes have their own [bundle alignment](bundle.md#contiguous-rows).

The prefill is the single autograd boundary, and a refusal rather than a branch: a call carrying a gradient anywhere in
its operands is refused by name (`BackwardNotImplemented`) before anything else, and the prefill's autograd node raises
it too. A call outside the contract is refused by name when it is made: the device, the widths or `d_v`. The fp64
oracle is not reachable by dispatch.

## Why

Blake (2026-12-15): "Joint only" and "Yes, one vector per write head".

Blake (2026-11-23): "have each internal call handle its descriptor stuff and not be exposed to the user, and have the
public contract carry all inputs, workpsace is something we build inside just to pass around".
