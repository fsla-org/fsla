---
id: interface/calls
spec: Each public operation validates one call and prepares its launch arguments before executing it.
applies-to:
  - "fsla/ops/prefill.py"
  - "fsla/ops/decode.py"
  - "fsla/ops/validation.py"
  - "fsla/ops/descriptor.py"
  - "fsla/ops/trace.py"
---
## What

The public operations accept ready operands. The layer selects the traversal. Each operation validates
its own inputs, checks gradient reachability and obtains a descriptor from the device and call metadata.
No host decision reads a device tensor value. The fused training path
[preflights all ranges](../kernels/prefill-backward.md) before entering its custom autograd node.
The direct operations do not participate in that graph.

A prefill processes one segment. Its state plane is absent for a stateless call. A supplied state
provides the same plane for reading and writing. The operation prepares workspace and scale products
once and applies the readout to the joint numerator and mass.

A decode step binds a single token to its state plane, scratch and descriptor. The layer requests a
dependent launch after its producer. Public decode accepts independent operands. A prepared measurement
binds the same launch data before timing. <a id="scratch"></a>Decode scratch is keyed weakly by the state
and indexed by descriptor. It contains only rebuildable temporary buffers.

Persistent storage requiring device initialization must be initialized before graph capture or remain private to the captured graph. A capture must never publish storage to an eager execution path whose correctness depends on an initialization that has not executed.

Prepare decode scratch before capture to reuse the joint rows and arrival counters. If a capture encounters a
new state or descriptor, it owns the scratch it allocates and records its zeroing. The next eager call allocates
and initializes its own scratch even if the graph has yet to replay.

## Why

Blake (approved 2026-12-01): "A call is one function: it refuses everything up front, then runs its steps in order, storing
nothing it can derive."
