---
id: interface/continuation
spec: Each level of the stack carries exactly the recurrences it introduced: the op the state, the layer a LayerContinuation.
applies-to:
  - "fsla/layer.py"
  - "fsla/ops/prefill.py"
---
## What

`FSLA.forward` returns `(y, LayerContinuation)`. An absent continuation or a container whose state is `None`
requests a stateless call. A supplied state advances in place. A bare state or tuple is refused.

## Why

Blake (2026-08-28): the layer returns `(y, LayerContinuation)`, a named, extensible container holding the op's state.
