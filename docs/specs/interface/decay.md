---
id: interface/decay
spec: Only the FP64 oracle models write-conditioned decay. Production uses unit retention.
applies-to:
  - "fsla/oracle/contract.py"
  - "fsla/oracle/naive.py"
---
## What

The optional `LeafMassDecay` in `fsla/oracle/contract.py` holds one floating dial matrix per
level, each shaped [write heads, logical width] with finite entries in [0, 1). The FP64
reference multiplies the dials selected by each leaf and raises one minus this product to
the leaf's share of the token's write. A leaf with zero write share keeps its state unchanged.

## Why

The reference supports research on write-conditioned retention. Inference always keeps the
entire previous state and adds the current write.
