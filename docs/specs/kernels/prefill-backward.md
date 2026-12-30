---
id: kernels/prefill-backward
spec: A stateless causal prefill differentiates one joint normalized read per writer across all internal segments.
applies-to:
  - "fsla/execution/training.py"
  - "fsla/ops/backward.py"
  - "csrc/fsla/src/*_backward/**"
  - "hardware/kernels/*_backward/**"
  - "tests/oracle/backward_reference.py"
  - "tests/oracle/stored_vjp.py"
  - "measure/backward.py"
---
## What

The training surface is a BF16 CUDA layer call without caller state. It uses the additive
recurrence with first derivatives only. The [descriptor contract](../interface/descriptors.md)
withholds training until the six entries below serve the call. The library continues to support
inference independently. Direct packed operations, live continuation, decode and higher
derivatives are outside this contract.

For fixed shapes and requested gradients the three training measurements use CUDA graph
replay. Warm up the public call before capturing forward with saves, a pullback on retained
saves, or the complete forward and pullback. The selector runs at capture. Replay uses the
same tensor addresses and segment geometry. Initialize each private boundary and gradient
destination on every call. Only a retained pullback reuses the previous forward's saves.
A missing descriptor prevents setup before capture. A newly served context must reproduce
eager outputs and gradients with changed input data and cotangents on repeated replays.

### Floating boundary

`fsla/execution/training.py::TrainingPrefill` owns all writer blocks and all logical token ranges
in one autograd node. Its tensor inputs in order are hidden states, packed route weights, optional
route bias, gain bias and value weights. Its output is a BF16 vector per logical token and writer.
The full endpoint applies an ordinary differentiable linear projection after the node, with the
existing zero-padded weight. The projected endpoint returns the vectors. The continuation is empty.

Unrequested gradients return None. A requested zero derivative is a zero tensor. Compute input
gradients through frozen projections. Accumulate in FP32 across all ranges, casting once per input
at the boundary. A projection-only gradient needs vectors but no inner saves. Never retain a mutable
state as a past snapshot. Keep tensors in save_for_backward so PyTorch can check versions and
replay a retained graph. Each reverse execution allocates fresh private states and destinations.

### Internal operations

`fsla/ops/prefill_backward.py::prefill_backward` accepts a saved attention segment, logical
vector cotangents and a host scan order. It returns read, write and value gradients. The
layer calls this operation for a whole block and drives its same seed, scan and completion
functions across cuts for a split block. The first traversal retains one family of results
until the complementary traversal consumes it. No numerical entry receives the scan order.

`fsla/ops/produce_prefill_backward.py::produce_prefill_backward` takes completed gradients
and saved solves. Standalone calls allocate requested FP32 destinations. The segmented
layer supplies views of its own accumulators and adds a local hidden gradient across writers.
These operations accept fused saves whose support comes from the original solve.

### Numerical entries

For one block let B be its sequence count, H its write heads, G its read terms, T its physical
length, C the padded value width and N the product of **aligned** level widths. Use the existing
[operand layouts](../interface/bundle.md) and physical widths. Every native binder returns one
zero-argument launch callable. All launches use the caller stream. A plan or numerical workspace
belongs to the entry using it and lasts through its final consumer.

| Entry | Inputs and destinations | Ownership |
| --- | --- | --- |
| `carry_backward_plan` | Masks, writer densities, scan consumer and geometry | Publish a fresh plan for one scan |
| `readout_backward` | Saved joint numerator and denominator, BF16 vector cotangent, epsilon | Overwrite shared FP32 seeds |
| `carry_backward_read` | Weighted factors, structural masks, density, values, seeds, optional replay pages | Add earlier-window read gradients and advance replay pages |
| `carry_backward_write` | Same operands, optional signed exit adjoint | Add later-window write and value gradients and return entry adjoint in place |
| `intra_backward` | Same forward operands and seeds | Add causal pairs in the same window, including the diagonal once |
| `produce_prefill_backward` | Hidden states, parameters, saved solves and completed gradients | Combine tied uses and add requested projection derivatives |

The [Python bindings](../../../fsla/ops/backward.py) and the native schemas in
`csrc/fsla/fsla_api.cpp` specify argument order. Read terms flatten as wG+g. Digit and scale lists
contain one contiguous plane per level in declaration order. Gradient lists match the U8 shapes
with FP32 elements. The planner and both numerical paths take the logical digit widths
separately so a dense destination also excludes aligned padding. A tied read has a separate destination. Use token-packed structural masks and
the same slot numbers as carry. Joint planes and seeds are FP32 [B,H,T,C] and [B,H,T].
Values, vector cotangents and value gradients are [B,T,H,C]. The signed adjoint is contiguous
FP32 [B,H,N,C+1] in the replay state's leaf order. Its last channel is mass. It is never serialized
through the forward state encoding.

A binder may be measured with synthetic upstream operands. A single-entry descriptor withholds
only its own missing kernel. The composed call resolves both full backward descriptors and the
forward descriptors for every distinct geometry, including tails, before starting production.
A registered schema does not provide a numerical implementation.

### Planner binding

Both native carry entries launch the planner directly before their dependent numerical work.
For read gradients the planner schedules writer deposits and read contractions. For write
gradients it schedules read deposits and writer contractions, including value reductions.
Both runs may share projection and range primitives. Reprice geometry and scratch per consumer.
The host queries bytes for the consumer, descriptor and maskable levels, then supplies a
contiguous byte workspace. The planner initializes all bytes the scan will read. A workspace
can be recycled after its scan completes. The standalone planner test binds one consumer at
a time. Scan timings include planning. An isolated planner timing excludes the scan.

Preserve each window snapshot inside its persistent scan. Reduce leaf contributions to digit
destinations locally. A bounded final reduction can follow if needed. Keep normalization and
within-window contributions independent. The producer combines tied uses, gains and activation
derivatives before its projection reductions.

### Ordering and arithmetic

1. Visit the selected forward ranges in order, retaining the high bytes, residuals, scales, gains,
   ungained maxima, masks, density, raw values and joint sums. Reuse each writer's private continuation
   across ranges. Discard it at the end of the forward. Share tied mask tensors. Omit all training
   saves in inference.
2. For a token and writer use m = den + epsilon, y = num/m before narrowing, and
   b = [dy/m, −dot(dy,y)/m]. Add epsilon once. All terms share b. Zero cotangents on physical
   token and channel padding. A single range shares its seeds between traversals. For multiple
   ranges regenerate them from immutable sums on each traversal.
3. For each writer block, perform the two scans in the [selected order](../interface/execution.md).
   The ascending scan traverses ranges in increasing order from empty replay state S.
   Let W be the product of the writer factors, R the sum of the read products, and u = [v,1].
   Each token in a window uses the entry snapshot S b for every read term. Then add the window's
   sum of W uᵀ to S. Reproduce forward s24 transitions at segment boundaries. Clear each read
   gradient once. Release replay pages after the last range.
4. The descending scan traverses the same ranges in reverse with terminal A zero. For each window use the exit
   snapshot A u for writes and the value channels of Aᵀ W once for values. Add the sum of R bᵀ
   to A after all snapshot reads. Include the signed mass contribution exactly once. For a
   single segment the two carry kernels can keep both boundaries internal. Clear write and value
   destinations once per segment.
5. Retain the first scan’s results until the second visit to each range. On that visit add intra contributions to all three destinations. For a causal pair (t,j) differentiate its
   score with dot(d_num[t],v[j]) + d_den[t]. Multiply by all the *other* level dot products for
   a differentiated level. Carry likewise contracts all other levels. Never divide by a factor
   or a dot product. No production buffer has both a sequence axis and a leaf axis.
6. Differentiate the weighted floating levels once the two sources have accumulated. Combine
   tied uses before one activation derivative. Accumulate parameter gradients over segments
   and batches and hidden gradients across writer blocks. Drop physical padding.

### Support and precision

Evaluate attention derivatives using dequantized high bytes and the actual forward replay snapshot.
Take the identity derivative through storage rounding, including BF16 output and internal page
round trips. Planning metadata, quantizer scales and mask bits receive no gradients. This is a
training approximation. Compare errors against the same stored operands and report deviations
from the unrounded FP64 recurrence separately.

Reconstruct an ungained row from the [residual contract](../precision/lo-plane.md). A use s of
a solve p has factor gₛ p at level zero and p at other levels. Compute each enabled gain derivative
as dot(daₛ,p) times −expm1(−gₛ) for its softplus logit. Sum gₛ daₛ before differentiating the
shared solve, with gₛ = 1 wherever no gain applies. Use the ordinary softmax derivative. For
entmax 1.5 the Jacobian weight is sqrt(p) on support. For sparsemax use one on support even when
both stored bytes are zero. Off support use zero. Multiply each weight by the incoming gradient
minus its weighted mean. A row with no weight returns zero. Test exact ties and distinguish
numerical classification near a threshold from the stored derivative.

A fused inactive digit has zero activation derivative. Apply the structural bit at the destination
even if a tile overfetches. A caller-supplied forward mask gives no such guarantee for arbitrary
floating-input derivatives. A zero stored digit may have a nonzero derivative.

## Why

One enclosing node preserves gradients across private mutations. Two scans avoid storing every
window's state. Retaining the first scan’s gradients allows each segment to finish both
sets of contributions before reducing tied uses. The [execution budget](../interface/execution.md)
charges that retained plane across the entire block.
