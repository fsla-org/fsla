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
gradients through frozen projections. Accumulate parameters across ranges in FP32. Accumulate each
hidden row in FP32 across all writer blocks before casting it once. The backward traversal
determines whether a completed token range or the whole gradient is converted. A projection-only gradient needs vectors but no inner saves. Never retain a mutable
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
| `readout_backward` | Saved joint numerator and denominator, BF16 vector cotangent, epsilon | Overwrite FP32 d_num, d_den and the optional reciprocal r |
| `carry_backward_read` | Weighted factors, structural masks, density, values, seeds, optional replay pages | Add earlier-window read gradients and advance replay pages |
| `carry_backward_write` | Same operands, optional signed exit adjoint | Add later-window write and value gradients and return entry adjoint in place |
| `intra_backward` | Forward operands, padded BF16 dy, FP32 r and d_den | Add causal pairs in the same window, including the diagonal once |
| `produce_prefill_backward` | Hidden states, parameters, saved solves and completed gradients | Combine tied uses and add requested projection derivatives |

The [Python bindings](../../../fsla/ops/backward.py) and the native schemas in
`csrc/fsla/fsla_api.cpp` specify argument order. Read terms flatten as wG+g. Digit and scale lists
contain one contiguous plane per level in declaration order. Gradient lists match the U8 shapes
with FP32 elements. The planner and both numerical paths take the logical digit widths
separately so a dense destination also excludes aligned padding. A tied read has a separate destination. Use token-packed structural masks and
the same slot numbers as carry. Joint planes and seeds are FP32 [B,H,T,C] and [B,H,T].
Readout takes (num, den, dy, d_num, d_den, r, epsilon, scratch, descriptor).
The optional destination r is a disjoint contiguous FP32 [B,H,T] plane. Intra takes
(dy, r, d_den) immediately after values. Both carry scans take (d_num, d_den) there.
Values, vector cotangents and value gradients are [B,T,H,C]. The signed adjoint is contiguous
FP32 [B,H,N,C+1] in the replay state's leaf order. Its last channel is mass. It is never serialized
through the forward state encoding.

A binder may be measured with synthetic upstream operands. A single-entry descriptor withholds
only its own missing kernel. The composed call resolves both full backward descriptors and the
forward descriptors for every distinct geometry, including tails, before starting production.
A registered schema does not provide a numerical implementation.

### Workspace and destinations

Each entry owns a pure host query named after the entry with the suffix _bytes.
It takes the device index, validated descriptor words and only the relevant declaration
facts. Readout needs no extra geometry. The planner, carry and intra receive maskable
level bits in read then write order and logical widths. The planner also receives
the scan consumer. The producer receives logical widths, solve codes and gain slots.
Requested gradient bits are in its descriptor. Neither actual density nor device data
can be required for sizing. An unserved descriptor must refuse the query.

The final optional argument after the descriptor is an allowance in total backing
bytes. An omitted allowance or None asks for the minimum legal allocation. A supplied
allowance asks for the op's preferred plan within that bound. Zero is a real limit.
The minimum must satisfy the implementation's execution requirements for this geometry.
A fixed-size op returns the same plan for every sufficient allowance. The host refuses
a result below the minimum or above the allowance. Account for overlapping allocations
using the [layer policy](../interface/execution.md#workspace-allowances).

Return two integers in order, the payload size in bytes and its positive power-of-two
alignment. The descriptor, declaration facts and selected payload size must uniquely
determine the native schedule. The kernel validates the supplied view and derives that
schedule from its extent. A standalone binding without a layer plan uses the minimum. A served entry using no scratch returns zero bytes and alignment one.
For a nonempty payload the binder reserves size plus alignment minus one bytes,
then passes an aligned contiguous uint8 view of exactly the payload size. The base
allocation stays live through the call. A scan's plan and numerical scratch are
distinct simultaneous allocations. Validate extents, alignment and writable ranges
before dispatch. Each entry initializes all scratch that it reads, including on replay.

The producer accumulates directly into the layer's FP32 hidden-gradient slice.
Its rows are dense along the hidden and token axes. The batch stride may retain
the full prompt pitch, and batches must be disjoint. Writer blocks update shared
destinations in caller-stream order. Parameter slices keep their packed layout.
For an already contiguous, 16-byte-aligned cotangent covering the physical tile
and all channels, readout uses the supplied rows directly. Otherwise the layer
packs the current segment with zero token and channel padding.

### Readout backward

The Blackwell entry computes the normalization derivative at every supported depth, both
in isolation and in the composed pullback. It uses the same epsilon range as forward Readout
and requires no external workspace. Each row belongs to
one subgroup of 2, 4, 8, 16 or 32 lanes, the smallest that covers C at four channels per lane.
The 128-thread CTA processes consecutive tokens of one writer. Groups never share a row.
All lanes take part in the subgroup reduction, including lanes with a zero contribution.

The joint planes, packed cotangent and outputs are contiguous. Vector bases require 16-byte
alignment and scalar bases FP32 alignment. Outputs must be disjoint from one another and all
inputs. Ignore saved rows beyond the logical length. A logical row with zero mass still gives
d_num = dy / epsilon. The reciprocal plane uses exactly the same FP32 inverse as both seeds.

The [warp program](../../guides/blackwell/readout.md) reconstructs the FP32 quotient from immutable
sums and uses the forward reciprocal. With finite FP32 intermediates and nonnegative mass, let
u = 2^-24, q = 2^-149, m = den + epsilon, and gamma(n) = n u / (1 − n u). The FP64 comparison
charges at most four u for the rounded reciprocal even at the largest finite mass, two for epsilon
and the addition, and rounding of the products. Use gamma(6) times |r| for the reciprocal.
Use gamma(9) times |d_num| plus q/2 on nonzero
cotangents. For d_den charge both reciprocal uses, the quotient and dot products, two local additions,
up to five shuffle additions and the final multiplication. Use gamma(24) times sum(|dy num|) / m².
Allow q (1 + (sum |dy| + 2 C) / m) for underflow in the reconstructed quotient, products, tree
and result. An identically zero product magnitude requires exact zero. These bounds apply to
individual seeds before either scan. They do not bound overflow or the composed gradient.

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

1. Visit the selected forward ranges in order, retaining the U8 digits, scales, gains,
   ungained maxima, masks, density, raw values and joint sums. Reuse each writer's private continuation
   across ranges. Discard it at the end of the forward. Share tied mask tensors. Omit all training
   saves in inference.
2. For a token and writer use m = den + epsilon, y = num/m before narrowing, and
   b = [dy/m, −dot(dy,y)/m]. Add epsilon once. All terms share b. Zero cotangents on physical
   token and channel padding. In the same pass publish the exact FP32 reciprocal r = 1/m
   used by readout for both seeds when intra follows. Store zero on token padding only.
   A logical zero-mass row has reciprocal 1/epsilon. A single range shares its seeds
   between traversals. For multiple ranges regenerate them from immutable sums on each
   traversal. Omit r on the first visit. Keep the original padded dy, r and the same
   d_den through intra on the completing visit only. Retain none across visits.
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
   score with r[t] × dot(dy[t],v[j]) + d_den[t]. Apply the reciprocal after the dot product.
   For the value gradient, sum the scores across read terms, multiply by r[t], then contract
   against dy. Multiply by all the *other* level dot products for
   a differentiated level. Carry likewise contracts all other levels. Never divide by a factor
   or a dot product. No production buffer has both a sequence axis and a leaf axis.
6. Differentiate the weighted floating levels once the two sources have accumulated. Combine
   tied uses before one activation derivative. Accumulate parameter gradients over segments
   and batches and hidden gradients across writer blocks. Drop physical padding.

### Support and precision

Evaluate attention derivatives using dequantized U8 digits and the actual forward replay snapshot.
Take the identity derivative through storage rounding, including BF16 output and internal page
round trips. Planning metadata, quantizer scales and mask bits receive no gradients. This is a
training approximation. Compare errors against the same stored operands and report deviations
from the unrounded FP64 recurrence separately.

Each backward kernel is compared against its FP64 reference evaluated at the actual stored
input operands. Its derived per-slot tolerance accounts for every internal rounding operation,
including coefficient expansion, state accumulation, snapshot publication, tensor contractions,
reductions and output conversion. The reference retains FP64 arithmetic throughout. Quantization
at an upstream storage boundary is evaluated separately at that boundary.

Decode the ungained row p from the [stored U8 operands](../precision/producer-backward.md).
A use s has factor gₛ p at level zero and p at other levels. Compute each enabled gain derivative
as dot(daₛ,p) times −expm1(−gₛ) for its softplus logit. Sum gₛ daₛ before differentiating the
shared solve, with gₛ = 1 wherever no gain applies. For softmax the Jacobian weight is the stored
digit divided by the sum of the stored digits. For entmax 1.5 use sqrt(p) on the solver's
support. For sparsemax use one on the solver's support, including where the stored digit is
zero. Off support use zero. Multiply each weight by the incoming gradient
minus its weighted mean. A row with no weight returns zero. Test exact ties and distinguish
numerical classification near a threshold from the stored derivative.

A fused inactive digit has zero activation derivative. Apply the structural bit at the destination
even if a tile overfetches. A caller-supplied forward mask gives no such guarantee for arbitrary
floating-input derivatives. A zero stored digit may have a nonzero derivative.

The producer writes one BF16 logit cotangent per projected column. The bias reduction
uses the FP32 cotangent before that write. Both projection pullbacks use a single BF16
conversion of the FP32 value cotangent and accumulate into FP32. When both can reuse a
packed value panel, the producer may materialize it once in its own scratch. The minimum
uses one 64-token panel for activation and no split partials. An allowance can fund
balanced larger panels, shared value packing, and independent route and value splits.
Panels reuse the same scratch in launch-stream order after the bias and weight finishes.

## Why

One enclosing node preserves gradients across private mutations. Two scans avoid storing every
window's state. Retaining the first scan’s gradients allows each segment to finish both
sets of contributions before reducing tied uses. The [execution budget](../interface/execution.md)
charges that retained plane across the entire block.
