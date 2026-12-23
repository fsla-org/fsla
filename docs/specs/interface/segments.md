---
id: interface/segments
spec: Segmentation is the layer's: a segment policy bounds a step's tokens and write heads, the plan takes whole windows, and the op runs one segment unaware of it.
applies-to:
  - "fsla/segmentation.py"
  - "fsla/layer.py"
  - "csrc/fsla/src/common/plan/segments.h"
---
## What

<a id="decode-unsegmented"></a>A single token with live state takes decode and bypasses prefill selection.
<a id="op-unaware"></a>The public prefill op processes one segment without knowledge of the layer's loop.
<a id="plan-once"></a>For prefill, the layer calls `execution(context)` once before any input projection.
Capture runs the Python selector once. CUDA Graph replays use the captured geometry.

`ExecutionContext` contains immutable metadata about the batch, logical tokens per sequence, hidden width,
write heads, read terms, logical and aligned level widths, maskable levels, input layout, dtypes, value widths
(logical, op and stored), device capability, continuation and requested output. `output` is `full` for a public
forward or `projected` for the endpoint before the output projection. `stateful` records a supplied live state.
Choose a library `ExecutionStrategy`. Invalid bounds fail before any caller state changes.

| Strategy | Traversal | Output |
| --- | --- | --- |
| `Unsegmented()` | One producer and op | Project the whole prompt once |
| `HeadFirst(max_heads, max_tokens=None)` | Finish one block's token ranges before moving to the next block | Assemble attention vectors for the whole prompt, then project once |
| `TokenFirst(max_tokens, max_heads=None)` | Finish one token range across every block before advancing | Project each completed range with the whole output map. A single block feeds the projection directly |

A projected call always returns attention vectors without applying the output map. A stateless multi-range
call keeps temporary state for one block in head-first order or for all heads in token-first order. It returns
no continuation. A supplied state advances in place through views of its batch-major rows. A full-length
block needs no private state. A single-step choice may share the direct path. An explicit strategy is binding.

<a id="write-heads"></a>One block takes whole sequences or a range of one sequence's write heads.
`max_heads` limits the total number of write heads across active sequences. Every term of a read stays with
its write head. <a id="largest-segment"></a>`max_tokens` limits logical tokens per sequence. The native range
planner takes the largest whole number of windows under that limit whenever a split is required.
<a id="below-window"></a>A sequence within the limit needs no split. A required split below one window raises
`InfeasibleStrategy`. Every step prices and requests whole 64-token tiles. A partial tail contributes no
extra values or mass, and only the logical output slice is returned.

### Selectors and compatibility

<a id="default-policy"></a>`default_execution` keeps the head-first order with 65,536 tokens per step.
<a id="policy"></a>`max_tokens(n)` is both a selector and the existing `SegmentPolicy(max_tokens=n)`.
<a id="handles"></a>`segments=` accepts that policy, a legacy handle receiving `fsla.segmentation.SegmentContext`
and returning a policy or `None`, or explicit `None` for one unsegmented call. `execution=` and `segments=`
are mutually exclusive. The layer adapts either form of `max_memory` to its complete working memory model.
Calling the helper directly with an old context retains the earlier step-only calculation.

### Working storage

<a id="memory-handle"></a>`strategy.working_memory_bytes(context)` models the peak simultaneously live
internal tensor storage for fused inference. A budget that previously covered only a step's operands
and workspace may now be refused. Parameters and public inputs and outputs, including an in-place
continuation, are excluded. A projected call's assembled vectors are public output. A full call counts
them as working storage. Track retained state and allocator peaks separately.

The producer phase includes aligned routing, scales, values, mask backing allocations, density, counts
and any input conversion to contiguous BF16. A tied mask shares storage. The op adds the planning
workspace, prepared products, FP32 numerator and mass, and any intermediate op output. The output map
accounts for physical backing storage of clipped views, contiguous copies, casts and the projected
temporary copied into each output slice. The peak includes any live private state and assembly buffers.
An opaque external GEMM workspace, profiler buffers, allocator rounding, process memory, training and
the FP64 reference are outside the model. A fitting estimate cannot guarantee physical allocation.

<a id="fill-bound"></a>`max_memory(limit_bytes)` first tries the whole call. The fill bound is the
carry's CTA count per writer (`CarryCall::blocks_per_writer` in `csrc/fsla/src/common/plan/prefill_arms.h`)
against the device's SM count, capped at the total writers. Among filling blocks, prefer the widest
full-length block, then the longest legal split range. If none fit, repeat for smaller blocks.
At equal split length, prefer more heads and then head-first order. The selector considers both orders
for split ranges. Whole spans are assessed independently because splitting can introduce a large
state allocation. This is a deterministic [structural heuristic](../../rules/kernels/no-fuzzy-threshold.md).
A refusal reports the budget, smallest supported peak and its limiting phase.

## Why

Blake (2026-11-26): "the prefill op is not aware segmentation, it still computes everything for its kernel in its one
launch function from its input. segmnetation is a layer concern"; "i think its reasonable to support a segmentationpolicy
primtive that has like max_tokens, max_heads, null meaning no limit"; "i was thinking we could just call it once and it
yields the whole exceution plan"; "so the user doesnt need to be aware of our window sematncis"; "we are just saying heads
is write heads, and all read heads must live for any write head? we wont split inside a write head"; "why wouldnt it?
thats also part of the memory usage"; "will refuse if there is no form of segmentation that exists that can serve it".

Blake (2026-11-26), on a maximum below one window: "oh that makes sence, sure we can not allow such a case".

Blake (2026-12-21): "batch and heads first, while each block still has enough heads to fill the GPU; tokens only once a single
sequence's heads alone don't fit".
