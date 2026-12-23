---
id: interface/segments
spec: Segmentation is the layer's: a segment policy bounds a step's tokens and write heads, the plan takes whole windows, and the op runs one segment unaware of it.
applies-to:
  - "fsla/segmentation.py"
  - "fsla/layer.py"
  - "csrc/fsla/src/common/plan/segments.h"
---
## What

<a id="decode-unsegmented"></a>Decode takes no segmentation. <a id="op-unaware"></a>The prefill op runs one segment and derives everything for it in its launch function. The
layer is handed a <a id="policy"></a>SEGMENT POLICY (`fsla.SegmentPolicy(max_tokens, max_heads)`, `None` on an axis no limit; `fsla.max_tokens(n)`),
<a id="handles"></a>a SEGMENT HANDLE (a function of `fsla.segmentation.SegmentContext` returning a policy, `fsla.max_memory(bytes)` one), or
`None`, one op call; the default is `SegmentPolicy(max_tokens=65_536)`. <a id="plan-once"></a>The plan is made once by `segment_plan` over the
call's descriptor, which reads the card's window:

- <a id="largest-segment"></a>the plan takes the largest whole number of windows under the token maximum, so a caller never needs the window; a
  boundary on the global window grid moves no pair, so a segmented call is the whole call;
- <a id="write-heads"></a>`max_heads` counts write heads and keeps all G terms of each head together; a head block is whole sequences or a range of one
  sequence's write heads;
- the layer's loop: for each head block, for each token range, project only that block's heads over that stretch, run
  `prefill`, write the output's block; stateless blocks carry a fresh state, stateful ones run on a view of the caller's
  plane, updated in place;
- <a id="below-window"></a>the token maximum bounds logical tokens. A split requires at least one window.
  A shorter sequence stays in one token step. Every step, including the last, follows the same operand format.
  The layer asks the producer for whole 64-token tiles and keeps only the logical output range. A 40-token
  step occupies 64 token positions even when the window holds thousands. The extra positions contribute
  neither values nor mass to the continuation.
- <a id="memory-handle"></a>`max_memory` bounds the workspace at its worst case and the step's projected inputs including the
  prepared scale products. Each candidate step uses the physical token count for its routing rows, scales,
  mask words, values, products and workspace. The plan keeps the logical length in `SegmentContext.length`.
  The policy cuts HEADS FIRST, then
  tokens, refusing, naming the bytes, where no segmentation serves it. A head block is independent, nothing passes between
  blocks; a token boundary stores the whole state and reads it back and adds a launch. In order: (1) the whole call, where its
  one step fits; (2) head blocks of the whole length -- whole sequences a block, else a range of one sequence's write heads --
  the largest block that fits and still fills the card; (3) where even the smallest block that fills the card does not fit the
  whole length, that block, in token steps of the most whole windows that fit. (4) If that block cannot fit a
  single window or the entire shorter sequence, take the largest smaller head block that fits that step.
- <a id="fill-bound"></a>THE FILL BOUND: a head block fills the card when the carry's grid, `write heads x blocks_per_writer`
  CTAs (`CarryCall::blocks_per_writer` in `csrc/fsla/src/common/plan/prefill_arms.h`, the carry's launch grid), is at least the
  card's SM count, one CTA an SM. `blocks_per_writer` is a function of the call's aligned widths (the sum of their log2, the
  state's leaf bits) and the value width (the arm's share and its slices), both in `SegmentContext`; the SM count is the device
  fact the planner reads from the device with the window. A block holds at least `ceil(SMs / blocks_per_writer)` write heads. A
  rule from the call's structure and the card's facts, no measured threshold
  ([no fuzzy threshold](../../rules/kernels/no-fuzzy-threshold.md)). Where all the call's write heads do not reach it, nothing
  is cut by heads. A cut's last block holds the rest, as the last token step does;
- <a id="default-policy"></a>THE DEFAULT, `SegmentPolicy(max_tokens=65_536)`, is unchanged: a token maximum is the caller's bound on a
  step's tokens, which no head block can serve, and a policy states maxima without the card's bytes, so the choice among cuts is
  the memory handle's; where a policy states both maxima, both hold.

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
