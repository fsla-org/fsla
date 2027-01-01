---
id: interface/execution
spec: The layer selects one execution strategy per prefill and splits only at whole windows.
applies-to:
  - "fsla/execution/*.py"
  - "fsla/layer.py"
  - "csrc/fsla/src/common/plan/step_memory.h"
---
## What

<a id="decode-unsegmented"></a>A single token with live state takes decode and bypasses prefill selection.
<a id="op-unaware"></a>The public prefill op processes one segment without knowledge of the layer's loop.
<a id="plan-once"></a>For prefill, the layer calls `execution(context)` once before any input projection.
Capture runs the Python selector once. CUDA Graph replays use the captured geometry.

`ExecutionContext` contains immutable metadata about the batch, logical tokens per sequence, hidden width,
write heads, read terms, enabled gain columns, logical and aligned level widths, maskable levels,
input strides and base address modulo 16, value widths
(logical, op and stored), device capability, continuation and requested output. `output` is `full` for a public
forward or `projected` for the endpoint before the output projection. `stateful` records a supplied live state.
The selector returns one immutable `ExecutionStrategy`. For inference it returns a
`ForwardStrategy`, either `HeadFirst` or `TokenFirst`. For a call with `context.training` set
it returns `TrainingStrategy(forward, backward, scan, *, max_heads=None, max_tokens=None, memory_budget_bytes=None)`.
Both traversals take the class `HeadFirst` or `TokenFirst`. The first scan is `ReadFirst` or
`WriteFirst`. A single pair of limits fixes the writer blocks and token ranges for the whole
training call. All three choices are binding.
Execution and working memory estimation use the same calculation for the step count, tokens per step,
sequences per block and heads per block. Only the measurement harness records the realized traversal.
Planning enforces the physical step limits before the first projection, including for an explicit strategy.
The native size probe and the launches share the producer index limits, token row bounds and carry grid
geometry. The largest block and span bound these limits for every remainder. An oversized candidate
is skipped during search. An explicit oversized choice or exhausted search raises `InfeasibleStrategy`
and leaves this layer's continuation unchanged. The caller may choose different bounds and try again.
Backend and import failures propagate with their own types. See [continuation](continuation.md) for
failures after execution starts.

| Strategy | Traversal | Output |
| --- | --- | --- |
| `HeadFirst(max_heads=None, max_tokens=None)` | Finish one block's token ranges before moving to the next block | Assemble attention vectors for the whole prompt, then project once |
| `TokenFirst(max_tokens, max_heads=None)` | Finish one token range across every block before advancing | Project each completed range with the whole output map. A single block feeds the projection directly |

A projected call always returns attention vectors without applying the output map. A stateless multi-range
call keeps temporary state for one block in head-first order or for all heads in token-first order. It returns
no continuation. A supplied state advances in place through views of its batch-major rows. A full-length
block needs no private state. A single-step choice may share the direct path. An explicit strategy is binding.

<a id="write-heads"></a>One block takes whole sequences or a range of one sequence's write heads.
`max_heads` limits the total number of write heads across active sequences. Every term of a read stays with
its write head. <a id="largest-segment"></a>`max_tokens` limits logical tokens per sequence. The Python range
calculation takes the largest whole number of windows under that limit whenever a split is required.
<a id="below-window"></a>A sequence within the limit needs no split. A required split below one window raises
`InfeasibleStrategy`. Every step prices and requests whole 64-token tiles. A partial tail contributes no
extra values or mass. Readout writes only logical tokens directly into the layer's attention vectors.
For a full token-first call these span the current range. For a head-first call or projected endpoint
they span the whole prompt. Each block owns a disjoint view of its sequences, tokens and write heads.
Standalone prefill still returns a packed tensor at the physical length supplied by the caller.

### Selectors

<a id="default-policy"></a>The fused inference default minimizes working bytes with lower bounds from the
carry and intra grids. A CPU call keeps the whole prompt. A custom selector owns its
choice, including any preference for timing or traversal order. The library does no trial runs.

| Selector | Objective | Tie order |
| --- | --- | --- |
| `minimize_working_memory(min_tokens=1, min_heads=1, order=None)` | Minimum modeled peak subject to regular block bounds | Longer logical span, more concurrent writers, then head-first |
| `maximize_tokens_within_budget(memory_budget_bytes, min_tokens=1, min_heads=1, order=None)` | Longest logical token range within the budget | More writers, then head-first |

Pass all bounds except the byte budget by keyword. Use `order=HeadFirst` or `order=TokenFirst` to fix the
forward traversal. Training optimizes the backward traversal and scan independently. Minimums apply to regular steps. A short prompt or batch uses its full extent when smaller than
the minimum. A final remainder may be smaller. Round minimums up to a legal head block and whole windows.
Both selectors raise `InfeasibleStrategy` when no supported configuration meets the constraints.

<a id="handles"></a>For inference in one call use `execution=lambda _: fsla.HeadFirst()`. For a fixed token ceiling use
`execution=lambda _: fsla.HeadFirst(max_tokens=65_536)`. An explicit ceiling stays binding.

```python
execution = fsla.minimize_working_memory(min_tokens=65_536, min_heads=2)
execution = fsla.maximize_tokens_within_budget(512 * 2**20, order=fsla.TokenFirst)
```

### Working storage

<a id="memory-handle"></a>`fsla.working_memory_bytes(context, strategy)` models the maximum live tensor
storage allocated by a fused inference call, **including its returned tensor**. Both selectors and
`largest_fitting_tokens` use this definition. Existing byte budgets must cover the result as well.
Pre-existing parameters, caller inputs and supplied continuation storage are excluded. An input copy
or private continuation created by this call counts for as long as it remains live. Count each backing
allocation once, including when several views share it.

| Boundary | Live vector and output storage |
| --- | --- |
| Full head-first, or either order with one range | Attention holds full vectors. Projection holds those vectors plus the BF16 result after block temporaries are released. Take the larger peak. |
| Full token-first with multiple ranges | The full BF16 result remains live throughout. Each range projects its vectors into the corresponding slice. |
| Projected, either order | Whole-prompt vectors are the result. There is no separate output map or hidden-width result. |

The producer phase includes aligned routing, scales, values, mask backing allocations, density, counts
and the largest simultaneous hidden input copy. A compatible BF16 slice keeps the prompt's batch
pitch across token ranges. When blocks contain one sequence each, an unused batch stride can
leave a later block misaligned even if the first starts aligned. The estimate includes that block's
copy. Whole-window token offsets preserve alignment. A tied mask shares storage. The op adds the planning
workspace, prepared products, FP32 numerator and mass. A direct step allocates vectors after production. An assembled destination exists before production,
including the projected endpoint's whole-prompt destination when token-first splits a single writer block.
Split token-first holds private state across all writers when stateless. Head-first needs just one block's
private state. A full span needs none. Native per-step scratch remains separate from this call budget.
An opaque external GEMM workspace, profiler buffers, allocator rounding, process memory, training and
the FP64 reference are outside the model. A fitting estimate cannot guarantee physical allocation.

### Training storage

A [training call](../kernels/prefill-backward.md) passes the selector the requested projection
edges and their FP32 accumulation and return sizes. The three bounds in
`fsla/execution/memory.py::training_bytes` price forward and each scan order at minimum scratch.
The selected peak is the larger of the forward and chosen backward bounds after scratch planning.
Both traversals assemble the full vector result before output projection. The estimate
counts immutable saves across all blocks and ranges, including joint sums, residuals, maxima,
gains, per-range density and shared masks.

For each legal strategy price both orders of the independent scans. The first pass retains
its FP32 destinations for all active writers. With U physical writer-token rows, G read
terms, P aligned digits summed over levels and C padded channels, ascending first retains
4 U G P bytes. Descending first retains 4 U (P+C) bytes. The second pass frees each range
after its complementary gradients, intra contributions and producer pullback complete.
Only one scan direction is live at a time. Count s24 replay pages during ascent and the signed
FP32 boundary during descent. For each visit count seeds, temporary vector cotangents and
projection scratch through their actual last consumers. Account separately for a partial
tail, which the descending scan visits first.

Head-first backward completes both scans for one writer block at a time. A requested
hidden gradient accumulates across all blocks into one full FP32 tensor and then converts
to BF16. With split token-first backward, the opening scan retains its partials across
all writers. Each scan keeps one boundary per block. On the closing scan all head blocks
contribute to one FP32 hidden-gradient range. Copy it directly into its final BF16 slice
and release it before the next range. The BF16 result is live throughout this scan.
All parameter gradients accumulate across the whole call in FP32. Account for the
final parameter conversions separately. A single range needs no external scan boundary.

For example, use this choice to keep forward state for one writer block and finish
the input gradient one range at a time in descending order.

```python
strategy = fsla.TrainingStrategy(
    forward=fsla.HeadFirst, backward=fsla.TokenFirst, scan=fsla.ReadFirst,
    max_heads=2, max_tokens=65_536,
)
```

For each legal geometry the selectors combine two forward costs with four backward
costs. Compare simultaneous peaks using the larger of forward and backward. For
equal peaks and geometry prefer head-first forward, head-first backward and then
read-first. Freeze that choice before production. Apply the ordinary
strategy objective to those peaks. Search legal window cuts explicitly for training since
the location and size of the tail can change the larger overlap. Include returned gradients
and output storage. During full output projection backward, reserve one additional result-sized
BF16 tensor for a packed incoming gradient. A batch slice can require this copy when linear
backward flattens the batch and token dimensions. Release it before pricing the attention pullback.
Existing caller tensors and gradients, optimizer state and allocator overhead are separate.

Each candidate uses the same host-only backward workspace queries as the binders,
including the final writer block and token remainder. Count the entire backing allocation
of aligned scratch. Charge the packed cotangent at readout even if the incoming strides turn
out to permit direct use. On the first segmented visit release it before the scan.
On the second visit or a single range, include the packed BF16 cotangent and one FP32
reciprocal per writer-token row from readout through intra. During either scan count
the corresponding planner and numerical workspace together. Release d_num after the
last scan on this visit. Intra retains d_den, both gradient families and its workspace. During the projection pullback charge its workspace and hidden input preparation,
after releasing the seeds. The hidden gradient uses the FP32 destination of the chosen traversal.
Take the largest simultaneous live set over these phases.

### Workspace allowances

The layer selects logical ranges, writer blocks and scan order. Each op owns its physical
schedule, scratch layout, allocation and lifetime. Fixed workspace, including the forward
carry plan, has a single legal size. The layer never hands an op a shared allocation.

1. Price candidate geometry using only the minimum legal scratch for each op. Include
   every simultaneous allocation and its alignment overhead. Preserve the regular
   parallelism constraints and selector tie order.
2. Set the whole-call budget to the user's bound for the longest-fitting selector, or
   to the minimum achievable peak for the minimum-memory selector. Both return that
   bound in the training strategy. A custom strategy with no bound gets the minimum
   for its chosen geometry and order. Reject an insufficient bound before production.
3. Freeze choices for the selected traversal. At each visit subtract the bytes of
   all other live allocations from the budget. Different ranges of the same length can
   have different allowances as pending gradients accumulate or are released. For a
   given range, repeated writer shapes use the tightest allowance across those blocks. The
   planner and numerical scan share one allowance. Reserve the scan minimum, let the
   planner choose, then offer the remainder to the scan. Disjoint phases can each
   use the full headroom available while they run.
4. Store only the chosen sizes and alignments with the execution plan. Each pullback
   gets fresh private scratch from the op binders. Captured replays preserve allocation
   addresses and stream dependencies. The modeled peak counts chosen backing bytes,
   even when an op leaves part of its allowance unused.

The [backward workspace queries](../kernels/prefill-backward.md#workspace-and-destinations)
use host metadata. Neither search nor binding consults free GPU memory. Extra scratch
cannot change the layer's traversal, logical operands, numerical contract or outputs.

### Geometry and search

<a id="fill-bound"></a>`heads_for_full_grid(context)` takes the number of writers required to reach one
carry CTA per SM, using the native step's CTA count per writer. Round up to a legal head block and cap
at the available writers. `minimum_efficient_tokens(context)` uses that block and the compiled intra
pair width. Each CTA covers two read blocks per writer. Round up to enough whole windows to reach one
intra CTA per SM and cap at the prompt length. These are grid coverage targets. Short requests may
underfill the card and launch or state handoff costs can favor different cut sizes.

```python
def choose(context):
    return fsla.minimize_working_memory(
        min_heads=fsla.heads_for_full_grid(context),
        min_tokens=fsla.minimum_efficient_tokens(context),
    )(context)
```

`largest_fitting_tokens(context, memory_budget_bytes, order=HeadFirst, max_heads=4)` returns the largest
legal logical span for the specified order and head bound, or `None` when no span fits. Order is required
and the head bound defaults to all writers. Test the whole prompt separately since a split introduces
temporary state. The regular step bounds every shorter tail. Increasing the span beyond the batch
pitch requires packing at that span and all larger spans. Working bytes and index requirements
are therefore nondecreasing across split spans for each block and order. The projection phase may
keep the peak constant across many spans. The minimum selector prices the first legal split and full
span for each block, then uses the resulting exact byte minimum as the budget for the longest-fitting
search. Ties use realized regular geometry after rounding. Both searches share native probe results
within one selection. Neither uses trial launches or free-memory observations.

## Why

The two policies solve different constrained problems. Choosing the longest range need not minimize
state or maximize throughput. The selector receives all call metadata so users can rank feasible choices
themselves. Each op call owns only the block and range presented to it. Python computes the ranges once
per chosen traversal and native code supplies device facts and workspace requirements.
