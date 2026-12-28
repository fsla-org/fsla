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
input strides and base address modulo 16, dtypes, value widths
(logical, op and stored), device capability, continuation and requested output. `output` is `full` for a public
forward or `projected` for the endpoint before the output projection. `stateful` records a supplied live state.
The selector returns an immutable value of type `ExecutionStrategy = HeadFirst | TokenFirst`.
Prefill matches the returned class to choose the traversal. Both classes contain only their limits.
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
carry and intra grids. A CPU or FP64 reference call keeps the whole prompt. A custom selector owns its
choice, including any preference for timing or traversal order. The library does no trial runs.

| Selector | Objective | Tie order |
| --- | --- | --- |
| `minimize_working_memory(min_tokens=1, min_heads=1, order=None)` | Minimum modeled peak subject to regular block bounds | Whole span, more writers, head-first, then the smaller split span |
| `maximize_tokens_within_budget(memory_budget_bytes, min_tokens=1, min_heads=1, order=None)` | Longest logical token range within the budget | More writers, then head-first |

Pass all bounds except the byte budget by keyword. Use `order=HeadFirst` or `order=TokenFirst` to fix the
traversal. Minimums apply to regular steps. A short prompt or batch uses its full extent when smaller than
the minimum. A final remainder may be smaller. Round minimums up to a legal head block and whole windows.
Both selectors raise `InfeasibleStrategy` when no supported configuration meets the constraints.

<a id="handles"></a>For one call use `execution=lambda _: fsla.HeadFirst()`. For a fixed token ceiling use
`execution=lambda _: fsla.HeadFirst(max_tokens=65_536)`. An explicit ceiling stays binding.

```python
execution = fsla.minimize_working_memory(min_tokens=65_536, min_heads=2)
execution = fsla.maximize_tokens_within_budget(512 * 2**20, order=fsla.TokenFirst)
```

### Working storage

<a id="memory-handle"></a>`fsla.working_memory_bytes(context, strategy)` models the peak simultaneously live
internal tensor storage for fused inference. Parameters and public inputs and outputs, including an in-place
continuation, are excluded. A projected call's assembled vectors are public output. A full call counts
them as working storage. Track retained state and allocator peaks separately.

The producer phase includes aligned routing, scales, values, mask backing allocations, density, counts
and the largest simultaneous hidden input copy. A compatible BF16 slice keeps the prompt's batch
pitch across token ranges. When blocks contain one sequence each, an unused batch stride can
leave a later block misaligned even if the first starts aligned. The estimate includes that block's
copy. Whole-window token offsets preserve alignment. A tied mask shares storage. The op adds the planning
workspace, prepared products, FP32 numerator and mass. Count a full forward's logical BF16 vectors once,
from their allocation through projection. A single block can allocate them after the producer. Multiple
blocks or head-first ranges share a destination allocated before the first producer. A split token-first
projection writes BF16 results into the public output slice directly. For another output dtype, it holds
one BF16 intermediate and converts directly into that slice. The peak includes any live private state.
An opaque external GEMM workspace, profiler buffers, allocator rounding, process memory, training and
the FP64 reference are outside the model. A fitting estimate cannot guarantee physical allocation.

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
therefore grow monotonically across split spans, allowing binary search.

## Why

The two policies solve different constrained problems. Choosing the longest range need not minimize
state or maximize throughput. The selector receives all call metadata so users can rank feasible choices
themselves. Each op call owns only the block and range presented to it. Python computes the ranges once
per chosen traversal and native code supplies device facts and workspace requirements.
