---
id: kernels/carry-plan/blackwell
spec: The Blackwell planning launch balances reuse across a full state box, selects a dense tile for each side and partitions the supply rings once per call.
applies-to:
  - "fsla/ops/carry_plan.py"
  - "csrc/fsla/src/carry_plan/**"
  - "csrc/fsla/src/common/plan/carry_plan.h"
  - "csrc/fsla/src/common/plan/carry_layout.h"
  - "csrc/fsla/src/common/plan/prefill_arms.h"
guide: docs/guides/blackwell/carry.md
---
## What

The [planning launch](../planning-launch.md) and [carry](../carry/blackwell.md) share a launch calculation. The
[descriptor](../../interface/descriptors.md) selects the compiled envelope before launch. Only the device reads
density and mask data. All CTAs of the call consume the same geometry. The private record is in the existing workspace.

### Launch envelope

Let d be the true value width, s the number of slices and N the product of the aligned level widths. Through 32 channels
use share 32, otherwise share 64. Set s to the ceiling of d divided by the share. At these shares the box capacities
are 1,024 and 512 leaves respectively. The volume V is the lesser of capacity and N. Thus each write batch-head
needs s × N/V carry CTAs, independently of the box shape. The [window](../window.md) is common to the prefill arms.

Reserve a fixed record and aligned range-word regions. A sufficient bound in 32-bit words per write batch-head,
before alignment, is ceil(T/32) times the sum of aligned widths over present write and per-term masks. If only the union
of the read terms' presence bits is available when sizing, charge every term for each present read level.
Use checked arithmetic for the full allocation, launch dimensions and strides. The bound covers extent one and
does not rely on a density estimate.

### Segmented calls

The [layer](../../interface/execution.md#op-unaware) chooses head blocks and token cuts. Each op invocation plans
only the supplied block and stretch. A token cut uses the same W as the launch matcher. A head block retains
every term of each selected write head. The memory policy and workspace allocator share the worst-case layout
calculation, including record alignment, masks and a partial last word. Count projected inputs separately.
The layer can compute the bound before projecting any rows, even when later segments choose different tiles.
Per-CTA shared memory and TMEM do not contribute to the layer's global workspace.

### One cooperative launch

Each CTA has four warps and signals the dependent launch at entry. One warp in CTA zero selects geometry, with lanes evaluating
levels for the write and each read term. It publishes the record to the cooperative grid before range writers consume it. All CTAs,
including CTA zero, share the word work in disjoint ranges. Size the grid within cooperative residency. All CTAs
participate in the publication edge, including those with no word to write. The carry may prepare independent
storage early but waits for the planning grid before consuming the workspace.

A writer ORs the [mask](../../interface/masks.md) words for the digits in one aligned level range. For extent one
the original word already has that meaning. An absent mask imposes no restriction. Carry intersects the level
words within each term or write for the same token group, keeps only tokens inside the window, and lists each eligible token once
per tile and term or write. A zero bit proves absence. A one permits work. The planner never materializes a Cartesian table of lists.

### Selection

The geometry code owns legality, deterministic ties and plan encoding. One compile-time policy ranks growth,
scores tiles and divides spare capacity. The carry sees its results only. No policy parameter enters the public
descriptor. Runtime structure uses the generated uniform cases of the selected arm.

1. **Estimate visits.** For a masked level with [density byte](../../interface/density.md) b, set p = (b+1)/256.
   For an extent e start at q(1) = p and double by q(2e) = q(e)(2−q(e)). Use q = 1 for unmasked levels.
   For the write and each read term the predicted visits per token across the topology are the product over levels of
   (aligned width / extent) × q(extent). Sum visits over read terms after computing each term separately.
   This is an independence estimate. Only masks authorize skipping.
2. **Choose the box.** Seed a 16-digit batch line on the densest level of each side, sharing the line if the axes
   coincide. For a shared read order rank by mean hit probability over the read terms. Resolve ties by storage
   order, innermost first. Two distinct lines need 256 leaves, which fit whenever there are two levels.
   Until volume V is reached, consider each legal doubling. On each side estimate the drop in visits enabled
   by that extent. Weight writer visits by 2d and term visits by 4(d+1), counting the denominator once.
   Add both benefits. Only credit a reduction in visits the side's preferred tile actually uses. Take the
   largest benefit, breaking ties in storage order. Each extent divides its aligned width.
3. **Choose execution tiles.** Within the box each side starts with its batch line and grows by powers of two
   along its density order. Exhaust each level's extent before growing the next. Check all legal prefixes,
   including the initial line. At L leaves let F and R be the
   respective predicted visits. Minimize F × (2d + 2sL) for fold and R × (4(d+1) + 2sL) for readout. These
   compare bytes gathered or reduced plus BF16 operands generated across slices. This is a reuse heuristic.
   Prefer the smaller tile on equal scores. Use the same rule when estimating potential reuse in step 2.
4. **Divide storage.** Reserve controls, headers, index arrays, packets, publication offsets, the image,
   batch lists and fixed staging space. Include alignment padding and the tile of ones in
   `CarryLayout::fixed_bytes`. Budget one writer for a single fold tile and two otherwise.
   `partition` chooses the largest power of two up to `kMaxUnits` strips per header that fits
   `kHeaders` headers for every active writer. Each strip holds 16 token values across the channel share.
   The fold pools the strips. Each burst slot needs two strips and room for its factors and digits.
   `Sync::make` limits the slot count to the largest power of two up to `kBurstSlots` that fits both
   allocations, including any remaining bytes that `Staging::spare` makes available to the tile.
   Every admissible geometry must fit the arm's minimum layout.

Publish the extents of the cluster box, of a CTA's fold box and of its read box
([the three boxes](../carry/blackwell.md)), both tile shapes and traversals, range locations and ring configuration.
The box the selection grows is the cluster's: step 2 runs until the volume is V times the cluster's CTAs, a number
the host's launch gives the planner, each side's tile still scored within a CTA's volume V. A CTA's fold box is the
first V leaves of the cluster box in the fold side's order, and its read box the first V in the read side's. With one
CTA a cluster the three boxes are one and nothing is transferred. The carry's launch chooses the cluster, the largest
that runs in the unclustered launch's waves on the device, and gives the planner and its own launch the same one. Every offset is
relative to a declared allocation. The record fixes capacities for the call. Actual listed rows determine each
reservation. A long list continues through successive batches, including when every token qualifies.

### Irreducible work

The [timing cells](../carry/blackwell.md#irreducible-work) use opaque routing with masks on both sides.
For depth D and G terms the planner reads (G + 1)D density bytes. For T tokens, the write and each term present ceil(T/32) 32-bit words per
digit. The table gives that input footprint if every supplied mask is consumed once. An absent mask or an
aliased extent-one word needs no copy. No tensor contraction or floating-point reduction is required.

| Cell seed and shape where needed | Density bytes | Mask words on both sides | Mask bytes |
| --- | ---: | ---: | ---: |
| 6276 | 4 | 2,097,152 | 8,388,608 |
| 41239, T = 2048 | 8 | 8,192 | 32,768 |
| 53743 | 10 | 5,242,880 | 20,971,520 |
| 36208 | 4 | 2,097,152 | 8,388,608 |
| 59245 | 4 | 2,048 | 8,192 |
| 18771, T = 256 | 6 | 768 | 3,072 |
| 18771, 16 × 16 × 16, T = 65536 | 6 | 196,608 | 786,432 |
| 18771, 16 × 128 × 32, T = 65536 | 6 | 720,896 | 2,883,584 |
| 41239, T = 65536 | 8 | 262,144 | 1,048,576 |

For a materialized level of width B and selected extent e, the output is ceil(T/32) × B/e words per write or term.
Each word reduces e input words with e−1 binary ORs. The output volume, record size and alignment are costs
of the chosen layout. No per-leaf table is part of the required work.

## Why

Blake (2026-12-13): "So then you are still picking execution tile after box right. Its just you are picking box by balancing sides"

Blake (2026-12-13): "Ok as a starting heuristic as long as implement generically, we could evenet the kenrel accept different hueksrics as template params, that we can switch later"

Blake (2026-12-13): "I think we should drop the concept of python floors entirely, just keep the floors from the measured kernel execution, and the \"floors\" instead are just things we write into the spec / design as estimates. Not something in code. So no need for a shared planner."

Blake (2026-12-13), on four warps per planning CTA: "Starting with 4 is fine I suppose"
