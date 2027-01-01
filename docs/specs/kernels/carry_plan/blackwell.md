---
id: kernels/carry-plan/blackwell
spec: The Blackwell planning launch balances reuse across a full state box, selects a dense tile for each side and assigns storage separately for each writer.
applies-to:
  - "fsla/ops/carry_plan.py"
  - "csrc/fsla/src/carry_plan/**"
  - "csrc/fsla/src/common/carry/geometry.cuh"
  - "csrc/fsla/src/common/carry/ranges.cuh"
  - "csrc/fsla/src/common/plan/carry_plan.h"
  - "csrc/fsla/src/common/plan/carry_layout.h"
  - "csrc/fsla/src/common/plan/prefill_arms.h"
guide: docs/guides/blackwell/carry.md
---
## What

The [planning launch](../planning-launch.md) and [carry](../carry/blackwell.md) share a launch calculation. The
[descriptor](../../interface/descriptors.md) selects the compiled envelope before launch. Only the device reads
density and mask data. A writer is a sequence and a write head of this step. Its index is
`b * H_w + h`. It has one geometry across all its read terms, windows and channel slices.
All writers share the physical cluster size and compiled arm. Density affects cost estimates only.

### Launch envelope

Let d be the true value width and N the product of aligned level widths. The share S is 32 for d below 64 and 64 otherwise.
One CTA owns V = min(N, 32768/S) leaves and one of ceil(d/S) slices. Each head has N/V boxes. The [window](../window.md) is common to the prefill arms.

Reserve a 128-byte record per writer followed by aligned range-word regions. A sufficient bound in 32-bit words per write batch-head,
before alignment, is ceil(T/32) times the sum of aligned widths over present write and per-term masks. If only the union
of the read terms' presence bits is available when sizing, charge every term for each present read level.
Use checked arithmetic for the full allocation, launch dimensions and strides. The bound covers extent one and
does not rely on a density estimate.

Grid X enumerates enclosing boxes within write batch-heads in fold traversal order,
with the group rank varying fastest. Grid Y enumerates slices. The standalone planner and integrated carry
both require the numerical grid to fit, including calls with no masks. The host checks
physical cluster sizes 16, 8, 4 and 2 in descending order, restricted to divisors of
the boxes per writer. For a grid of B blocks and M SMs, the local wave count is
ceil(B/M). A width C with R resident clusters on the compiled numerical arm
requires ceil(B/(R × C)) waves. Choose the largest width with positive residency
whose wave count is at most 1.25 times the local count, including equality. Use
one when no candidate qualifies or all mask planes are absent. Both prepared and
integrated calls derive the same launch envelope. Only the device selects the
logical subgroup from the available powers of two.
All slices of a box use the same tile geometry. The final slice predicates missing channels at the
global edges. The physical fold fragment spans min(2S, fold tile volume) leaves. Larger logical
tiles use consecutive fragments of the same list.

### Segmented calls

The [layer](../../interface/execution.md#op-unaware) chooses head blocks and token cuts. Each op invocation plans
only the supplied block and stretch. A token cut uses the same W as the launch matcher. A head block retains
every term of each selected write head. The memory policy and workspace allocator share the worst-case layout
calculation, including record alignment, masks and a partial last word. Count projected inputs separately.
The layer can compute the bound before projecting any rows, even when later segments choose different tiles.
Per-CTA shared memory and TMEM do not contribute to the layer's global workspace.

### One cooperative launch

Each CTA has four warps and signals the dependent launch at entry. Warp zero of each CTA
selects writers in grid strides. It uses each writer's own density matrix and the common
topology and launch envelope. All CTAs publish together before reducing masks.
Size the grid within cooperative residency. All CTAs
participate in the publication edge, including those with no word to write. The carry may prepare independent
storage early but waits for the planning grid before consuming the workspace.

Each range ORs the [mask](../../interface/masks.md) words for the digits in one aligned level range. For extent one
the original word already has that meaning. An absent mask imposes no restriction. Carry intersects the level
words within each term or write for the same token group, keeps only tokens inside the window, and lists each eligible token once
per tile and term or write. A zero bit proves absence. A one permits work. The planner never materializes a Cartesian table of lists.

### Selection

The geometry code owns legality, deterministic ties and plan encoding. One compile-time policy ranks growth,
scores tiles and divides spare capacity. The carry sees its results only. No policy parameter enters the public
descriptor. Runtime structure uses the generated uniform cases of the selected arm.

For D levels and value width d, the fixed price per token visit is
W = 2d + 16D for a write and Q = 4(d+1) + 16D for a read term.
The write gathers BF16 values. The read reduces FP32 values and one denominator.
Both fetch at least one aligned 16-byte line of digits per level, including
levels without a mask. The line charge estimates reuse and does not predict
physical traffic after sharing or caching.

1. **Estimate visits.** For a masked level with [density byte](../../interface/density.md) b, set p = (b+1)/256.
   For an extent e start at q(1) = p and double by q(2e) = q(e)(2−q(e)). Use q = 1 for unmasked levels.
   For the write and each read term the predicted visits per token across the topology are the product over levels of
   (aligned width / extent) × q(extent). Sum visits over read terms after computing each term separately.
   This is an independence estimate. Only masks authorize skipping.
2. **Choose the box.** Seed a 16-digit batch line on the densest level of each side, sharing the line if the axes
   coincide. For a shared read order rank by mean hit probability over the read terms. Resolve ties by storage
   order, innermost first. Two distinct lines need 256 leaves, which fit whenever there are two levels.
   Until volume V is reached, consider each legal doubling. On each side estimate the drop in visits enabled
   by that extent. Weight the drop in writer visits by W and the drop in term visits by Q.
   Add both benefits. Only credit a reduction in visits the side's preferred tile actually uses. Take the
   largest benefit. For equal benefits prefer the smallest growth bucket, then the innermost
   level in storage order. A level's bucket is floor(log₂(e) / K) for its **current** extent e.
   The compile-time policy sets K = 4. Extents 1 through 8 share bucket zero, 16 through 128
   share bucket one, and 256 is in bucket two. A full level cannot grow. Each extent divides
   its aligned width. With equal densities of one and two 256-digit levels, a 512-leaf box
   grows to 32 × 16 in innermost-first order. A 1,024-leaf box grows to 64 × 16.
3. **Choose execution tiles.** Within the box each side starts with its batch line and grows by powers of two
   along its density order. Exhaust each level's extent before growing the next. Check all legal prefixes,
   including the initial line. At L leaves let F and R be the
   respective predicted visits. Minimize F × (W + 2L) for fold and R × (Q + 2L) for readout.
   The 2L term prices the expanded BF16 coefficients separately from the digit lines.
   Prefer the smaller tile on equal scores. Use the same rule when estimating potential reuse in step 2.
4. **Compare partitions.** Price the local choice against disjoint fold and read
   prefixes of the full topology. Let C be the group size, at most the physical
   cluster size. Require F × R = C × V for the two tile volumes, with F from
   16 through 128 and R from 16 through 256. Each side's private box keeps
   its whole tile and a prefix of the opposite tile reduced by C. Compare
   both placements using the same scores per leaf from step 3. The fixed prices
   already include the digit lines. Charge the
   distributed choice the remote fraction of 2(S+8) bytes per leaf per window,
   normalized by the window length. Prefer local on ties, then smaller
   groups and smaller fold tiles. Distributed groups require full boxes.
5. **Divide storage.** Keep boxes and tiles fixed. With fragment width Nf and B = 128/S,
   use B full banks and compute the interval count ceil(V/(B × Nf)).
   Use two fold groups for fewer than four intervals, four otherwise. Assign
   intervals round-robin over those groups. Distribute read stripes across four producer
   streams. Two teams each consume two streams and keep a private accumulator.
   Project max(8,Nf × B/4) fold digits for 16 rows per rank. An explicit two-rank
   bank projects twice that span for eight rows. Split at max(8, span/2).
   Fold uses the retired image for raw digits. Both physical teams have two
   operand ports regardless of stream count. Independently fit the widest legal
   read band with at least two digit landings per team. The two phases overlay
   their temporary storage. See the
   [implementation guide](../../../guides/blackwell/carry.md).

The records start at the workspace base in writer order. Each contains four 16-bit fold extents at
byte 0 and four 16-bit read extents at byte 8 for the two boxes. The fold and read traversals at 16
and 28 each contain four 16-bit tile extents and four byte indices. The logical group size is at 40.
The twelve unsigned words at byte 48 give box, fold and read volumes, fragment width, active fold
groups, fold split width, read band, banks per fold interval, bytes per panel, fold and read raw
pitches and the exclusive end byte. Ignore unused levels and padding.

Place each supplied plane in argument order after the records. Each writer reserves
`ceil(T/32) × aligned_width` words in that plane. Compress only the rows within its reservation,
to `aligned_width / extent` words each. The next writer always starts at the full reservation
boundary. An extent of one reads the source mask directly. Unused workspace words are never inputs.

### Irreducible work

The [timing cells](../carry/blackwell.md#irreducible-work) use opaque routing with masks on both sides.
For depth D and G terms the planner reads (G + 1)D density bytes per writer. For T tokens, the write and each term present ceil(T/32) 32-bit words per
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
