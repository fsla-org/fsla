---
id: kernels/carry/blackwell
spec: One Blackwell CTA owns a box for the call, publishes one immutable window image and pipelines fold and readout through independent tensor memory operands.
applies-to:
  - "fsla/ops/carry.py"
  - "csrc/fsla/src/carry/blackwell/**"
guide: docs/guides/blackwell/carry.md
---
## What

The [carry contract](../carry.md) fixes the inter-window recurrence and state format. On `sm_100a` a CTA occupies one SM.
The [planner](../carry_plan/blackwell.md) assigns every leaf and channel to exactly one CTA. Across windows that CTA
retains FP32 state in tensor memory (TMEM). Its state volume at share 32 is at most 1,024 leaves, at share 64 at most
512. When a head needs two channel slices only slice zero owns mass and adds the denominator. Every slice uses the
caller's value stride. Only live channel groups move between the CTA and global values or output. State entry and exit
use the [stored width and level order](../../state/format.md#stored-width), including an in-place update.

### Roles

| CTA warps | Owned work |
| --- | --- |
| 0–1 | List disjoint writer tiles. Stage routing lines, write scales and gathered values once per batch. |
| 2 | List readers across the read heads of one write head. Stage their routing lines and preserve output addresses. |
| 3 | One issuing thread schedules ready tensor bursts and commits completion to the owning stages. |
| 4–7 | Load and store persistent state at call boundaries, publish its BF16 image and expand fold operands. |
| 8–11 | Expand reader operands in the order of the image's leaf runs. |
| 12–15 | Extract completed output banks, then add FP32 channels and mass to the shared output planes. |

The four aligned groups have separate register budgets. Only the issuing thread launches tensor operations. A producer
warp stages a 16 by 16 fragment by a collective TMEM store. Expansion, publication and extraction assign the same
quarter of the TMEM lanes to the same warp rank within their groups. The [schedule](../../../guides/blackwell/carry.md)
gives the fragments, register lifetimes and memory map.

### Window boundaries

For window w the image holds the state after window w−1, or the entry state for the first window. Publication waits
for the previous fold to finish and for the last reader MMA to release the previous image. The whole image becomes
visible before the first readout step or state mutation of w. Fold and readout then proceed independently.

Supply and expansion may run ahead across windows. A fold producer must be able to return to publication without
waiting for space or input from a later window. Empty streams signal their end explicitly. The image is reusable
after its last MMA, even if the result still occupies an output bank. State exit waits for the final fold. All
outstanding consumers finish before the CTA releases its storage.

Across [segment boundaries](../../interface/segments.md#plan-once) only the page-format state persists. A CTA
addresses the supplied head-block view from its own base. The next invocation may choose a different box,
tile order or ring capacity. It decodes the same stored level order and does not depend on a prior CTA index.
No slot, barrier generation or image survives a launch. Whole-window cuts preserve pair membership. The
additional state-store rounding at each cut belongs in the segmented comparison.

### Batches and lifetimes

Each supply stream has a single writer. Each logical batch keeps its own tile, consecutive 16-token units
in the circular payload, valid count and tensor operands. A header can publish up to four such batches
together within one window. They share readiness and release, with a separate row mask for each contraction.
A zero-length control record consumes no payload. A logical slot never joins different tiles or windows.

For fold assign consecutive tiles in one 64-row destination to the same writer where the box allows it.
Combine disjoint row stripes of that destination. For readout pack whole batches in order into the four
16-row stripes of a result bank. A batch keeps its own image rows and initializes only its own output rows.
An empty stripe produces no output. Publish only batches whose combined reservation fits the stream.

Fold routing and values signal readiness separately. A producer can expand before the value gather lands. The issuer
requires both the staged A fragment and B. A fold batch remains reserved until the last use of its values by every
M block and the last use of its metadata. Readers need no gathered values. Their indices survive until the final
address calculation. Reclaim only a completed prefix of the stream. The TMEM input rings and output banks have
independent completion and reuse edges.

### Tensor steps

Both sides use single-CTA BF16 tensor steps with FP32 accumulators, K = 16 and N equal to the internal channel share
plus eight. The factor is rounded to BF16, then multiplied by exact digit bytes in packed BF16 pairs. The same
rounded coefficients feed all value and mass columns. Write scales belong to the factors. Reader scales remain
deferred to [final readout](../intra.md#readout).

| Side | M | K | B in shared memory | D in TMEM |
| --- | --- | --- | --- | --- |
| Fold | Leaves | Writers | Gathered values and a shared tile of ones | Persistent state |
| Readout | Readers | Leaves | Immutable BF16 image, mass beside channels | One of two output banks |

For fold use M = 64 through 64 leaves and disable updates to unrelated state rows. Use M = 128 per complete 128-leaf
slab of a larger tile with a common writer list. All steps into the same destination retain its shape and address.
For readout fill up to 64 readers, accumulate all K runs into the same bank and drain once. Suppress padded output
rows. Unused K positions contribute zero on both sides. All active entries inside a listed tile execute densely.

Select a ready burst, alternating preference when both streams are ready. Maintain progress on partially accumulated
banks and preserve destination order. A release signals completion of all uses it covers. An exhausted stream cannot
block another. A bank remains reserved until its TMEM reads finish. The FP32 reductions can continue from registers.

### Irreducible work

Each cell has one write head and 64 channels. Unless marked, it has one reader and starts with fresh state.
The depth-four cells read a carried state. The four-reader cell shares one fold across readers.
The labels below give the routing, aligned widths, token count T and seed. A byte count charges each array once in
each required direction. These are logical HBM payloads before cache effects and repeated CTA visits.

| Cell | Carry bytes | Writer / reader leaves per token | Fold FLOPs | Read FLOPs | FP32 output scalars |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alternating k4, 256 × 256, 65536, 6276 | 119,275,520 | 1024 / 1024 | 8,724,152,320 | 8,724,152,320 | 4,259,840 |
| Alternating k2, 16 × 16 × 16 × 16, 2048, 41239, carried | 27,303,936 | 1024 / 1024 | 272,629,760 | 272,629,760 | 133,120 |
| Alternating k4, 256 × 256, 65536, 53743, four readers | 271,056,896 | 1024 / 1024 per reader | 8,724,152,320 | 34,896,609,280 | 17,039,360 |
| Dense, 256 × 256, 65536, 36208 | 119,275,520 | 65536 / 65536 | 558,345,748,480 | 558,345,748,480 | 4,259,840 |
| Alternating k4, 16 × 16, 1024, 59245 | 573,440 | 64 / 64 | 8,519,680 | 8,519,680 | 66,560 |
| Alternating k4, 16 × 16 × 16, 256, 18771 | 1,765,376 | 256 / 1024 | 8,519,680 | 34,078,720 | 16,640 |
| Alternating k4, 16 × 16 × 16, 65536, 18771 | 34,144,256 | 256 / 1024 | 2,181,038,080 | 8,724,152,320 | 4,259,840 |
| Alternating k4, 16 × 128 × 32, 65536, 18771 | 75,497,472 | 2048 / 2048 | 17,448,304,640 | 17,448,304,640 | 4,259,840 |
| Alternating k2, 16 × 16 × 16 × 16, 65536, 41239, carried | 61,079,552 | 1024 / 1024 | 8,724,152,320 | 8,724,152,320 | 4,259,840 |

- At depth D and widths B, each token has G + 1 sets of digit bytes for G readers, D writer scales, 64 BF16
  values and 65 FP32 outputs per reader. Charge T × ((G + 1) ΣB + 4D + 128 + 260G) plus two passes over
  N/16 state pages of 3,200 bytes for N leaves.
  The planning launch accounts for the masks separately. Repeated reduction traffic and workspace reads depend on
  the selected tiling.
- Multiply the declared support widths on each side, taking k for sparse levels and the whole width for dense. Each resulting
  leaf contributes 65 multiply-adds per token, two FLOPs each. These are the contraction sizes at declared support.
  Quantized zeros can reduce useful work. The read column includes the entry-state contraction. For a known zero
  entry, its first min(W,T) rows contribute zero, including the entire read term when T fits one window.
- Per token, each reader reduces its listed leaves into 65 FP32 outputs. Fold reduces writers into 65 FP32 fields per leaf.
  Only one mass column is semantically needed. The other seven, physical M and K padding and repeated global adds
  are execution costs. No particular number of atomic instructions is mandated by the recurrence.

## Why

Blake (2026-12-13): "on Blackwell we should decouple warps from mmas. They were only coupled on hopper due to registers."

Blake (2026-12-13): "Wrt readout, we might still want the state image, since it allows us to run readout and fold at the same time, without worrying about fold writing while we read"

Blake (2026-12-13): "I'm fine with smaller execution tile, the original way things were supposed to work is execution tile is executed densely inside itself, even if it's smaller than the mmas granularity."

Blake (2026-12-13): "One warp is fine"

Blake (2026-12-14): "Approve shared handoffs for fold and packed readout banks"
