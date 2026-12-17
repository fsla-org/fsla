---
id: kernels/carry/blackwell
spec: One Blackwell CTA owns a box for the call, publishes one immutable window image and uses tcgen05 for fold and register MMA for readout.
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
| 0–3, 13–15 | Seven independent readers list token batches, fetch routing and term scales, contract against the image and reduce from registers to joint planes. |
| 4–7 | Two writer pairs enumerate disjoint destinations and supply token indices and gathered values. |
| 8–11 | Load persistent state only with an entry, store only with an exit, publish its BF16 image and fetch and expand fold operands. |
| 12 | One issuing thread orders fold steps by destination and commits completion. |

The four fold producers stage disjoint 16-row fragments of a common TMEM operand. One issuer orders all
updates to the same state rows. Readout streams the BF16 image from shared memory and keeps a full
16-row result across the channel share in registers. The [schedule](../../../guides/blackwell/carry.md)
gives the fragments, register lifetimes and memory map.

### Window boundaries

For window w the image holds the state after window w−1, or the entry state for the first window (zero on a fresh call). Publication waits
for the previous fold to finish and for the last read MMA to release the previous image. The whole image becomes
visible before the first readout step or state mutation of w. Fold and readout then proceed independently.

Supply may run ahead across windows. A fold producer must be able to return to publication without
waiting for space or input from a later window. Empty streams signal their end explicitly. The image is reusable
after the fold completion and all seven readout releases. State exit waits for the final fold. All
outstanding consumers finish before the CTA releases its storage.

Across [segment boundaries](../../interface/segments.md#plan-once) only the page-format state persists. A CTA
addresses the supplied head-block view from its own base. The next invocation may choose a different box,
tile order or ring capacity. It decodes the same stored level order and does not depend on a prior CTA index.
No slot, barrier generation or image survives a launch. Whole-window cuts preserve pair membership. The
additional state-store rounding at each cut belongs in the segmented comparison.

### Batches and lifetimes

Each writer pair lists up to four adjacent tiles in one aligned 64-row destination. A header
publishes their individual counts, shared destination and reserved value and index slots.
Both warps participate even with empty lists. A producer can fetch routing and the precomputed writer
factor once the indices are visible. The issuer also waits for gathered values and the staged A
fragment. A slot stays reserved until the last use by every M block. Each A stage has its own release.
Readers own independent (tile, term) jobs and private lists. With fewer jobs than readers,
split each job into disjoint ranges of mask words. Each reader releases the image after its last use.

### Tensor steps

Both sides use single-CTA BF16 tensor steps with FP32 accumulators, K = 16 and N equal to the internal channel share
plus eight. The factor is rounded to BF16, then multiplied by exact digit bytes in packed BF16 pairs. The same
rounded coefficients feed all value and mass columns. Write scales belong to the factors. Each reader applies the prepared term
product to its fp32 partials before adding to the joint output for that token and write head.
Neither the box nor the state is replicated across terms.

| Side | M | K | B in shared memory | FP32 destination |
| --- | --- | --- | --- | --- |
| Fold | Leaves | Writers | Gathered values and a shared tile of ones | Persistent state in TMEM |
| Readout | Token and term pairs | Leaves | Immutable BF16 image, mass beside channels | Warp registers |

For fold use M = 64 through 64 leaves and disable updates to unrelated state rows. Use M = 128 per complete 128-leaf
slab of a larger tile with a common writer list. All steps into the same destination retain its shape and address.
Readout contracts up to 16 (token, term) pairs per warp, in K16 steps over the tile. The accumulator
starts at zero for each stripe. The warp adds its live rows once after the last K step. Unused K positions
contribute zero on both sides. All active entries inside a listed tile execute densely.

A single fold issuer waits for the shared operand and the gathered values. The stage becomes reusable
after the last tensor access to that operand. The writer payload becomes reusable after the last slab.
Readout progresses independently after publication. An exhausted stream cannot block another.

### Irreducible work

Each cell has one write head and 64 channels. Unless marked, it has one term per read and starts with fresh state.
The depth-four cells read a carried state. The four-term cell shares one fold across terms.
The labels below give the routing, aligned widths, token count T and seed. A byte count charges each array once in
each required direction. These are logical HBM payloads before cache effects and repeated CTA visits.

| Cell | Carry bytes | Write / read term leaves per token | Fold FLOPs | Read FLOPs | FP32 plane scalars |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alternating k4, 256 × 256, 65536, 6276 | 106,168,320 | 1024 / 1024 | 8,724,152,320 | 8,724,152,320 | 4,259,840 |
| Alternating k2, 16 × 16 × 16 × 16, 2048, 41239, carried | 27,287,552 | 1024 / 1024 | 272,629,760 | 272,629,760 | 133,120 |
| Alternating k4, 256 × 256, 65536, 53743, four terms | 207,618,048 | 1024 / 1024 per term | 8,724,152,320 | 34,896,609,280 | 4,259,840 |
| Dense, 256 × 256, 65536, 36208 | 106,168,320 | 65536 / 65536 | 558,345,748,480 | 558,345,748,480 | 4,259,840 |
| Alternating k4, 16 × 16, 1024, 59245 | 522,240 | 64 / 64 | 8,519,680 | 8,519,680 | 66,560 |
| Alternating k4, 16 × 16 × 16, 256, 18771 | 945,152 | 256 / 1024 | 8,519,680 | 34,078,720 | 16,640 |
| Alternating k4, 16 × 16 × 16, 65536, 18771 | 33,062,912 | 256 / 1024 | 2,181,038,080 | 8,724,152,320 | 4,259,840 |
| Alternating k4, 16 × 128 × 32, 65536, 18771 | 62,128,128 | 2048 / 2048 | 17,448,304,640 | 17,448,304,640 | 4,259,840 |
| Alternating k2, 16 × 16 × 16 × 16, 65536, 41239, carried | 60,555,264 | 1024 / 1024 | 8,724,152,320 | 8,724,152,320 | 4,259,840 |

- Each token reads G + 1 sets of digits, G + 1 fp32 factors and 64 BF16 values and writes 65 joint fp32
  outputs. Charge `T × ((G + 1)(ΣB + 4) + 128 + 260)` plus one pass over N/16 state pages of 3,200 bytes
  per bound direction. Fresh with exit takes one pass, carried with exit two, stateless none.
  Preparing scale products is outside the isolated carry launch.
  The planning launch accounts for the masks separately. Repeated reduction traffic and workspace reads depend on
  the selected tiling.
- Multiply the declared support widths on each side, taking k for sparse levels and the whole width for dense. Each resulting
  leaf contributes 65 multiply-adds per token, two FLOPs each. These are the contraction sizes at declared support.
  Quantized zeros can reduce useful work. The read column includes the entry-state contraction. For a known zero
  entry, its first min(W,T) rows contribute zero, including the entire read term when T fits one window.
- Per token, all terms reduce their listed leaves into 65 FP32 outputs. Fold reduces writers into 65 FP32 fields per leaf.
  Only one mass column is semantically needed. The other seven, physical M and K padding and repeated global adds
  are execution costs. No particular number of atomic instructions is mandated by the recurrence.

## Why

Blake (2026-12-17): "Migrate to precomputed scales and a joint plane, including the affected callers and specs".

Blake (2026-12-15) requested the smaller CTA. "Ok let's try the 12 warp CTA, but first work backwards from the ideal SASS and figure out how we actually use those extra registers to pipeline supply and readout and get the instruction count down"

Blake (2026-12-15) chose the two engines. "Major simplification: fold always goes through tcgen05, readout always uses registers"

Blake (2026-12-15): "per head for simplicity, knowing we may be able to optimize later".

Blake (2026-12-13): "on Blackwell we should decouple warps from mmas. They were only coupled on hopper due to registers."

Blake (2026-12-13): "Wrt readout, we might still want the state image, since it allows us to run readout and fold at the same time, without worrying about fold writing while we read"

Blake (2026-12-13): "I'm fine with smaller execution tile, the original way things were supposed to work is execution tile is executed densely inside itself, even if it's smaller than the mmas granularity."

Blake (2026-12-13): "One warp is fine"

Blake (2026-12-14): "Approve shared handoffs for fold and packed readout banks"
