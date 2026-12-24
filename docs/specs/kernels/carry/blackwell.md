---
id: kernels/carry/blackwell
spec: A Blackwell CTA folds each window's writers into its own leaves and channel slice, keeping the FP32 state in tensor memory across windows.
applies-to:
  - "fsla/ops/carry.py"
  - "csrc/fsla/src/carry/blackwell/**"
guide: docs/guides/blackwell/carry.md
---
## What

The fold adds each writer's weighted value and mass to the state defined by the [carry contract](../carry.md).
On `sm_100a` one CTA occupies an SM and owns the same leaves and channel slice for the entire call. It accumulates
in FP32 in tensor memory (TMEM). All read terms share this one fold.

The [planner](../carry_plan/blackwell.md) partitions a cluster box into CTA fold boxes in fold order and
into read boxes in read order. For a single CTA all three boxes coincide. A fold box holds at most 1,024 leaves
at a channel share of 32 or 512 leaves at a share of 64. Each slice addresses values with the caller's stride.
Only slice zero loads and stores the leaf's mass.

### Roles

| CTA warps | Role | Work and constraint |
| --- | --- | --- |
| 0 and 6 | Listers | Scan disjoint groups of execution tiles. Each builds token lists at the pace of its own masks. |
| 1, 2, 4 and 5 | Copiers | Gather values, factors and routing digits. Each waits for reuse of its own slots. |
| 3 | Spare | Participates in CTA setup and teardown. |
| 7 | Issuer | One elected lane issues tensor updates in burst order. |
| 8–15 | Expanders | Two warps per TMEM lane quarter enter the state and form coefficients. The first warp of each pair writes the exit state. |

The [roles](../../../rules/kernels/roles.md) share one order for the updates. A burst contains writers for
one execution tile. The copiers and expanders can prepare different bursts concurrently. The issuer waits
for the expanders responsible for the destination rows of each burst. The
[schedule](../../../guides/blackwell/carry.md) gives the memory map and synchronization details.

### Window boundaries

Entry decodes the supplied state or starts from zero. The first tensor update waits for all state rows to be
initialized. Each window adds to the preceding window's result in place. A tile with no writers keeps its state.
After the last update completes, the CTA encodes the result if the caller supplied an exit buffer. Entry and
exit can use the same buffer.

Across [segment boundaries](../../interface/execution.md#plan-once) only the page-format state persists.
Each launch maps its own fold order to the [stored width and level order](../../state/format.md#stored-width).
A whole-window cut preserves pair membership. The segmented comparison includes the extra rounding at the cut.

### Batches and lifetimes

Each active lister publishes batches of token indices and burst descriptions. Its last batch marks the end of
the window even when empty. The copiers, expanders and issuer visit those batches in lister order.
The lister can reuse a batch once all of them have finished reading it.

A copier owns the entire gather for a burst. The participating expanders wait for the copies and for permission
to overwrite the coefficient rows. Each fills its rows in every slab the tile spans. The issuer releases the
burst's storage after the final tensor access across all those slabs.

### Tensor steps

Each single-CTA BF16 tensor step adds up to 16 writers to a 128-row slab of FP32 state. The issuer disables
rows outside the tile. A larger tile uses the same writer list for each of its slabs. A short final step
contributes zero for unused writer positions.

The batch level comes first in fold order. The expander multiplies the prepared writer factor by the
other levels' digit bytes in FP32. It rounds the result to BF16 and multiplies by the batch-level bytes
in packed BF16 pairs. The same rounded coefficients multiply the gathered values and a column of ones.
The destination has eight columns beyond the channel share, with mass in the first.

### Irreducible work

The table counts the full carry contract, including the logical read cost.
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

Blake (2026-12-18), on the form: readout on tcgen05, the cluster exchanging the image, roles by chain and one image in
place: "this is the design we landed on".

Blake (2026-12-18), on one body: "isnt the real diff between dense and 'sparse' jsut that the execution tile is the same
for readout and fold, or more generally its based on how much transfer is needed between the two layouts. so in theory you
can always use a cluster, just don tneed to transfer if the tile is the same right"; and "I am expecintg that the kenrel is
generic to cluster size, its just like we have cluster box, per cta box, execution tile".

Blake (2026-12-19), on the partial block going back before its rows are reduced: "release before reduciton ok".

Blake (2026-12-18), on one phase at a time with every worker serving the running phase: "yes thats what i wanted in the
first palce".

Blake (2026-12-18), on the capture, the image stores and the reductions riding in the workers: "since its regular work, it
can merge under our rule. it was actually wrong to split it".

Blake (2026-12-18), on what one phase alone uses: "anything that is only used for one phsae can be used by the other";
"its ok to intiialyl just have things be simple, if we actually need more space we can handle it".

Blake (2026-12-15): "per head for simplicity, knowing we may be able to optimize later".

Blake (2026-12-13): "on Blackwell we should decouple warps from mmas. They were only coupled on hopper due to registers."

Blake (2026-12-13): "Wrt readout, we might still want the state image, since it allows us to run readout and fold at the same time, without worrying about fold writing while we read"

Blake (2026-12-13): "I'm fine with smaller execution tile, the original way things were supposed to work is execution tile is executed densely inside itself, even if it's smaller than the mmas granularity."

Blake (2026-12-13): "One warp is fine"

Blake (2026-12-14): "Approve shared handoffs for fold and packed readout banks"
