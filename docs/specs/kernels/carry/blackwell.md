---
id: kernels/carry/blackwell
spec: A Blackwell CTA pair owns one leaf box, partitions its channels and folds ordered writer packets into persistent FP32 tensor memory.
applies-to:
  - "fsla/ops/carry.py"
  - "csrc/fsla/src/carry/blackwell/**"
guide: docs/guides/blackwell/carry.md
---
## What

The [planner](../carry_plan/blackwell.md) chooses fold and read traversals of one exchange region. Each
hardware cluster contains whole CTA pairs. Within a pair the two ranks cover the same leaves. Each owns
a disjoint channel share. Both use the same execution tiles and see the same ordered packet sequence.
The [carry contract](../carry.md) fixes the state, scale products, row order and FP32 output planes.
Keep the caller's channel stride at every global edge. Only logical channels are read and written.

### Roles

One resident 32-warp CTA per SM uses paired tensor operations throughout. The even rank issues for the pair.
The four scheduler warps convert ordered token lists into regular programs and packet streams.
Each instruction names its phase, window, absolute work ordinals and local inputs. The layout and
the instruction determine the work of every lane without consulting earlier or later instructions.
Each role advances through the instruction stream independently. At the same instant the scheduler can
publish a later instruction, operand workers can prepare different instructions and the issuer can execute
an earlier group. The workers need no common instruction cursor or fixed distance between roles. A worker
can prepare later inputs while an earlier operation is in flight, within the storage and register budget.

Only a data dependency, an ordering requirement or reuse of a live resource couples their progress.
The issuer joins the operands of the current group from both partners and respects the first-update
capture permission. A wait for that group leaves unrelated producers free to advance. Across a phase or
window boundary, a worker can start independent preparation as soon as its inputs and storage are
available. Preserve the required state version, image publication, partial and tag lifetimes, and
completion of aliased storage before overwrite. An empty phase still closes its outstanding obligations.
The scheduler chooses the pairing and repetition. Density changes the work in an instruction.
Absolute command order assigns work to teams. Ring capacity determines storage reuse.
A team follows the same stride at every depth. The completion signal for a group protects its
operands on both partners until the last pass finishes.

| Warps | Fold | Readout |
|---|---|---|
| 0–3 | Publish fold programs and packets | Publish read programs and packets |
| 4–6, 8–10 | Gather and transpose values for a complete group | Warps 4–6 expand read A and warps 8–10 retire credits |
| 7 | Prime mass and issue on the even partner | Issue on the even partner |
| 11 | Retire unused instruction credits | Publish tags |
| 12–19 | Expand one or two coefficient commands per warp | Warps 12–15 and warp 19 expand read A as assigned, others retire credits |
| 20–27 | Stage writer digits | Stage read digits |
| 28–31 | State entry, capture, publish and exit | Capture and reduce partial results |

Mask enumeration and the state drain have independent, data-dependent waits. Keeping them on
separate warps lets a team load a later operand while a state interval awaits capture. Tensor
memory fixes which quarter a warp can write. The paired issue instruction has one elected issuer.
The tag writer follows partial reuse independently of the coefficient slots.

Both partners consume the same list. A read stripe assigns alternate positions to the two ranks.
A complete implicit stripe uses a rectangular transfer over row pairs. Other stripes gather four
selected local rows per transfer. Split a wide leading level into contiguous panels of at most 128
bytes. A band can cover less than the logical tile. Keep all bands of the stripe on the same partial.
Each raw slot has stable producer warps, an exact generation and separate full and empty barriers.

The two value teams alternate whole groups. Each team owns the three physical value quarters.
Eight independent coefficient warps take consecutive pairs of commands. When the leading
dimension requires four vectors per lane, two warps divide the pair by command. Both partners
contribute three value quarters and two coefficient commands per ready event. The first event
also requires the odd partner's mass acknowledgement. A short group retains its full arrival count.
The fourth quarter supplies mass independently of the value width.

### Window boundaries

Entry decodes the supplied state or starts from zero. Initialize the relevant rows before their first
tensor update. The four state warps of both partners release each old interval after its last tensor
load completes. The issuer acquires that permission before the first update, then preserves packet
order on every bank. Every untouched interval keeps its state and still contributes to a required
image. Order all local and remote stores before publishing the image. A sender waits for the previous
image reader at overwrite. A fresh first window has no preceding image.

After the last update, encode the result if the caller supplied an exit buffer. Entry and exit may
share a buffer. Across [segment boundaries](../../interface/execution.md#plan-once) only the page-format
state persists. Each launch maps its own fold order to the [stored width and level order](../../state/format.md#stored-width).
A whole-window cut preserves pair membership. The segmented comparison includes the extra rounding at the cut.

### Batches and lifetimes

A tile lists each eligible token exactly once in ascending order. Intersect all present level ranges
in the mask slab and clip the tail to the call. Absent levels impose no restriction. Empty lists close
their generation. An implicit full list and an explicit tail use the same ordinal protocol. A longer
list continues across bounded pages. A logical tile crossing physical intervals reuses its IDs.

A fold instruction gives the physical order of bank updates and packet references. A repeated
body has fixed destinations and bank masks, and advances each live reference by a constant stride.
Each read action selects a term, tile and ordered stripe of at most 128 tokens. A stripe produces
one partial after the entire tile. The drain takes the corresponding token and term tag.
State exchange follows the layout and the capture permissions independently of program decoding.

Control and packet storage have independent credits. Each page has one producer. Readers return
each credit after copying their last private inputs. No producer waits on the next producer.
Place instruction boundaries between complete tensor groups. Only a window tail may close a short
fold group. Keep group and stripe ordinals continuous through empty phases and window boundaries.
The prior occupant's readers determine the credits on reuse.

### Tensor steps

The paired sparse M=256 K=32 fold uses two complementary K=16 packet positions. One packet can update
a bank by itself. Disable untouched rows. Two channel passes at share 64 reuse B. The even rank
updates mass on pass zero only. Share 16 packs separate leaf halves into 16-row banks and combines both
channel maxima at state export. The activation and byte rounding order follows the common contract.

The paired dense M=128 readout takes expanded A and the captured state B from shared memory. Alternate
compacted token positions across the two ranks. A stripe belongs to one tile and one term. Suppress
inactive output rows. Reuse the partial after all four quarters on both partners capture it. Apply
read scale once and add mass once. The two sides can progress independently until an operand or its
physical storage requires a wait.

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
