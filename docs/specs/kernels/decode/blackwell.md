---
id: kernels/decode/blackwell
spec: One wave of Blackwell CTAs divides the call's write heads evenly; sixteen identical warps a CTA list the touched leaves, stage their records through shared memory, deposit and read each leaf once with one joint coefficient, and join in one sum a head.
applies-to:
  - "fsla/ops/decode.py"
  - "csrc/fsla/src/decode/blackwell/**"
---
## What

The [decode contract](../decode.md) fixes the step, its operands and its output. On `sm_100a` a CTA occupies one SM. A SET is
the leaves one product of the token holds: the write's, or one read term's. A PIECE is the leaves a warp takes at once,
consecutive in one set: eight at a stored width of 32 channels, four at 64 and two at 96 or 128. A lane handles eight channels.
At 96, the last four lanes of each half warp skip state traffic. The page stays 96 channels wide. A
VISIT is one CTA's share of one write head.

### Ownership

The launch has a CTA for each of the card's SMs, and never more CTAs than the state has atoms. The call's `B H_w` write heads
lie on a line, a unit each, and the line is cut into as many equal stretches as there are CTAs. A CTA owns one stretch. With
fewer heads than CTAs a CTA has one visit, or two where its stretch crosses the end of a head. With more it has several, whole
heads but for the first and the last. The cut is arithmetic on the CTA's index: no CTA asks for work and none waits on another.

A set of `p` pieces contributes the half-open interval `[floor(p a / n), floor(p b / n))` to a visit from
`a / n` to `b / n` of the head, where `n` is the grid size. Neighbours meet at the same exact integer cut.
Equal spans differ by at most one piece. A leaf has one depositor at every grid size.

The visit concatenates the shares in set order, including contained sets that the walk skips. Each 16-byte
record gives the 64-bit starting position in that sequence, the first piece and the last live group of the final
piece packed in one word, and the four level counts minus one in bytes. The next start delimits the share.
An empty share has no payload to read. One final record gives the total. A dense set can have 2^32 leaves
and all 17 sets together can list more than 2^32 pieces.

### The touched set

A set is an exact mixed radix over its live digits, in the state's level order: a piece's index gives its leaves by division,
with no list of leaves in memory. The sets are taken in turn, the write's first and then each term's, and a leaf belongs to the
first set that holds it. A later set skips it, by one word a digit that says which sets the digit is live in. A term whose live
digits all lie in an earlier set's is dropped whole, so a dense call walks its leaves once whatever `G` is.

### The coefficients

A leaf has one write coefficient and one read coefficient, both FP32. The write's is the product of the write's scales, the
digits' unit `255^-D` and the leaf's bytes. The read's is the [recurrence's](../../semantics/recurrence.md) `R`: each term's
[factor](../../interface/operands.md#term-factor) times its unit and its bytes, summed over the terms that hold the leaf. The
state is read once with that sum, so a head has one numerator and one mass whatever `G` is.
For each product the warp multiplies up to four digit bytes exactly in an unsigned 32-bit word.
It converts that product to FP32 and applies the digit unit before multiplying by the scale product.
This keeps the unit from rounding a small scale product to zero before the digits restore its magnitude.

### Roles

| CTA warps | Owned work | Why warps of its own |
| --- | --- | --- |
| 0–15 | Sixteen walkers, all alike. Together they turn a visit's digits into its lists. Each then stages, updates and reads its own pieces. | None is split off. A warp's copies wait only on the slots its own pieces free, so its supply and its arithmetic are one chain. |

### A visit

1. **Stage the token.** The warps copy the head's write digits, its `G` terms' digits, their scales and the value row into shared
   memory. A lane copies 16 bytes of digits or four bytes of scales or a value copy of four bytes through 64 channels and eight bytes above. The layer's producer can release
   the decode grid at entry. A dependent decode waits for that grid before copying the token. A CTA's next visit
   is staged under the walk of the one before it.
2. **List.** A lane tests the bytes it staged. The warps write each set's live digits a level, their counts, and each digit's
   word of sets. The counts give every set's pieces, and the visit's share of them.
3. **Walk.** The visit's pieces are dealt evenly to the warps. For a piece the warp forms its leaves' addresses and
   coefficients. A lane stages 16 bytes of the [hi line](../../state/format.md#value-layout) and, on a write,
   eight bytes of the lo line. The first lane of each leaf copies its eight-byte tail and broadcasts it after the wait.
   Each slot belongs to one warp. It works on its oldest landed piece while the later ones are in flight.
4. **Update, then read.** A written leaf is decoded to FP32 and its deposit added. The lane adds the leaf, times its read
   coefficient, to its eight running channel sums and its mass. Only a nonzero deposit rounds the leaf to its group's
   quantum and stores its record and lo line. A leaf outside the write digit support takes its hi line and tail alone.
   The walk clamps each reconstructed mantissa to the [page format's lower bound](../../state/page.md) before scaling.
5. **Join the warps.** The warps' sums meet in shared memory and are reduced to one numerator row and one mass.
   At 96 and 128 channels the finishing warp reduces the mass separately. Its first lane owns the mass
   contribution so all 32 lanes can serve value columns. At every width the warp broadcasts the final mass
   before computing the inverse, so all lanes take the same reciprocal path.
6. **Finish.** A head that lies in one visit is finished from those sums. Otherwise the CTA adds them into the head's one global
   row by FP32 reductions and then counts itself in. The last CTA to arrive loads the row, clears it and the count for the next
   step, and finishes. The finish is the [readout's](../intra.md#readout) arithmetic: eps added once to the mass, one quotient,
   one BF16 row a write head.

There is no tensor step. A head's read is one vector, so a step would hold one live row.

### Hand-offs

`Stretch` selects the head and its share. `Walk::deal` assigns pieces to warps. The stage indices below
select storage only. Neither the table turn nor the ring slot affects which visit owns a state update.

- **Token and lists.** `decode_kernel` waits for the producer before the first copy. For a following visit
  it uses `resource::Stages<kTurns>` to stage the token in the other table while the walk reads the current
  one. Each issuer waits for its copies with `stage_wait<0>`. The first CTA rendezvous publishes masks
  and counts. The second publishes lists, containment words and shares. The rendezvous in `Join::publish`
  puts every walker's last table read before the CTA can refill that table two visits later.
- **State pieces.** Each warp owns a four-slot ring. `Walk::Slots` maps the piece index within a batch
  to a slot. Full batches of 4, 8 or 16 pieces end on a ring boundary. The last two pieces stay in flight
  as the next batch starts. Empty commits drain a short batch without writing a slot. `stage_wait<2>`
  makes the oldest piece readable. Each lane reads its own storage before reuse and the leaf's first
  lane broadcasts the tail from registers. No other warp needs to return a credit.
- **Warp sums.** `Join::publish` makes the rows visible to warp zero. The next visit's mask rendezvous
  prevents any warp from reusing those rows until warp zero has finished reading. The last visit has no reuse.
- **Split heads.** Each contributing warp joins its lanes before the leader's device-wide acquire-release
  arrival and again afterwards. The last arrival reads the joint row, synchronizes its lanes and clears
  the row and count. Other CTAs leave without waiting. Reusing the state and scratch on the next step
  requires stream order or an explicit dependency across streams. Allocator tracking alone cannot order steps.

### Registers and shared memory

The CTA has 512 threads, so a thread may hold 128 registers. Its running sums are nine of them, at every `G`.

| Tenant | Size | Decided by |
| --- | --- | --- |
| Two visits' tables | Twice the sum below, rounding every array up to 16 bytes | The call's widths, depth, value width and `G` |
| The warps' sums | 18,432 bytes | Compile time |
| The walkers' slots, a ring a warp | 65,536 bytes | Four slots per warp, 32 bytes per lane per slot |

For `S = 1 + G` sets and `B` digits summed across the levels, each visit holds digit rows and lists of
`S B` bytes each, masks of `4 (B / 16) round_up(S, 2)` bytes, `4 B` bytes of digit words, counts and scales of
`16 S` bytes each, `2 d_v` bytes of values, `4 S` bytes of containment words and `16 (S + 1)` bytes of
records. The two tables share one run-time tile with the rings. At four levels of 256 digits, 16 terms and
128 channels the tables occupy 89,376 bytes together.

### Cost as it scales

A CTA's walk is the head's pieces over the CTAs that share it. Listing grows with `(1 + G) ΣB` and with the pieces skipped. Terms
that overlap an earlier set without lying inside it are listed again and skipped: at most `1 + G` times the leaves, with no
state moved for them. The split is even in listed pieces, so heads whose touched sets differ finish at different times, and
the step ends with the largest. No path depends on a density, and no capacity on the data.

### Arms

An arm is the stored width, 32, 64, 96 or 128 channels, the depth, 1 to 4, and the stamp level. The level widths, the state's
level order, `G`, `d_v` and the number of write heads are run time.

### Stamps

Distributed arms have stamp level zero. Internal descriptors at depths two and four also select level one.
Each warp marks the launch edges on both clocks. Its `mask_join` and `list_join` phases begin immediately before
the corresponding CTA rendezvous. These marks identify the last arriving warp. A phase includes any wait
at its opening barrier, so its duration cannot isolate the cost of that wait.

The row holds two visits, enough for the timing cells. Check for dropped entries before interpreting a record.
Compare a stamped arm with its plain twin to measure the cost of recording.

### Architecture features

- Asynchronous copies of 8 and 16 bytes a lane from global to shared memory, waited for by the issuing warp.
- Four-wide FP32 reductions from registers into global memory, and a returning acquire-release integer add.
- A byte permute that sign-extends, a 32-bit integer to FP32 conversion and its reverse, and packed FP32 to BF16 rounding.
- The CTA's rendezvous.

### Irreducible work

Each cell steps one token of four write heads at 64 channels from a carried state, but the first, which has one head. Counts
are at the cell's declared live digits. Leaves are a head's, the rest is the call's.

| Cell | Leaves written | Leaves read | Read and not written | Bytes read | Bytes written | Multiply-adds | FP32 sums |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Alternating k4, 256 × 256, one head, 7105 | 1,024 | 1,024 | 1,008 | 343,056 | 204,928 | 133,120 | 65 |
| Alternating k4, 256 × 256, 7106 | 1,024 | 1,024 | 1,008 | 1,372,224 | 819,712 | 532,480 | 260 |
| Alternating k4, 256 × 256, four terms, 7106 | 1,024 | 4,001 | 3,938 | 2,972,600 | 819,712 | 1,306,500 | 260 |
| Dense, 256 × 256, 7107 | 65,536 | 65,536 | 0 | 52,433,472 | 52,429,312 | 34,078,720 | 260 |
| Alternating k2, 16 × 16 × 16 × 16, four terms, 7433 | 1,024 | 4,001 | 3,938 | 2,963,800 | 819,712 | 1,306,500 | 260 |
| Dense, 16 × 16 × 16 × 16, four terms, 7433 | 65,536 | 65,536 | 0 | 52,430,912 | 52,429,312 | 34,078,720 | 260 |

- Leaves written: the product of the write's live digits. Leaves read: the distinct leaves of the `G` terms. One term's is the
  product of its live digits. Four sparse terms draw their digits apart, so theirs is the expected union,
  `N (1 - (1 - 1/64)^4)`, of 4,096 listed.
- Read and not written: at one term the 1,024 less the 4 × 4 digits both sides hold. At four, the expected union less the
  1/64 of it that is written.
- Bytes read, a head: the token's `(1 + G)(ΣB + 4D) + 2 d_v`, a written leaf's record and lo line, 200 bytes, and a read-only
  leaf's record, 136. The unused part of a sector is an execution cost.
- Bytes written, a head: 200 a written leaf and the output's `2 d_v`.
- Multiply-adds: 65 a written leaf for its deposit and 65 a distinct read leaf, since the recurrence sums the terms'
  coefficients before it reads the state. Forming the coefficients and the s24 conversions are execution costs.
- Sums: a head's 64 channels and its mass. The semantics require one reduction a sum and no global atomic. The adds that join
  a head's CTAs are execution costs of the split.

## Why

Blake (2026-12-21), on every term's factor folded into a leaf's read coefficient, so that a head has one sum: "basicalyl we
fold all g into one sum? yeah thats right".

Blake (2026-12-21), on an even split by arithmetic in place of the work queue, giving up that a CTA helps a head larger than
its own: "ok"; on the sets taken in turn, repeats skipped: "ok"; on one CTA an SM of sixteen warps in one role: "ok"; on `G`
at run time, an arm the stored width and the depth: "ok".

Blake (2026-12-21), on a head's one global row, which its CTAs add into by atomics and the last to arrive finishes from: "ah i see
this just is how you get the normalzied output without a separate launch, sounds good".

Blake (2026-12-15): "Yes, one vector per write head".

Blake (2026-11-27): decode takes no mask, its step ballots the digits it loads.

Blake (2026-12-21), on where an operand from global memory waits: "you should be pipelining in smem unless you are going to
reuse the operand for a lot of compuation, e.g. directly in registers or moving it into tmem for many steps, so the relative
latency is low".
