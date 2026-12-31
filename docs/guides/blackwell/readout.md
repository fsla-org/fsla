# Blackwell readout layout and scheduling

The stage graph of the [Blackwell readout](../../specs/kernels/readout/blackwell.md): what a warp does in its steady state, what
it waits on, what is in flight ahead of use and the registers that holds. The spec names the units used here: a plane, a row and
a run. A PIECE is 8 consecutive channels of one row: 32 bytes of numerators in, 16 bytes of output. A TRIP is 32 pieces, one a
lane. The counts below describe the design and the compiled instruction path. They do not predict elapsed time.

## Launch decisions

| Decision | Rule |
| --- | --- |
| Rows a run | The most whole groups of 16 whose numerators fit 8,192 bytes |
| Runs a plane | The tokens over that, rounded up: the last run may be shorter |
| CTAs | The card's SMs, or the runs where they are fewer |
| CTA i's stretch | Runs `i R / C` to `(i + 1) R / C` of the call's R runs over C CTAs, using the quotient and remainder of R by C |

Warp j takes the stretch's runs j, j + 8 and on. At 65,536 tokens, four write heads and 64 channels a CTA has 55 or 56 runs.
Each warp owns six or seven. Assuming warp index modulo four selects the sub-partition, warps 0 and 4 share one.
Warp 0 primes runs 0, 8 and 16 while warp 4 primes 4, 12 and 20. Either can process a landed run while the other waits.
At 4,096 tokens and four heads the cut has only three or four runs. Warps without a run exit before barrier setup.

## Shared memory

| Tile | Holds | Written |
| --- | --- | --- |
| Barriers | One a slot | At entry; then armed by the run's issue and completed by its copies' bytes |
| Slots | 24, three a warp: 8,192 bytes of numerators, then 1,024 of masses | By the run's two bulk copies |

A slot's two edges are its own warp's. The warp waits on the slot's transaction barrier before its first load.
After the last store, if the slot will be reused, each lane orders its shared reads with `ops::async_fence()`.
The lanes then meet at `ops::warp_sync()` before the elected lane issues both copies into the slot.
The slot for local run i next holds i + 24. The barrier phase flips after every three runs of the warp.
Only a unanimous ready vote lets all lanes load the next run early, and only if i + 8 lies inside the cut.

## The stage graph

| Work | Waits on | In flight ahead of use |
| --- | --- | --- |
| A run's two bulk copies | All lanes fenced and synchronized after the last loads from this slot | Up to two later runs while the warp works on the current run |
| A trip's loads: two of 16 bytes a lane from the numerators, one word from the masses | The slot's barrier, once a run | One trip: a trip's loads are issued before the trip before it is worked on |
| The inverse: eps added, then `rcp_rn_positive` with scaling for a denominator at least `2^126` | The mass's load | Nothing: the numerators' multiplies follow it |
| Eight multiplies, four roundings to BF16 pairs | The inverse | Nothing |
| One 16-byte store a lane into the output | The pairs | Reuse of the source registers can stall on the store |

The loop alternates two register banks. It loads the second bank before using the first, then reloads the first
before using the second. A pair starts only if the second load has at least one physical piece, so the first load
always has 32. A single trip left to load after the pairs uses the same guard as the second load.

The first trip of a run is loaded behind the last trip of the run before it where that run has landed, so a run's end does not
empty the chain.

## Addresses

- A lane's piece is a row and a channel group. From one trip to the next both step by constants of the call, `32 / g` rows and
  `32 % g` groups for `g = d_v / 8`, with one carry, so the walk divides once a call.
- The numerator and mass addresses and transaction sizes use the physical rows. In 16-byte pieces the
  destination starts at `batch * batch_pitch + token * token_pitch + head * g` relative to the view.
  Compute this once per run. A live lane adds `row * token_pitch + group`. Use wide offsets even when
  a small block's input fits a 32-bit row index.
- A run wholly beyond the logical end uses a safe base and has zero writable rows. It follows the same
  waits, loads, votes and refill schedule. The logical row count guards the destination address and
  the store. A masked lane uses row zero relative to a run base clamped to the last logical token.
- A lane past the run's last piece loads inside its slot and stores nothing: the store is predicated in the instruction.

At 24 channels, 256 tokens split into runs of 80, 80, 80 and 16 rows. The final run has 48 pieces.
On its second trip, lanes 0–15 store pieces 32–47. Lane 0 takes the last eight channels of row 10 and
lane 15 takes the last eight of row 15. Lanes 16–31 load piece zero and suppress their stores.

## Bank conflicts

Lanes 32 bytes apart that all load their first 16 bytes put eight lanes on each bank they touch, 8 wavefronts a load. So lanes
whose index has bit 2 set load their second half first: a load's 32 lanes then cover every bank, 4 wavefronts, the least for 512
bytes. Four selects a trip put the rounded pairs back in order. A trip's mass words are consecutive, one wavefront.

## The stated line

The useful work budget below counts a trip before loop control and the large-denominator correction.
A run at 64 channels is eight trips.

| Class | A trip |
| --- | ---: |
| Shared load | 3 |
| Integer, address, compare and select | 18 |
| Float | 12 |
| Pack and conversion | 4 |
| Global store | 1 |

A full run moves 12,416 bytes, or 388 aligned 32-byte sectors. The copies bring in 8,320 bytes.
The warp uses 72 shared read wavefronts and eight global stores. Each of the 32 masses supplies eight
lanes by broadcast. Those lanes compute their own inverses to avoid a lane exchange.

For a warp with n full runs let p = min(n, 3). With each next run ready and one initial wait attempt,
the paired schedule costs `94 + 572 n + 43 p + 39 (n − p)` instruction positions including NOPs.
The 43 and 39 count each prime and refill respectively. An empty warp exits after 27 positions.
At the centre a full warp has seven runs, 56 trips and 4,383 positions. Two such warps share a
sub-partition's issue capacity under the mapping above. A peer can cover a wait only while it has
independent work ready to issue.

Two trips hold 18 input words per lane. The compiled kernel uses 54 registers per lane, or 13,824
register words per CTA before allocation rounding. The 24 slots and barriers use 221,376 bytes
of shared memory, limiting the B200 to one CTA per SM.

## Backward

The [normalization derivative](../../specs/kernels/prefill-backward.md) overwrites two FP32
gradients and an optional reciprocal plane. Each warp works independently. For a subgroup of W lanes the CTA covers 128/W tokens,
which divides the physical tile of 64. The grid's x axis enumerates these CTA tiles. The y and z
axes enumerate the flattened batch and writer. A surplus CTA in the last z slice exits uniformly.

1. Divide the plane index by the writer count once using the host-supplied reciprocal and a
   correction. A lane addresses four channels of one token. Saved planes and output use consecutive
   head-major rows. The packed BF16 cotangent uses token-major rows.
2. Load the mass, a 16-byte numerator vector and an 8-byte cotangent vector into registers.
   Lanes outside the physical channel width and tokens outside the logical range substitute zeros.
   The loaded mass broadcasts within a subgroup. Each lane computes the same reciprocal locally.
3. Store the four scaled cotangents. Form four normalized FP32 values and two pairwise dot products.
   Add the pairs, then halve the XOR distance from W/2 through one. Only the first lane in each
   subgroup writes the scalar derivative and, when requested, the reciprocal.
   Padding tokens receive a zero reciprocal. No CTA barrier, atomics or cross-warp handoff is needed.

At C=64 a warp covers two tokens. Its numerator load reads 512 bytes, the
cotangent reads 256 bytes, and it stores 512 bytes of vector seeds. The two masses and two
scalar derivatives add 16 bytes. A full row moves 10 C + 8 bytes without the reciprocal
and 10 C + 12 with it.
Direct loads avoid shared staging of single-use vectors. An independent warp supplies the
next ready work while another waits on memory or its shuffle tree. The reduction has four
shuffle-add steps at this width. Physical channel widths just above a subgroup boundary
leave some lanes contributing zero, with 18 of 32 useful at C=72.

Each register fragment stays local through its last product or shuffle. The caller keeps both
gradient planes live for the carry scans. After their last use of the vector gradient the caller
can release it. Intra keeps the packed cotangent, reciprocal and scalar gradient. It applies the
reciprocal after the score dot product. Split execution regenerates the seeds on the second
visit and requests the reciprocal only then. Ordinary caller-stream ordering protects storage
reuse across launches. No CTA credit or shared staging is needed for the seed kernel.
