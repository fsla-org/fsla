# Blackwell carry backward

The [scan plan](../../specs/kernels/carry_backward_plan/blackwell.md) fixes capacities and
traversal before the numerical kernel reads any masks. The planner has four warps per CTA.
Warp zero visits writers in flattened grid order, reusing a shared probability table only
after the entire warp is done with it. Clip launch dimensions to cooperative residency.
Even unmasked calls visit each writer. A grid publication precedes reads by any range warp.

## Planning work

Share the forward probability recurrence and storage-order tie break. Ascending uses the
forward decision directly. Descending ranks terms on the deposit side and the writer on
the contraction side. Grow the local box, then compare the legal local prefixes and
disjoint clustered pairs. Estimate active rows per list from its probability and window
length. Price deposit packets, padded 128-row stripes, active 32-row ranks, projected
factor bytes, digit additions and the value drain. Compare issue, reduction and gather
demand before charging remote publication. Never use a score as a mask.

All warps own disjoint contiguous strips within a plane. Store projected words in the
same order the scheduler reads them. Transpose contraction support in 16-digit groups.
Each half warp reads 16 consecutive words. At distances 1, 2, 4 and 8 exchange the half
of each register whose digit bit and token bit differ. A lane then holds the 16 support
bits of its token in its low half and of the token 16 places later in its high half.
The operation preserves every structural bit, including a live zero-valued target.

## Scan ownership

Keep [work and storage lifetimes](../pipelining.md#work-ownership-and-data-lifetime)
separate. The schedule assigns every term of a deposit destination to the same group.
The contraction worker owns all channel steps for a token stripe. One lane consumes a
token's 16-digit leading vector, accumulating the leading gradient in registers across
the secondary axis. Use the dot against that vector to obtain the remaining derivatives
by the reverse product rule. Accumulate FP32 contributions directly into digit planes.
Only a completely captured operand can return its credit.

Two deposit stages each retain their value, coefficient and selector operands through
the same tensor commit. For narrow panels the two halves occupy distinct rows. For wide
panels they occupy distinct substeps. Select the mass result at column twice the bank
plus the half. Save live signed partials before a sequential phase overlays their columns.
Join the releasing ranks before a new paired turn can reuse their prior barrier parity.
A group with no work closes its stream and its outstanding turns.

## Reverse prefix comparison

The first eight lanes price local prefix sizes in increasing volume order.
The next sixteen form four groups for clusters of 2, 4, 8 and 16 CTAs. Each
group prices deposit prefixes of 16, 32, 64 and 128 leaves. Broadcast the
winner's group exponent and deposit size. Unused lanes participate in every
collective. Keep one deposit cost per lane.
Each local contraction lane broadcasts each local deposit price in turn and retains
the least combined cost. This evaluates the full Cartesian product while visiting the
deposit terms once per size. Break equal costs by cluster size, deposit volume and
contraction volume in that order. The smaller bank count on a partial destination
counts only occupied banks.

A warp processes 256 input words per full strip. Keep eight pending input words
per lane. Start the next load before transposing those already held. In a final
partial strip process only complete 32-word rows with one row of lookahead.
Contraction support and the projections have separate destinations. An extent of
one aliases the source for projection even if the support view exists. A numerical
reader uses only its writer's compressed prefix of each reserved plane.

The planning CTA has 128 threads and a 2,448-byte probability table. The six-block
launch bound gives the compiler room for 80 registers per thread. Compute the
actual cooperative grid with the loaded function. Lanes rejoin after the density
groups and before the same warp fills the table for a later writer. Only lane zero
writes the record. All four warps participate in grid publication, including CTAs
without a writer or active mask. The ascending result lies below the four persistent
mass octets at columns 480 through 511. The tensor end is the exclusive upper address
including those octets. The reverse output uses its own signed-mass intervals.

## Ascending replay

The [read gradient](../../specs/kernels/carry_backward_read/blackwell.md) uses the writer
product from forward. Multiply the first FP32 scale by the rounded reciprocal of 255
to the power of the depth, then multiply by the remaining scales in declaration order.
Keep the forward packet membership even if the physical padding fills a window.
Contraction lists use logical support. Producer and worker calculate the same active
phase positions. A zero-count page ends every visited phase, including an empty list.

Reserve a single image generation. Publish the value vectors in channel order and the
mass as the rounded BF16 value widened into an FP32 word. Put the high bits of the
leading digit above the low bits of the secondary digit in the receiving leaf ordinal.
This exchanges two bit fields inside a tile. It leaves the peer CTA and tile index
unchanged. The contraction walks the inverse permutation to derive digit coordinates.
Only the receiver's final readers return the source credit.

All sixteen worker warps finish reading the old tensor state before a deposit overwrites it.
Keep independent producers outside that rendezvous. In sequential mode also join after
the last deposit commit and after the final contraction captures before reusing the arena.
A rank may start loading digits before the image arrives. Defer the image wait to the first
dependent MMA or the empty close. Reuse the same swizzled seed slab over the stripe.
Use the shared turn before storing to a slab with two claimants. An empty partner supplies
its remaining turns at close. Preserve the slab through the last MMA reading it.

For a rectangle, hold 16 FP32 leading accumulators. Each channel contraction returns a
line of 16 FP32 values. Add the scalar mass term before either derivative. Hold four
independent dot chains against the leading vector and combine them once. Multiply the
result by the outside product for the secondary target. Accumulate the dot against the
secondary digit before walking the remaining product in reverse. Build products directly
so that a live zero is differentiable. The transposed support view selects active adds,
including a live digit that rounded to zero in both stored planes.

### Register lifetimes

Each deposit rank binds the tensor maps, aligned digit origins, landing addresses
and transfer sizes once per instruction. Keep those values in registers across
packet repeats. Consecutive packets advance the token origin. Explicit packets
supply new token IDs using a packed list origin and stride held across repeats.
Rebind for the next instruction, which can use a different bank, term or token
representation.

Each rank owns a 32-byte checkpoint within the existing control region. One vector
saves the window and team. The remaining words hold contraction parity and the page
cursor over a deposit. Synchronize the warp after the elected store and before
reusing the window. The deposit issuer saves three vectors and one word in the
team's scratch after the second page. The same issuer consumes that record before
replacing it. No new storage is live between phases.

An outside factor needs no more than two byte selectors. Keep the selector pairs
together with one octet bit per level and the shared pitch bit. Derive each outside
landing address from the first aligned line. Compact the selected bytes before
refilling. This does not change which FP32 products round to BF16.

A rank reloads the read scales once per stripe. Bring in the entire 16-column result
with one tensor load. Dequantize a leading byte before multiplying it by the signed
channel dot. Hold all sixteen sums in registers. For a partially active vector use
its four-bit mask to address the reduction dispatch. The empty case issues no add
and the full case issues one vector add. A group sharing a seed slab joins its four
ranks after release, before anyone can reclaim the same parity.

## Descending execution

For the [write scan](../../specs/kernels/carry_backward_write/blackwell.md), keep the visit
counter increasing for all barrier generations. Reverse the physical window index only.
Enumerate destinations by worker and terms within each destination. The term supplies
digit coordinates and scales. The writer supplies both signed seeds. Keep the writer's
mask row separate from the four-bit term field, including at sixteen terms.

Each selector row r draws token pair 2 floor(r/4) + (r mod 2) for a bank of parity
((r >> 1) xor (r >> 3)) mod 2. Put both signed seeds into the bank's two columns on
narrow fragments. On wide fragments each substep selects one half. Zero exhausted
entries and unused columns. Issue the selector and sparse update under one commit.
For a 16-leaf fragment the 64 logical mass rows occupy the lower sixteen lanes of
each rank. Keep the corresponding two mass partials in separate rows for widths
through 32 and separate columns for wider fragments. Save just the two live words
per leaf before a sequential contraction overlays the tensor interval. Restore after
all ranks retire the last load, before the next publication or final export.

Use one lease per stripe for the value slab, writer input, channel dot and value result.
Use the published channel rows as a K-major matrix for the dot and an MN-major matrix
for the value gradient. Each rank supplies its own 32 token rows, including zeros for
missing tokens. Commit before reusing the writer input. Drain the FP32 value channels
through retired digit landing storage, transposing contiguous channel vectors to the
token-major output. The last consuming rank returns the turn.
