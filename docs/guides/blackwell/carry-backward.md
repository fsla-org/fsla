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

Divide the warp into groups of eight lanes. The first group prices local prefix sizes
in order of increasing volume. The next two groups evaluate paired prefixes for two
and four CTAs. Unused lanes participate in the votes. Keep one deposit cost per lane.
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
