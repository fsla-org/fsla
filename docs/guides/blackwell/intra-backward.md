# Blackwell intra backward ownership

The [prefill pullback](../../specs/kernels/prefill-backward.md) adds gradients for the causal
pairs in each window to the planes produced by the two scans. The host placement code in
`csrc/fsla/src/common/plan/intra_backward_layout.h` calculates the work and storage of one
such launch. The host probe checks placement independently of numerical descriptor coverage.

## From destinations to jobs

A query job owns 128 query rows of a subset of the read gradients. A key job owns 128 key
rows of a subset of the write and value gradients. The first sweeps earlier keys and the
second sweeps later queries. Both include the diagonal. Each output element belongs to one
job. The same writer's read terms contribute to its write and value gradients.

A stripe owns consecutive differentiated levels. A stripe for just one level omits that
level's Gram. A stripe with multiple levels or the value gradient uses every Gram.
Value-only work omits the score gradient. For a query job the results and Gram inputs
are distinct per term. Key jobs keep one set across all terms.

One tensor-memory column holds one FP32 result for each of the 128 rows. A routing
slice takes eight columns for 32 bytes per row, including a 16-digit level widened to
BF16 or paired with zeros. Two 32-column Gram tiles, one 32-column score gradient and
two 16-column BF16 coefficient tiles leave 384 columns for results and owner slices.

The host groups as many complete query terms as fit, with a shorter last group. Where a
whole term exceeds the budget, take the longest consecutive whole-level stripe that fits.
Only a single oversized target uses the last two input slots for alternating replacements.
Write gradients use the same stripe rule. Attach the value gradient to the first write
stripe that holds it and all its Grams without replacements. Otherwise it owns a stripe
alone. This bounds the work description by four query families and five key families.
A repeated family records its term interval and repetition count once.

When every physical width is 16, a full routing level needs 16 result columns
and at most eight owner columns. Four levels and 128 value channels together
need at most 224 columns. The 384-column pool therefore always holds a whole
query term or the combined write and value stripe. The issuers can use fixed
level offsets and omit split and replacement checks. A single-level query
still skips its only Gram. A term with three Grams grants a pair and a final singleton.
The next term begins a fresh generation.

## From jobs to CTAs

Adjacent owners of the same stripe, term interval, writer and window can reuse the same
opposite panels. Each retains its own accumulator and owner inputs. Intermediate tiles
serve one owner at a time. The [resource protocol](../pipelining.md#sharing-a-resource)
counts a physical fill once, including when several owners read the panel. A panel
stays live until its final participating owner's last scalar and tensor reads complete.

The host first fits a single job. It prices four 32×32 FP32 drain tiles, four KiB for
controls, alignment and zero rows, at least four KiB for the scales and normalization
scalars, and the vector and routing operands. Vector pitches round channels up to a 16-channel
step on chip. A routing stage contains 32 rows of raw digits rounded together to a KiB
and the BF16 rows of the target levels. When all levels are narrow, the Grams also use
those expanded rows, so every level is expanded. The vector ring takes two to four
stages. Grouped key owners keep the current panel's full set of term stages plus the
remaining lookahead. An extra owner cannot shorten the single-owner pipeline or force
a replacement. The largest selected allocation determines the grid's shared bytes.

For each full window and the final partial window, order the owners from longest sweep
to shortest. If there are p panels and b row blocks, ordinal i visits min(p,4(b−i))
panels for queries and p−4i for keys. The longest run of n owners is the first n.
The host sums those lengths in closed form. Size the grid using the current segment
and writer block, since other segments and writer blocks launch separately.

A grouping must keep at least as many CTAs as there are SMs, or keep all jobs separate
when the original grid is smaller. Apply three more bounds to each proposed run. Its
panel updates, estimated tensor work and estimated scalar work must each fit within
that resource's total for the launch divided by the SM count. A single job always
remains indivisible. The tensor estimate prices a 32-digit integer step like a 16-digit BF16
step. The scalar estimate counts product formation and scaling in units of half an
instruction to account for two-at-a-time coefficient packing. These are work estimates
for balancing the grid. They do not estimate elapsed time.

The CTA index selects the extent class, writer and window replica, then the rank in
one window. The change in cumulative query rank interleaves the two directions in
proportion to their job counts. The rank within a stripe selects the term repetition
and run. The longest owner sets the panel interval. On each panel the active owners
are a prefix of the run. Their own row indices determine the diagonal mask.

## Examples and host checks

For four 16-digit levels, four terms, 64 channels, four writers, 16,384 tokens, a
4,096-token window and 148 SMs, one query owner uses 256 result columns and 128 input
columns. A key owner uses 128 and 32 respectively. Two key owners fit with the 128
intermediate columns. Keys 0 through 127 consume query panels 0 through 127. Keys
128 through 255 join them on panels 4 through 127. The first four panels have just
one reader. There are 512 query CTAs and 256 key CTAs, down from 512 key jobs.
The two-owner grid needs 116 KiB per CTA. A single 4,096-token segment of the same
four writers keeps the key jobs separate.

At 4,160 tokens the last window has 64 rows. Query 4,133 is local row 37. Its second
panel has six legal keys, local rows 32 through 37. In the opposite traversal, key 37
starts receiving contributions at query 37. No preceding window contributes to either
job. The [host probe](../../../tests/integration/fixtures/intra_backward_probe.cu)
checks coverage against independent row intervals and counts every destination across
term groups, stripes and tails.

## Operand supply and coefficient formation

The isolated development binding uses the [same workspace allowance](../../specs/kernels/prefill-backward.md)
as the other pullbacks. It needs zero external scratch. A negative allowance is invalid.
The kernel forms the routing and value coefficients, contracts them into FP32
partials in tensor memory and adds the scaled results to the scan destinations.

In [the CTA](../../../csrc/fsla/src/intra_backward/blackwell/tile.cuh), warps 0 through 7
each capture 32 owner rows by 16 opposing positions. Lane l in warp w owns row
32 × (w mod 4) + l and the half panel indexed by floor(w / 4). The same lane consumes
every level for those coordinates. A query owner needs one reciprocal and denominator
gradient per row. A key owner needs both along the opposite panel. The readout reciprocal
scales the dot before adding the denominator gradient. Each pair is masked at the causal
boundary.

The copy warp stages opposite routing, vectors and query seeds. A single conversion
warp owns one opposite token per lane across all levels. It loads up to four consecutive
16-byte lines before expanding them directly into K-major planes. Each batch fits
within a swizzle span. The lane accumulates its token's scale product in registers,
then publishes it once. A proxy fence and warp join precede the ready arrival.

Two elected lanes in different warps follow the same logical walk independently.
One issues the vector dot and level Grams. The other issues the two 16-token contractions
for each coefficient, keeping every dependent accumulator update in order. Both
issuers commit to the completion barrier before the four drain warps read the results.
The score issuer can advance as soon as it has operands and a free score slot, even
while the other issuer is waiting on coefficients.

A vector can span several terms and owners. A query job can reuse the same write
routing panel across terms. Grouped key owners revisit all read routing panels before
returning them. Each physical stage requires all eight scalar releases and a separate
hardware completion from each issuer that reads it. For routing, count the score
issuer when any Gram is needed and the derivative issuer when any level is a target.
For a vector, count the score issuer for the dot and the derivative issuer for dV.
The one-level query has no Gram. A value-only stripe has no dot or factor contraction.
Each issuer releases its own last use on the last participating owner.

Warps 8 through 11 handle resident loads, any necessary replacements and the
final drain. Warps 12 and 15 issue the scores and derivatives respectively.
Warp 13 handles copies and warp 14 handles row conversion.

A credit covers up to two adjacent Grams or two adjacent coefficient tiles of
one term. The two streams choose their batch sizes independently. When a stream
can only emit singletons it alternates the two physical slots. Otherwise the
two slots belong to one batch and an odd final tile uses the first slot alone.
The last term can append dV to a pending coefficient pair. Every batch keeps
the same generation until the final load or contraction is complete. Empty
streams advance no credits. No batch spans terms.

### Lane arithmetic and publication

Write E for the masked score derivative and B for the product of opposing
scales, each multiplied by 64/255. Each Gram F uses routing digits divided
by 64 on both sides. The narrow arm already produces this FP32 Gram. The
other arms convert the exact integer dot and multiply it by 2⁻¹². A query
owner forms E × B once per vector panel and reuses it across read terms.
A key owner keeps E and loads a new B for each term. These loads can
overlap the first Gram capture.

For level i the lane multiplies E × B by all Grams except Fᵢ. At four
levels it forms F₀ × F₁ and F₂ × F₃ once. For the first two coefficients
it multiplies E × B by the second pair product and then by F₁ or F₀.
The other two coefficients use the first pair product in the same way.
The lane overwrites the Gram registers with those results. A single
target without a value contribution receives the remaining Grams in
compact order. It multiplies them all, with an empty product of one.
A zero Gram can leave its own derivative live.

For the value contribution the key owner accumulates B times the full
Gram product in FP32, in read-term order. It starts a fresh sum per owner
and panel, independent of E. Only the final term applies the reciprocal
to that sum. Future keys and padded queries contribute zero. The lane
rounds each finished coefficient to BF16 once for the contraction.
A value-only stripe uses no score derivative.

When a nonfinal term has three or four differentiated levels, each capture
lane keeps its third and optional fourth packed coefficient in registers.
After loading the next term’s first Gram pair and returning that pair’s
credit, it publishes the saved coefficients before consuming the new Grams.

On the last term the lane packs every routing coefficient before preparing
the value contribution. It can prepare that contribution while the derivative
issuer reads the first coefficient pair. The lane publishes any remaining
routing coefficients in order, followed by the value contribution. The value
can close an odd batch. No saved coefficient passes to another owner or panel.

The capture warps fence shared reads when returning a route. For a query
owner the last term returns the route and vector together. For a key owner
each term has its own route and the last term also returns the vector. Only
the final participating owner returns either resource.

This order needs the next routing stage before the derivative issuer has
finished the current term. Queries reuse the same routing panel. A single
key owner has at least two stages, and grouped key owners have room for
all the term panels. A capture lane can release its routing reads once its
packed words are private. The derivative issuer still owes a separate
hardware completion before that stage can be overwritten.

The score-gradient workers test whether the complete owner and panel
rectangle is causal and every query row is live. In that case they use
all sixteen results directly. On the diagonal or a partial query tile,
each lane zeros future keys and padded queries after the fused multiply-add.
Both paths return the dot credit after capture and use the same routing
and coefficient handoffs.

## Adding the within-window gradients

After both issuers commit their last operations, warps 8 through 11 each acquire a
32-token quarter. Each lane loads its token's owner scales once per term and converts
them to the units of the widened digits by multiplying by 64/255. For each routing
gradient it multiplies the completed partial by all owner factors except the
differentiated level. The value gradient uses every write factor. There is no
division by a Gram or a scale.

Each warp exchanges 16 FP32 columns at a time through its own shared tile. A final
eight columns handle a short channel group. Lanes write complete scaled rows, then
read adjacent four-word chunks across a row. The chunk permutation uses the low
three row bits relative to the tile base. A warp barrier separates each store and
read phase and another protects reuse. Each lane adds to the existing FP32 vector
and preserves prior bits on unsupported or padded digits. Support uses one bit per
token from the term's mask even when the stored high digit is zero. Padded tokens
receive no stores.

The combined launch requires both scans to have finished writing their destinations.
The routing inputs, values, output cotangent, reciprocal and denominator gradient
must remain live until the launch completes. No CTA barrier orders separate kernels.
