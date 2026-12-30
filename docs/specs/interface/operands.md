---
id: interface/operands
spec: q and k are scaled blocks -- unit-max u8 rows and the row's fp32 scale -- and the values are raw bf16; FSLA is normalized attention only.
applies-to:
  - "fsla/operands/quant.py"
  - "fsla/routing/types.py"
  - "fsla/routing/activations.py"
---
## What

1. Each level-side is ONE SCALED BLOCK (`fsla.ScaledBlock(data, scale, form, width, source=None)`): its rows unit-max u8 --
   the row's largest digit 255, every level dense or sparse, a zero an exact zero with no floor -- and the row's maximum its
   fp32 scale. A side's shared scale is the product of its levels' scales, stored factored: each written by the job that
   quantizes its level and multiplied in level order before prefill contractions. The factory refuses an entry its form does not hold
   (negative or non-finite) with one host read a call.
2. <a id="values"></a>THE VALUES ARE RAW BF16, `v_proj`'s output as it is: no scale a token and no normalization. The values are no block.
3. <a id="simplex"></a>Each activation on either side must be nonnegative. Neither side has to sum to one.
   FSLA normalizes once per write head, dividing by the joint mass plus epsilon. The registry's `simplex`
   property describes an activation and only determines the default for a learned gain.
4. The producer folds each enabled gain into the first level's scale of its own read term or the write side.
   Tied levels share the solve and digits. Their scales include their respective gains independently.
   Consumers and the fp64 recurrence receive weighted operands without any gain argument. A caller supplying
   levels directly includes the desired magnitudes in those levels before quantization. Callers must keep
   both scale products (including digit normalization) and intermediate weighted scores within the
   [fp32 range](../precision/formats.md#scale-range). The factory checks only individual entries.
5. <a id="term-factor"></a>THE
   TERM FACTOR r_g is the product of one token's read scales for term g. Prefill forms r_g once per token and term
   and a writer factor once per token and head (including the digits' unit). Carry and intra apply r_g once to
   both partials before adding to the same fp32 planes for that head. The last launch divides once.
   Decode multiplies it into each leaf's [read coefficient](../kernels/decode.md#joint-coefficient), which sums the
   terms before the state is read. In terms of the unweighted contributions,

       y = (sum_g r_g num_g) / (sum_g r_g den_g + eps)

   The sums cover all G terms of one head's read. A zero factor contributes zero. When all G factors are
   zero the output is zero. No step divides by a term factor.

The [training node](../kernels/prefill-backward.md) transports cotangents to weighted floating
levels. Each use has its own destination until the producer combines tied solves. Physical
padding contributes zero. Integer buffers and planning facts are private data.

## Why

Blake (2026-12-21), on decode's term factors: "basicalyl we fold all g into one sum? yeah thats right".

Blake (2026-12-17): "Migrate to precomputed scales and a joint plane, including the affected callers and specs".

Blake (2026-12-15): "I do agree we need to generalize, since per term magnitudes now correctly matter, and I don't think we actually care about the simplex anymore".

Blake (2026-12-15): "I agree gain belongs to term".

Blake (2026-12-15): "per head for simplicity, knowing we may be able to optimize later".

Blake (2026-12-02), on the term factor: "leave it out of the math for now i guess, in the future if we add non normalized we might need to change, but for now
finre".

Blake (2026-11-07): "why cant it just take in keys with their shared scale and per-slot coefficients, queries with
per-slot coefficients and a shared scale too ... and just use them? ... our producers just natively do that form"; (2026-
11-28) "lets just be simple and use raw bf16"; "read side can reject non simplex, and we are locked into only normalized
form".
