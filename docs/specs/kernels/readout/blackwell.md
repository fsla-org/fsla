---
id: kernels/readout/blackwell
spec: One Blackwell CTA an SM takes an even share of the call's joint rows; eight identical warps copy runs of rows through shared memory, normalize each by its mass and store it in BF16 from registers.
applies-to:
  - "fsla/ops/readout.py"
  - "csrc/fsla/src/readout/blackwell/**"
guide: docs/guides/blackwell/readout.md
---
## What

The [readout contract](../intra.md#readout) fixes the operands, the arithmetic and the output. On `sm_100a` a CTA occupies one
SM. A PLANE is one write head of one sequence. A ROW is one token of a plane: its `d_v` numerators, its mass and its `d_v`
outputs. A RUN is consecutive rows of one plane, the unit a warp copies and works on: the most whole groups of 16 tokens whose
numerators fit 8,192 bytes, 32 tokens at 64 channels and 16 at 128. A plane's last run may be shorter.

The planes hold every term's sums, each already times its factor, so nothing here depends on `G` or on the routing.

### Ownership

The call's runs lie on a line, plane after plane, tokens in order. The launch has a CTA for each of the card's SMs, and never
more CTAs than runs. It cuts the line evenly, and a CTA owns one stretch. The cut is arithmetic on the CTA's index: no CTA asks
for work, and none waits on another. CTAs write disjoint rows.

### Roles

| CTA warps | Owned work | Why warps of its own |
| --- | --- | --- |
| 0–7 | Each warp takes every eighth run of the CTA's stretch, copies the run, normalizes its rows and stores them. | A second worker per sub-partition can issue while its peer waits. Each warp owns its slots and their completion barriers. |

### A run

1. **Copy.** One lane issues two bulk copies into a free slot of the warp's ring, the run's numerators and its masses. Both are
   contiguous in the head-major planes, and both complete one barrier.
2. **Normalize.** The warp works on its oldest landed run while later ones are in flight. A lane takes 8 consecutive channels of
   a row, and the warp's 32 lanes 32 such pieces in order. The lane adds eps to its row's mass, takes the reciprocal once,
   rounded to nearest, and multiplies its 8 numerators by it in FP32.
3. **Store.** The lane rounds the 8 products to BF16 and stores them as one 16-byte store at their place in the token-major
   output. A lane past the run's last piece or the destination's logical length stores nothing.

### Destination

The input planes have physical length T. The writable BF16 view has shape `[B, L, H, d_v]` with
`T - 64 < L <= T`. A packed standalone result uses L = T. The layer can bind a slice of a packed
parent. Its base includes the slice origin and must be 16-byte aligned. Channels and heads are
consecutive. The token stride spans at least H whole heads and the batch stride at least L whole
token strides. Only axes with multiple entries constrain their strides. When L is one, a batch
stride need only span at least H whole heads. The address span, including any gaps, must fit without overflow
and be disjoint from both inputs. Each call receives only its local view and physical planes.

Both native Readout entries require epsilon in the positive normal FP32 range and its FP32
conversion strictly below 2^103. Adding 2^103 to the largest finite FP32 mass reaches the
overflow midpoint and rounds to infinity. Both entries reject an unsafe epsilon before launch.
The Python binding uses `READOUT_EPS` for every call, including a row of zero mass.

There is no tensor step and no reduction.

### Hand-offs

- The planes whole: the stream's order. The kernel is launched after the intra, not dependent on it.
- A run landed: its slot's transaction barrier, waited for by the warp that issued it alone.
- A slot free: the warp's own last load from it.

### Shared memory

| Tenant | Size | Decided by |
| --- | --- | --- |
| The slots, the same number a warp, as many as fit | 9,216 bytes each: 8,192 of numerators and 1,024 of masses, the most a run holds, at 8 channels | Compile time |
| A barrier a slot | 8 bytes each | Compile time |

### Arms

One arm. The value width, the tokens, the write heads and the batch are run time: none of them shapes a register or a tile.
A call that is not whole 64-token tiles, or whose `d_v` is not a multiple of 8 up to 128, is
[refused by name](../../interface/two-contracts.md).

### Cost as it scales

The bytes, and so the time, are linear in the write heads and the tokens and nearly so in `d_v`. A call of fewer runs than SMs
leaves SMs idle. At a `d_v` under 16 a store covers part of a 32-byte sector, whose other half is the next write head's.

### Architecture features

- Bulk copies from global to shared memory, completing a transaction barrier by their bytes.
- The reciprocal's approximation, corrected to nearest with fused multiply-adds. For a denominator at least
  `2^126`, readout and decode scale the input and use the original denominator for rounding, including subnormal results.
- Packed FP32 to BF16 rounding, and 16-byte stores from registers.

### Irreducible work

Each cell has 64 value channels. It is all memory: each plane read once and the output written once,
`B H_w T (4 d_v + 4 + 2 d_v)` bytes, 388 a row at 64 channels.

| Cell | Rows | Numerator bytes | Mass bytes | Output bytes | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 65,536 tokens, four write heads, 30518 | 262,144 | 67,108,864 | 1,048,576 | 33,554,432 | 101,711,872 |
| 65,536 tokens, one write head, 30517 | 65,536 | 16,777,216 | 262,144 | 8,388,608 | 25,427,968 |
| 65,536 tokens, sixteen write heads, 7526 | 1,048,576 | 268,435,456 | 4,194,304 | 134,217,728 | 406,847,488 |
| 65,536 tokens, sixty-four write heads, 7527 | 4,194,304 | 1,073,741,824 | 16,777,216 | 536,870,912 | 1,627,389,952 |
| 4,096 tokens, four write heads, 7516 | 16,384 | 4,194,304 | 65,536 | 2,097,152 | 6,356,992 |
| 1,048,576 tokens, four write heads, 7516 | 4,194,304 | 1,073,741,824 | 16,777,216 | 536,870,912 | 1,627,389,952 |

A row takes one add, one reciprocal and `d_v` multiplies. No tensor contraction and no reduction is required.

## Why

Blake (2026-12-17): "Migrate to precomputed scales and a joint plane, including the affected callers and specs".

Blake (2026-12-02), on the readout as its own kernel after the intra: "One small final kernel" is ok.

Blake (2026-12-21), on where an operand from global memory waits: "you should be pipelining in smem unless you are going to
reuse the operand for a lot of compuation, e.g. directly in registers or moving it into tmem for many steps, so the relative
latency is low".

Blake (2026-12-21), on one CTA an SM with the rows split evenly by arithmetic and no work queue: "ok"; on four identical warps
that each copy, normalize and store their own rows: "ok"; on bulk copies into shared memory and BF16 stores straight from
registers: "ok"; on one arm, the value width, the tokens, the write heads and the batch at run time: "ok".

Blake (2026-12-21), on the last arithmetic, eps, the reciprocal, the multiply and the rounding, as code decode's finish
shares: "ok thats fine".
