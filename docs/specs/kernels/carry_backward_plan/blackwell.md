---
id: kernels/carry-backward-plan/blackwell
spec: Each backward carry scan consumes its own writer-local geometry, projected token ranges and exact structural destination support.
applies-to:
  - "csrc/fsla/src/carry_backward_plan/**"
  - "csrc/fsla/src/carry_backward_read/**"
  - "csrc/fsla/src/carry_backward_write/**"
  - "csrc/fsla/src/common/plan/carry_backward*.h"
guide: docs/guides/blackwell/carry-backward.md
---

## What

Each [attention pullback](../prefill-backward.md) binds two independent carry scans. The host
orders their visits. A single cooperative planning launch for a scan prices one record per
sequence and writer from its mask presence, density bytes, physical shape, consumer and
storage order. The numerical scan waits for the published workspace before its first read.
Keep the workspace live through that scan. No plan observes the other scan or an earlier call.

Use the forward 4,096-token window, channel share s of 32 below 64 channels and 64 otherwise,
and V equal to the smaller of the aligned leaf count and 32,768/s. All channel slices of
a writer consume the same geometry. Four independent instruction producers feed two twelve-warp
teams. For deposit tile size F, fragment n = min(F,2s), and b = 128/s banks,
there are ceil(V/(bn)) persistent destinations. Four or more destinations use
four deposit streams. Otherwise two streams suffice. Contraction always uses
all four streams. Team t serves stream t and, when present, t+2. The
window's old state is captured before its first update. The image contains s contiguous
BF16 channels and a separate scalar mass word per leaf.

Both scans include the [forward digit-line charge](../carry_plan/blackwell.md#selection)
in box growth. Ascending uses the forward visit prices at the full value width.
Descending uses the channel share and exchanges the two prices because it deposits
read terms and contracts the writer. Its final comparison of local and distributed
tiles uses its own packet, gather and gradient costs.

Ascending replay deposits the writer's values and contracts the entry snapshot with the
output seeds. Preserve the [forward planner](../carry_plan/blackwell.md) deposit geometry,
token order and packet grouping. Reproduce forward state storage transitions at segment
cuts. For descending execution deposit every read term with the signed output seeds and
contract the exit adjoint with the writer's values and weights. Every update of an interval
uses the same issuer. Its signed mass selector gives each bank and token half a separate
column. Only slice zero contributes mass. Preserve signed FP32 adjoints across segments.

The forward launch width bounds each scan. Recheck residency on the scan's compiled arm,
using the same limit of 1.25 times the local wave count. Each cluster contains one, two,
four, eight or sixteen CTAs of a writer and slice. Its logical subgroup can be smaller. Each side partitions the same enclosing rectangle. Publish the old values
and scalar mass directly into the consuming CTA's image. The final receiver acknowledges
reuse only after every reader retires. Separate logical ownership from physical credits.

The cooperative launch uses four warps per CTA. Warp zero owns each assigned writer's
geometry and probability table. All warps cross the grid barrier before generating
projections and contraction support. The launch bound targets six resident blocks per
SM. The occupancy query for the loaded planner sets the actual grid limit.

## Workspace

Let U count writers and K count physical token words of 32 bits. For each masked level
charge its aligned digit width. Charge every read term for a read level present in any
term. Let P be the sum over both sides and Q the sum for the contraction side only. Reserve
U × (256 + 4K(P+Q)) bytes aligned to 128. Check every size and reject an invalid span
before launch. The [workspace allowance](../../interface/execution.md#workspace-allowances)
must cover the fixed payload plus 127 alignment bytes. A larger allowance leaves
the payload unchanged. No allocation depends on density or the selected tile sizes.

Each 256-byte record begins with a carry plan and continues with a scan layout. Records
precede projected words in mask slot order, followed by contraction support. Each present
plane reserves its full width per writer. Extent one may use the original word. Larger
ranges use the OR of their constituent words. A projected range authorizes visiting a
tile. Only structural membership of the target digit authorizes a factor contribution.
Keep padded tokens and digits inactive. Never infer support from the high byte.

## Why

A single physical view of the state can require unnecessary visits when the two directions
are sparse on opposite axes. The traversal can change between scans while each scan keeps
one map for all its windows. Folding a reverse contribution once per term and contracting
one writer list preserves the shared write and value derivatives.

## Irreducible work

Each of the five timing calls has four writers. For depth D and G read terms the input
has 4(G+1)D density bytes. For each present mask level of aligned width L there are
4L(T/32) 32-bit input words. The read and write columns below give bytes for one
pass over those planes. The read scan publishes exact support of the read planes and
the write scan publishes exact support of the write planes, the same byte counts.
Every call emits four records. The record span is 1,024 bytes including alignment.

| Cell | T | Density bytes | Read bytes | Write bytes |
| --- | ---: | ---: | ---: | ---: |
| Dense depth 4, seed 7430 | 16,384 | 80 | 0 | 0 |
| Alternating depth 4, seed 7430 | 16,384 | 80 | 1,048,576 | 262,144 |
| Alternating depth 3, seed 7605 | 8,256 | 60 | 264,192 | 132,096 |
| Alternating depth 4, seed 7401 | 65,536 | 80 | 4,194,304 | 1,048,576 |
| Alternating depth 2, seed 11 | 65,536 | 16 | 8,388,608 | 8,388,608 |

Each writer's projected output depends on its chosen extents. For extent e greater
than one the plane contributes LT/(32e) reductions of e words by bitwise OR and one
32-bit store per reduction. Extent one aliases the source. No tensor FLOPs, floating
point reductions, state pages or gradient data are required.
