---
id: kernels/carry-execution-tile
spec: Each side re-carves the CTA's box into an execution tile -- the minor loop -- and a major loop over the tiles; skipping happens only in the major loop.
applies-to:
  - "csrc/fsla/src/carry/**"
  - "csrc/fsla/src/common/plan/carry_work.h"
---
## What

The tile grows in the side's density order, from the density tensor alone:

- FREE UP TO THE STEP'S GRANULARITY: the fold's tile is its leaves on M, to 64; the readout's is its readers on M, to 64,
  <a id="readers-together"></a>the `G` read heads of one write head counted together (they read one image).
- PAST IT, THE TILES ARE THE PAIR WITH THE LEAST BINDING TOTAL: each side's tile is its free tile doubled along its levels,
  within its box and its cap (a doubling halves the tiles and grows each tile's token list by the expected union growth from
  the density tensor), and of every fold tile and readout tile a box admits, the pair whose bound unit's total over the box
  is least is the box's -- the first in order on a tie. The search prices every pair at once, a thread a pair (the code's
  form, not this rule's; Blake, 2026-12-06: "the code should implemet designs properly using the primtives and principles of
  gpus").
- SKIPPING HAPPENS ONLY IN THE MAJOR LOOP: a tile with no live token in a window is not visited; inside a tile every listed
  token is stepped.

A step is never wider than the tile: a fold step is the tile's 64 leaves (M) by `d_v` channels (N) by 16 tokens (K); a
readout step is 64 readers (M) by the image's channels (N) by 16 leaves (K). No tensor step is wider than 64 columns.

<a id="shared-carve"></a>THE TWO FOLD WARPGROUPS SHARE ONE EXECUTION CARVE: a fold tile of two M blocks or more is split by its blocks between
them -- the same token list and B tile, equal steps, each holding its blocks' state, half the box; a tile of one block
splits the major loop, the warpgroups alternating the tiles.

## Why

Blake (2026-11-29): "we need to drop the concept of groups ... the density tells you the average change in the number of
tensor steps per minor loop ... and cant you apply this same heuristic to reaodut, in terms of balencing tokens into its
M=64 granularity"; "if the execution carve is bigger than M, split it across the warpgroups. sure, thats fine. but if its
equal to M, you need to split the major loop and not the execution carve".
