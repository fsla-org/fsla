---
id: kernels/carry-execution-tile
spec: Each side re-carves the CTA's box into an execution tile -- the minor loop -- and a major loop over the tiles; skipping happens only in the major loop.
applies-to:
  - "csrc/fsla/src/carry/**"
  - "csrc/fsla/src/common/plan/carry_work.h"
guide: docs/guides/carry-implementation.md
---
## What

The tile grows in the side's density order, from the density tensor alone:

- FREE UP TO THE STEP'S GRANULARITY: the fold's tile is its leaves on M, to 64; the readout's is its readers on M, to 64,
  <a id="readers-together"></a>the `G` read heads of one write head counted together (they read one image).
- <a id="batch-level"></a>A FOLD TILE HOLDS 16 DIGITS OF ONE LEVEL, its BATCH LEVEL, the level a fold step's rows' bytes are loaded
  along ([as built](../../guides/carry-implementation.md#fold-rows)): the fold's free tile takes 16 digits of the first level in
  its order whose extent in the folds' half holds them, then grows in its order, and a box whose folds' half holds 16 digits of
  no level (nor a level's whole width) is not searched. A half under 16 leaves is its one tile, one level's.
- PAST IT, THE TILES ARE THE PAIR WITH THE LEAST BINDING TOTAL: each side's tile is its free tile doubled along its levels,
  within its box and its cap (a doubling halves the tiles and grows each tile's token list by the expected union growth from
  the density tensor), and of every fold tile and readout tile a box admits, the pair whose bound unit's total over the box
  is least is the box's -- the first in order on a tie.
- SKIPPING HAPPENS ONLY IN THE MAJOR LOOP: a tile with no live token in a window is not visited; inside a tile every listed
  token is stepped.

A tensor step's width is chosen for its operands, not tied to the tile ([mma](../../rules/kernels/mma.md)); the steps as built are the
code's ([as built](../../guides/carry-implementation.md#steps)).

<a id="shared-carve"></a>THE TWO FOLD WARPGROUPS SHARE ONE EXECUTION CARVE: a fold tile of two M blocks or more is split by its blocks between
them -- the same token list and B tile, equal steps, each holding its blocks' state, half the box; a tile of one block
splits the major loop, the warpgroups alternating the tiles.

## Why

Blake (2026-11-29): "we need to drop the concept of groups ... the density tells you the average change in the number of
tensor steps per minor loop ... and cant you apply this same heuristic to reaodut, in terms of balencing tokens into its
M=64 granularity"; "if the execution carve is bigger than M, split it across the warpgroups. sure, thats fine. but if its
equal to M, you need to split the major loop and not the execution carve".

Blake (2026-12-09), on a fold tile holding one level at least 16 digits wide, a warp's rows running along it: "your plan looks
good, go do it".

Blake (2026-12-10), on a step's width: "64 column rule is fine to change, the point wasn't being specifically 64 it's about that we
don't need to couple our wgmma execution with the execution tile size".
