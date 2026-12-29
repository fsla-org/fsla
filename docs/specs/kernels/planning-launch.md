---
id: kernels/planning-launch
spec: One cooperative launch per call chooses each writer's boxes and execution tiles and publishes the per-level range words to the dependent carry.
applies-to:
  - "fsla/ops/carry_plan.py"
  - "csrc/fsla/src/carry_plan/**"
---
## What

One batched cooperative launch chooses each writer’s [boxes](carry.md#cost-model) and each side's execution tile.
<a id="plan-record"></a>The planner writes those choices and their storage layout to the op's private workspace.
Range writers use the published record to reduce the masks for exactly those ranges. The
[Blackwell policy](carry_plan/blackwell.md) selects the geometry on device.
Every CTA lets the carry launch at its entry. The carry launches dependent on it (programmatic dependent launch), its prologue before its wait, and its supply
consumes the plan, ANDing one range word a masked level a (tile, window) into the tile's list words. There is no pass keyed
by the tile and no line a tile. A mask bit of 0 is the caller's guarantee that the entry's row is zero and a 1 guarantees
nothing: the launch reads no row to decide what to skip. The workspace's layout is the implementation's
(`csrc/fsla/src/carry_plan/<family>/`, [families](families.md)); the Blackwell planning launch is available independently of carry.
<a id="arms"></a>THE PLANNING LAUNCH'S LEVELS ARE GENERATED PER-ARM COMPILATION UNITS, like decode's: one arm a unit ([decode](decode.md#arm)).
<a id="distributed-search"></a>The implementation may distribute selection across CTAs. All ranges of one writer use its published result.

## Why

Blake (2026-12-13): "Ok as a starting heuristic as long as implement generically, we could evenet the kenrel accept different hueksrics as template params, that we can switch later".

Blake (2026-11-29): "if it turns out the best mask form is the one i am biased towards, just pick it"; "for mask, i recall
saying we are either choosing between no mask pass, or per level mask pass, both of which supply will consume and convert
into tokens and async loads for the other warpgroups to consume".

Blake (2026-12-02), on the search in one CTA: "i am not tied to that, if we can make it distributed across sms that will be
even better"; on the levels as per-arm compilation units, "T249 sounds fine".
