---
id: kernels/window
spec: The window W is per-card configuration the prefill launch function derives from the device's facts, global to every kernel of a call; it is not a data size.
applies-to:
  - "fsla/ops/window.py"
  - "csrc/fsla/src/carry/blackwell/arms.bzl"
  - "csrc/fsla/src/carry_plan/blackwell/arms.bzl"
  - "csrc/fsla/src/common/plan/prefill_arms.h"
---
## What

A call's token axis is cut into windows of W tokens, global to every box and every kernel: the carry reads each window's
state for each term of the read and folds its writes, the intra takes the pairs inside one window. W sets how many tokens share a
window's fixed work (the hand-off of the state into the image, the staging of the next window's inputs, the barriers); a
card with more shared memory amortizes it over more tokens. <a id="w-is-the-matchers"></a>W is the matcher's: a compiled form parameter it selects, never a constant the kernels read from the generated hardware header. The prefill implementation's
launch function derives it from the device's facts as it derives the arm; it is no registry fact and no build trait. The
card reports it to Python from the same function (`fsla.ops.window.window_of`), and Python reads no window to shape a call.
The Blackwell matcher selects 4,096 tokens on an admitted card that fits the full carry envelope: four PAGES,
a page the 1,024 tokens whose 32 mask words a warp's 32 lanes hold (`CarryLayout::kPage`). A window is a whole number
of pages and no kernel depends on how many. The host planner exposes this choice before a kernel runs.
<a id="compiled-form"></a>W is a parameter of the compiled form, so another card may take another W; it moves with the
card's tensor rates, since the window balances the carry against the intra.

## Why

Blake (2026-11-23): "why? shouldnt the matchers be mapping the hardware facts etc to the arm with the correct window. where
else would we derive window".

Blake (2026-12-02): "A compiled form parameter so a future card can use another W ... window
will at least change based on tensor rates because the point of window is balence between carry and intra"; "W is chosen by the matcher" yes.

Blake (2026-12-19), on the window as a template value: "yeah we should just have ti be a template, target 4096, 2048 can be
used later to see".
