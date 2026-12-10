---
id: interface/strict-kernel-boundary
rule: The producer alone pads, each level width to its aligned width; a kernel accepts only its descriptor's strict shape -- aligned level widths and the caller's `d_v` -- and refuses the rest by name, and tests prove both boundaries.
applies-to:
  - "csrc/fsla/fsla_api.cpp"
  - "tests/**"
enforced-by: review: whether a kernel entry takes a logical width is read at the change
---
## Good

The producer's tests prove its aligned output equal to the oracle at the logical widths (`tests/integration/test_padding_seam.py`); a kernel-boundary test calls the launch surface with an unaligned level width and asserts the refusal.

## Bad

A kernel entry takes a logical level width and masks the digits past it itself; values padded in memory before a kernel's call.
