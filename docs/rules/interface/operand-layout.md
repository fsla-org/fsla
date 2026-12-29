---
id: interface/operand-layout
rule: Design each operand's layout across its writer and readers. Require only the alignment and strides their accesses need, write directly into compatible destinations and account for every data movement.
applies-to:
  - "csrc/fsla/**"
  - "fsla/**"
  - "hardware/kernels/**"
  - "tests/integration/**"
enforced-by: review: the access pattern, allocation lifetime and number of traversals depend on the caller and the selected kernel
---
Trace each changed operand through a real call, including the next consumer.

- **Define the contract.** Distinguish logical dimensions, stored dimensions and tile sizes. Identify
  dtype, device, effective address after slicing, byte strides, accessible extent, permitted aliases,
  lifetime and stream ordering. Name the writer responsible for neutral padding.
- **Justify restrictions.** Derive alignment, pitch and bounds from actual loads, stores and descriptors.
  Check each block origin. A contiguous view can start at a misaligned offset. A gap between sequences
  can be legal. Constrain an unused stride only if the implementation actually encodes or uses it.
- **Design the destination first.** Give independent writers disjoint slices of the consumer's buffer
  where possible. Preserve compatible strides. Check whether a reshape or flatten copies and whether
  a small result keeps a larger allocation alive.
- **Assign preparation to one owner.** Reject unsupported inputs at the responsible boundary before
  mutation. Raw ops require ready operands. For supported layout preparation, share the decision
  between execution and memory estimation. Justify each cast, pack, fill or copy and its placement
  inside or outside the head and token loops.
- **Own each constraint once.** The component defining a constraint supplies its validation to
  callers that need it earlier. Check before dependent allocations and mutation where possible.
- **Define each allocation's lifetime.** Name its owner and last consumer. Failed preparation
  must leave no newly published persistent buffers. Protect storage across stream handoffs.
  Keep cold capture allocations private to the graph. Use the operand device for each call
  even when a different device is current.
- **Count peak storage and total traffic separately.** Track the bytes read and written per operation,
  its repetition count and how long its buffers stay live. Measure the complete path before claiming
  an end-to-end speedup from a kernel change.

Test the affected boundaries independently. Exercise multiple sequences, offset and pitched views,
head and token cuts, singleton dimensions and a partial last tile where applicable. Check values,
state and untouched neighboring slices. Cover both direct execution and refusal. For graph paths,
replay with changed inputs and check for copy kernels as well as explicit memory transfers.

## Good

A token slice preserves the distance between sequence starts. The producer reads it directly when
the pitch and effective base permit it. The planner accounts for packing a later sequence if its
start is misaligned. Readout writes logical rows into the destination the projection consumes.

## Bad

A wrapper packs the same 4 MiB slice for each of eight head blocks. The review reports only the
4 MiB temporary and misses 32 MiB of writes plus the source reads. A single packed sequence is
the only test.
