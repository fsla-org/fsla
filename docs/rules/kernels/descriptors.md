---
id: kernels/descriptors
rule: Public ops take problem inputs. Descriptors and matchers select compiled arms. Internal plans may organize work within an arm’s validated limits.
applies-to:
  - "csrc/fsla/src/common/plan/**"
  - "hardware/**"
  - "fsla/ops/descriptor.py"
enforced-by: the build (`//csrc/fsla:arms_gen` fails when a contract context reaches no arm); review: a field naming a data property
---

The public op accepts validated problem inputs. Derive the arm and launch envelope from
the declared device and call facts. Keep hardware choices, schedules and plan objects out
of the caller's interface.

A device planner can choose work ownership, tile geometry and addresses from runtime inputs.
For each plan specify its producer and consumers, the publication and last-use edges, the
allocation bound and the inputs and launch assumptions that determine its validity. Test
the legal range, including different choices by neighboring owners. Rebuild or reject a
cached plan when any dependency changes.

## Good

The batched carry planner publishes one private record per writer. A prepared replay uses
those records while its planning inputs, layout, workspace and launch assumptions remain valid.

## Bad

The public op requires callers to construct the kernel's schedule. A replay reuses ranges
after its masks change. A descriptor names an observed density class as a new arm.
