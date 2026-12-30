---
id: measurement/verdicts
rule: Report measured wins, losses, parity and uncertainty. Use targeted measurements to isolate regressions before reverting changes.
applies-to:
  - "measure/**"
  - "csrc/fsla/src/**"
enforced-by: review: a verdict and its receipts
guide: docs/guides/measuring.md
---
Any number computed by hand to decide a question becomes a step of the measurement system; a question two mechanisms fit equally stays open until a measurement splits them.

## Good

A slower form's loss is located by a variant that removes one mechanism, and that reading is added to the measurement system.

## Bad

Dropping parity or a loss from a table, or treating an uncertain direction as a win.
