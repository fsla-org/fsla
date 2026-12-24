---
id: testing/current-contract
rule: Test the current contract. Remove tests whose sole purpose is to remember a retired API, spelling or implementation.
applies-to:
  - "**"
enforced-by: review: every assertion protects a property of supported behavior
---
## Good

Assert the public signature and the semantics of its arguments. Test invalid inputs when the contract
requires a particular refusal. Keep regression cases that exercise a supported path and expose a real
failure, such as a state update before validation completes.

## Bad

Keep a list of deleted names and check that each remains absent. Call an obsolete interface solely to
check that it raises. When removing a feature, delete those tests and any fixtures used only by them.
