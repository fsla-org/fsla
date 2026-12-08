---
id: testing/tiers
rule: Every test is in tests/unit, tests/integration or tests/oracle, or under measure/; a tier's non-test modules are its support code; runs are scoped, never a bare tests/.
applies-to:
  - "tests/**"
  - "measure/**"
enforced-by: //:lint_standards (check_tests_tier_directories)
---
A check that does not run the code under test is a lint and lives in tools/lint/.

## Good

`bazel test //... --build_tests_only --test_tag_filters=oracle` (a tier is its tests' tag, `tests/tier.bzl`'s `TIERS`), or one file's target.

## Bad

A tests/carry_campaign/ directory; `pytest tests/`.
