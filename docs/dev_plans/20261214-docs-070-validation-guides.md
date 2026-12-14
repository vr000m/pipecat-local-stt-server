# Task: Clarify the 0.7.0 validation guides

**Status**: Complete
**Component**: Documentation
**Branch**: docs/0.7.0-validation-guides
**Created**: 2026-12-14
**Completed**: 2026-12-14

## Decisions

- Preserve the recorded timing and smoke results. Document the revisions,
  inputs, and comparisons those results cover.
- Match the operator commands and language guidance to the shipped CLI and
  protocol. Keep the existing guide anchors.
- Put guidance on length, detail, and evidence in the contributor guide and
  link to it from the repository's agent instructions.
- Record that PRs #28 and #29 shipped in `v0.7.0`. Track the recorded-speech
  check in the [snapshot follow-up plan](20261213-refactor-snapshot-followups.md#findings).

## Verification

- Passed 168 focused navigation, benchmark, and language tests.
- Checked the launchd recovery recipe's syntax and CLI options, and confirmed
  that the migration example checks the Nano snapshot.
- Verified the 12 Cohere version-floor cases with `python3`, which gives the
  installer tests an interpreter path distinct from the default agent path.
- Preserved the release's benchmark and supervised smoke result rows. Both
  historical plan review markers still validate.
