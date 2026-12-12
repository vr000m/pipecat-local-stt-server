# Task: Clarify testing, benchmarks, and backend selection

**Status**: Complete
**Component**: Documentation
**Branch**: feat/cohere-backend
**Created**: 2026-12-11
**Completed**: 2026-12-11

## Decisions

- Keep check selection, commands, prerequisites, and operator-facing outcomes in
  [Testing](../testing.md). Move runner internals to a smoke harness reference.
- Give runnable benchmarks and recorded measurements a shared guide. Keep the
  Cohere latency and memory data from `59e72d0`, and identify which metrics and
  procedures apply to each benchmark.
- Keep the backend selection table brief. Use backend profiles for decode
  behaviour and model trade-offs, and shared sections for model pins and cache
  management. Correct the Kyutai install path and Cohere's server buffer limit.
- Preserve existing heading links with forwarding anchors, and update links
  from the README and adjacent guides to point to the new sections.

## Verification

- Preserved existing anchors, timing table rows, and runner details against
  `59e72d0`. Bash syntax and documented CLI options checked.
- Documentation, installer recipe, benchmark, Cohere, and registry tests
  passed (468 tests). Ruff formatting and lint checks passed.
- An in-process check confirmed that both append formats accept 300 s and
  reject overflow. No live models or LaunchAgents were exercised.
