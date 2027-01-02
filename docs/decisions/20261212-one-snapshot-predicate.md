# One snapshot predicate for the cache check and serving

**Status**: active
**Date**: 2026-12-12
**Applies to**: stt_server/snapshot.py, stt_server/prefetch.py, stt_server/backends/_mlx_loader.py, stt_server/backends/mlx_whisper.py, stt_server/backends/parakeet.py, stt_server/backends/nemotron.py, stt_server/backends/cohere.py, stt_server/backends/tinyasr.py
**Supersedes**: none
**Superseded by**: none
**Source plan**: docs/dev_plans/20261212-feature-cohere-backend-snapshot-check.md

## Decision

`prefetch --check` and the load of MLX Whisper, Parakeet, Nemotron, Cohere and TinyASR decide completeness with one function, `snapshot.missing_required`, fed the backend's own `SnapshotSpec.required` through `resolve_checked`. Kyutai and Moonshine fetch named files and do not use it.

## Why

Before this, serving could load a snapshot that the cache check called incomplete, and the reverse. One predicate means the two answers cannot differ.

## Alternatives rejected

A separate check in each caller. That is how the two drifted.

## Consequences

A new snapshot backend declares a `required` tuple and loads through `resolve_checked`. A change to what counts as complete is made in `snapshot.py` or in the backend's tuple, never in a caller.
