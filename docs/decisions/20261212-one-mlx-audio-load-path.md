# One mlx-audio load path

**Status**: active
**Date**: 2026-12-12
**Applies to**: stt_server/backends/_mlx_loader.py, stt_server/backends/cohere.py, stt_server/backends/nemotron.py
**Supersedes**: none
**Superseded by**: none
**Source plan**: docs/dev_plans/20261212-feature-cohere-backend-snapshot-check.md

## Decision

Cohere and Nemotron load through `load_checked`. It resolves and checks the snapshot, names the `model_type` to mlx-audio without name hints, loads strictly, and refuses a loaded class that belongs to another mlx-audio package. A weight-load `ValueError` becomes a `ModelInvalidError`.

## Why

mlx-audio's own model guessing can pick the wrong class for a checkpoint, and a lenient load hides missing weights.

## Alternatives rejected

Calling mlx-audio's loader from each backend with its own hints.

## Consequences

A new mlx-audio backend uses `load_checked` and supplies its architecture map. Loader behaviour changes in one place.
