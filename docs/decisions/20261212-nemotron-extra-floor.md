# The Nemotron extra's floor is the oldest mlx-audio that loads every format it serves

**Status**: superseded
**Date**: 2026-12-12
**Applies to**: pyproject.toml, stt_server/backends/nemotron.py, stt_server/backends/_mlx_audio.py, stt_server/backends/cohere.py
**Supersedes**: none
**Superseded by**: 20261215-extras-share-one-mlx-audio-floor.md
**Source plan**: docs/dev_plans/20261212-feature-cohere-backend-snapshot-check.md

## Decision

The `nemotron` extra requires `mlx-audio>=0.5.9`, the first release that maps `nemotron_asr_streaming` onto `nemotron_asr`. The check and the load share one `NEMOTRON_ARCHITECTURES` list. Nemotron has no run-time version check, and a test pins the floor in `pyproject.toml`. Cohere keeps its floor of 0.6.10 and its run-time check.

## Why

A run-time gate made the check depend on the installed version and needed a test fixture to override it. The floor states the requirement where the dependency is declared. It comes from reading the 0.5.8 and 0.5.9 wheels, and every recorded run used 0.6.10.

## Alternatives rejected

A run-time `nemotron_streaming_loadable()` gate.

## Consequences

In a shared venv below 0.5.9, `prefetch --check` can accept a streaming Nemotron snapshot that serving cannot load. That gap is accepted. A change to the supported formats raises the floor in the same commit.
