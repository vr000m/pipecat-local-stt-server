# The snapshot layer imports nothing from the backends

**Status**: superseded
**Date**: 2026-12-12
**Applies to**: stt_server/snapshot.py, stt_server/backends/_mlx_audio.py
**Supersedes**: none
**Superseded by**: 20261213-snapshot-entries-own-their-behaviour.md
**Source plan**: docs/dev_plans/20261212-feature-cohere-backend-snapshot-check.md

## Decision

`stt_server/snapshot.py` uses only the standard library and never imports `stt_server.backends`. A backend composes its own `required` tuple from the entry types. Mlx-audio facts that backends and the installer probe share live in `backends/_mlx_audio.py`. A test pins the import rule.

## Why

The snapshot check runs from `prefetch` and the installer without loading any backend. A back-import made the layer depend on the registry it serves.

## Alternatives rejected

A registry lookup inside `snapshot.py`.

## Consequences

Backend-specific rules stay in the backend. The Phonon constants still live in `snapshot.py`; moving them behind the entries is a deferred tidy-up.
