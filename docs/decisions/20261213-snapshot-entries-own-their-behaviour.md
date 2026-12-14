# Snapshot entries own their behaviour, and the snapshot layer imports no backends

**Status**: active
**Date**: 2026-12-13
**Applies to**: stt_server/snapshot.py, stt_server/backends/_mlx_audio.py, stt_server/backends/_mlx_loader.py
**Supersedes**: 20261212-snapshot-layer-imports-no-backends.md
**Superseded by**: none
**Source plan**: docs/dev_plans/20261213-refactor-snapshot-followups.md

## Decision

`stt_server/snapshot.py` uses only the standard library and never imports `stt_server.backends`; `tests/test_backend_registry.py` pins this in a subprocess. Each required-entry class (a subclass of `_Entry`; `RequiredEntry` is `str | _Entry`) owns `validate`, `describe` and `met`, and `describe_required`, `missing_required` and the spec check call those methods. There is no `isinstance` chain over entry types. The Phonon constants live on `NotPhonon`, and the mlx-audio glob, `.npz` fallback and `glob.has_magic` rules live on `SafetensorsWeights`, so a rule about one entry is read in that entry's class. A backend composes its own `required` tuple from the entry types. Mlx-audio facts that backends and the installer share stay in `backends/_mlx_audio.py`.

## Why

The snapshot check runs from `prefetch` and the installer without loading any backend. Three parallel `isinstance` chains in `snapshot.py` meant a new entry type had to be taught to each of them, and their verdicts could drift apart.

## Alternatives rejected

A registry lookup inside `snapshot.py`, and keeping the `isinstance` chains and the Phonon constants as module-level code.

## Consequences

Adding an entry type means adding one class. A test in `tests/test_snapshot_state_space.py` imports every `stt_server` module and fails if an `_Entry` subclass is missing from `RequiredEntry` or lacks its own `describe` and `met`. Backend-specific rules stay in the backend.
