# Each release moves to the latest mlx-audio unless it regresses

**Status**: active
**Date**: 2027-01-01
**Applies to**: pyproject.toml, uv.lock, justfile, stt_server/backends/_mlx_audio.py, stt_server/backends/cohere.py, stt_server/backends/nemotron.py
**Supersedes**: 20261215-extras-share-one-mlx-audio-floor.md
**Superseded by**: none
**Source plan**: docs/dev_plans/20261212-feature-cohere-backend-snapshot-check.md

## Decision

Each release locks the latest mlx-audio and the mlx it resolves to, and raises the minimum in the `nemotron` and `cohere` extras and in `_mlx_audio.py` to match. It stays on the older version if the test suite, the supervised smoke run on each backend, or the dependency benchmark regresses.

Adding a row below at release time is not a change of decision.

| Release | mlx-audio minimum | mlx | Result |
|---|---|---|---|
| 0.7.1 | 0.6.11 | 0.32.5 | Passed |
| 0.7.2 | 0.6.12 | 0.32.5 | Passed |
| 0.8.0 | 0.6.13 | 0.33.0 | Smoke passed. mlx passed the benchmark ([2026-12-27 refresh](../dev_plans/20261227-dependency-refresh-39.md)); mlx-audio was not benchmarked against 0.6.12 |

## Why

The wheel does not include `uv.lock`, so only the minimum makes an install use the version we tested. Sharing it lets this server and the TTS server land on one release.

## Alternatives rejected

Changing only the lockfile. Separate minimums per backend. A new explanation for every bump.

## Consequences

Cohere refuses to start below the minimum. Nemotron does not check, but the installer does. If a version regresses, its row says why we stayed back. Kyutai and Moonshine keep their exact pins.
