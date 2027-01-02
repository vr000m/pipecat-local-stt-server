# The nemotron and cohere extras share one mlx-audio floor, the release the lock uses

**Status**: superseded
**Date**: 2026-12-15
**Applies to**: pyproject.toml, justfile, stt_server/backends/_mlx_audio.py, stt_server/backends/cohere.py, stt_server/backends/nemotron.py
**Supersedes**: 20261212-nemotron-extra-floor.md
**Superseded by**: 20270101-release-on-latest-mlx-audio.md
**Source plan**: docs/dev_plans/20261212-feature-cohere-backend-snapshot-check.md

## Decision

Both mlx-audio extras require `mlx-audio>=0.6.12`, and `COHERE_MIN_MLX_AUDIO` is `(0, 6, 12)`. The floor rises to the release recorded in `uv.lock` and used for the last supervised smoke run. Nemotron still has no run-time version check, and Cohere keeps its check.

## Why

`uv.lock` is not part of the wheel, so a lock bump alone does not change which mlx-audio an installed server resolves. A consumer that also installs the TTS server needs both to land on one release. A shared floor makes an install resolve at least the version we tested. 0.7.1 and 0.7.2 have no dev plan of their own: they were decided in conversation, and the source plan named above is the one behind the record this replaces.

## Alternatives rejected

Lock-only release, leaving the consumer to pin mlx-audio itself. Raising only the Cohere floor.

## Consequences

Nemotron users on mlx-audio 0.5.9 to 0.6.11 should run `uv sync --extra nemotron --inexact`: an old venv keeps serving Nemotron, but the installer refuses a non-default interpreter that holds one. Cohere on 0.6.11 or older now fails at start (the installer syncs it instead), where 0.6.10 and later carry `cohere_asr_v2`, because the extra and the run-time check share one floor (a test enforces this). The 0.5.9 mapping fact in the superseded record still holds as history. A later release can lower the floor again only by superseding this record.
