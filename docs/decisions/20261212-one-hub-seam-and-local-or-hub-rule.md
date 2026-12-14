# One Hub download seam and one local-or-Hub rule

**Status**: superseded
**Date**: 2026-12-12
**Applies to**: stt_server/_hub.py, stt_server/prefetch.py, stt_server/backends/__init__.py, stt_server/backends/_mlx_loader.py, stt_server/backends/mlx_whisper.py
**Supersedes**: none
**Superseded by**: 20261213-one-hub-seam-and-one-resolve-function.md
**Source plan**: docs/dev_plans/20261212-feature-cohere-backend-snapshot-check.md

## Decision

`stt_server/_hub.py` holds the only call to `huggingface_hub.snapshot_download`. `backends.model_is_local` is the only choice between a local directory and a Hub id. A pinned default id never resolves to a same-named directory in the working directory; a local checkpoint is passed as `./<dir>`. Kyutai's per-file `hf_hub_download` and the `HfApi` listing in `prefetch.py` sit outside the seam.

## Why

Each caller used to build its own download options and its own local-or-Hub test. A directory named like a pinned default could then replace the pinned snapshot.

## Alternatives rejected

Letting each backend call the Hub itself, and treating any existing path as local.

## Consequences

A download option is defined once. A new snapshot backend calls `_hub.snapshot_download` and `model_is_local`. Kyutai's second seam is a known follow-up.
