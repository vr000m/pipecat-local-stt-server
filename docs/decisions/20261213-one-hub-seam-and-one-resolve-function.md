# One Hub download seam, one local-or-Hub rule and one resolve function

**Status**: active
**Date**: 2026-12-13
**Applies to**: stt_server/_hub.py, stt_server/prefetch.py, stt_server/snapshot.py, stt_server/backends/__init__.py, stt_server/backends/_mlx_loader.py, stt_server/backends/mlx_whisper.py, stt_server/backends/kyutai.py, stt_server/backends/tinyasr.py
**Supersedes**: 20261212-one-hub-seam-and-local-or-hub-rule.md
**Superseded by**: none
**Source plan**: docs/dev_plans/20261213-refactor-snapshot-followups.md

## Decision

`stt_server/_hub.py` holds every Hub download call: `snapshot_download` for a snapshot and `file_download` for one file (Kyutai's four files). Only `_hub.py` imports `hf_hub_download`. `backends.model_is_local(model, backend)` is the only choice between a local directory and a Hub id. `backends._mlx_loader.resolve_snapshot(spec, *, backend)` is the one resolve function, keyed on `repo_id`: `prefetch --check`, prefetch's fetch and serving all call it, and `SnapshotSpec` has no `local_path`. A pinned default id never resolves to a same-named directory in the working directory; a local checkpoint is passed as `./<dir>`. The `HfApi` listing in `prefetch.py` stays outside the seam.

## Why

Each caller used to build its own download options and its own local-or-Hub test, and two channels (`local_path` and `repo_id`) could disagree, so `prefetch --check` and serving could give different answers.

## Alternatives rejected

Letting each backend call the Hub itself, and keeping `SnapshotSpec.local_path` as a second channel.

## Consequences

A download option is defined once. A new snapshot backend calls `_hub.snapshot_download` and `model_is_local` and resolves through `resolve_snapshot`. A test in `tests/test_kyutai_backend.py` fails if any `stt_server` file other than `_hub.py` mentions `hf_hub_download`.
