# Task: Cohere Transcribe 2 backend and the shared snapshot check (retroactive)

**Status**: Shipped
**Component**: ASR Backends
**Plan format**: 2
**Assigned to**: Varun Singh
**Priority**: High
**Branch**: feat/cohere-backend
**Created**: 2026-12-12
**Completed**: 2026-12-12

## Objective

Record what PR #28 carries for release 0.7.0 (tagged after the PR merges): the Cohere Transcribe 2 backend, one snapshot completeness check shared by `prefetch --check` and serving, one mlx-audio load path, one decode-stream lifecycle, and the supervised smoke harness changes. This plan is retroactive: it records work already on the branch so its decisions can be promoted to `docs/decisions/`. The one change it adds is the Nemotron floor decision (see Architecture Decisions), committed with this plan.

## Context

The branch started as a Cohere backend. Eight review-gauntlet rounds then found that serving could load a snapshot that `prefetch --check` called incomplete, and that each backend cancelled and loaded in its own way. The fixes converged on shared modules (`stt_server/snapshot.py`, `stt_server/_hub.py`, `stt_server/backends/_mlx_loader.py`, `stt_server/backends/_thread_util.py`). No plan was written at the start, so the ADR tooling had nothing to read. The loop stopped after round 8 on the seam tripwire; the remaining findings were fixed by hand in `097829f`. The phases below are themes of the final state, not commit boundaries: Phase 1's Cohere backend imports from the Phase 2 and Phase 3 modules, and those two share `_thread_util.py` and `parakeet.py`.

## Requirements

- For the four snapshot backends (MLX Whisper, Parakeet, Nemotron, Cohere), a model snapshot that `prefetch --check` reports cached must load, and one it reports incomplete must not load (`ModelInvalidError`). Kyutai and Moonshine fetch named files and are outside this rule.
- A pinned default model id always resolves to its pinned Hub snapshot for the snapshot backends, even when a same-named directory exists in the working directory.
- Every mlx-audio backend loads through one path that names the architecture, loads strictly and refuses a class from another package.
- A decode cancelled before it is granted its slot never reads audio. A cancelled decode emits no events and keeps no buffer.
- Cohere audio stays in memory and is never written to disk (`cohere.py` uses no temporary file; the test checks the float32-array hand-off, not the absence of file writes).
- The smoke harness never blocks on a child's output past its deadline.

## Review Focus

- The snapshot predicate (`stt_server/snapshot.py`) must model what each loader opens, and nothing else.
- The cancel contract in `BufferedDecodeStream`: no audio read outside a granted decode slot.
- Any code that picks a local directory over a Hub snapshot.

## Implementation Checklist

Retroactive: each phase lists what shipped. Nothing here is to be run again by `/conduct`.

### Phase 1: Cohere backend

**Impl files:** `stt_server/backends/cohere.py, stt_server/backends/__init__.py, stt_server/backends/_mlx_audio.py, scripts/install_stt_agent.sh, scripts/render_stt_plist.py, justfile, pyproject.toml, uv.lock`
**Test files:** `tests/test_cohere_backend.py, tests/test_install_migration.py, tests/test_justfile_recipes.py, tests/test_render_stt_plist.py`
**Test command:** `PYTHONPATH=. python -m pytest -q -p no:cacheprovider tests/test_cohere_backend.py tests/test_install_migration.py tests/test_justfile_recipes.py tests/test_render_stt_plist.py`

- `--backend cohere` through mlx-audio 0.6.10 or later, both pinned checkpoints, language handling, transcript mode.
- The installer holds the canonical port 10065 (`scripts/install_stt_agent.sh`); the justfile and plist renderer know the backend and its transcript mode.
- `pyproject.toml` and `uv.lock` carry the `cohere` extra and its conflict entry with `kyutai`.

### Phase 2: Snapshot check and load path

**Impl files:** `stt_server/snapshot.py, stt_server/_hub.py, stt_server/prefetch.py, stt_server/backends/_mlx_loader.py, stt_server/backends/nemotron.py, stt_server/backends/mlx_whisper.py, stt_server/backends/parakeet.py, pyproject.toml, uv.lock`
**Test files:** `tests/test_snapshot_state_space.py, tests/test_mlx_loader.py, tests/test_prefetch_cli.py, tests/_fake_mlx_loader.py, tests/test_nemotron_backend.py, tests/test_mlx_whisper_backend.py`
**Test command:** `PYTHONPATH=. python -m pytest -q -p no:cacheprovider tests/test_snapshot_state_space.py tests/test_mlx_loader.py tests/test_prefetch_cli.py tests/test_nemotron_backend.py tests/test_mlx_whisper_backend.py`

- One completeness predicate over typed `required` entries, shared by the cache check and serving.
- One Hub seam and one local-or-Hub rule.
- `load_checked` and `resolve_checked` for the four snapshot backends; the Nemotron floor of `mlx-audio>=0.5.9` in `pyproject.toml` and `uv.lock`.

### Phase 3: One decode-stream lifecycle

**Impl files:** `stt_server/backends/_thread_util.py, stt_server/backends/kyutai.py, stt_server/backends/moonshine.py, stt_server/backends/parakeet.py, stt_server/backends/cohere.py, stt_server/backends/mlx_whisper.py, stt_server/backends/nemotron.py`
**Test files:** `tests/test_decode_guard.py, tests/test_kyutai_backend.py, tests/test_parakeet_backend.py`
**Test command:** `PYTHONPATH=. python -m pytest -q -p no:cacheprovider tests/test_decode_guard.py tests/test_kyutai_backend.py tests/test_parakeet_backend.py`

- `BufferedDecodeStream` for all six decode streams; Parakeet evaluates its weights on the loading thread.

### Phase 4: Smoke harness

**Impl files:** `scripts/smoke_supervised.py`
**Test files:** `tests/test_smoke_runner.py, tests/test_supervised_cli.py`
**Test command:** `PYTHONPATH=. python -m pytest -q -p no:cacheprovider tests/test_smoke_runner.py tests/test_supervised_cli.py`

- One bounded line reader for every read of a child's output; S9 waits for the warm-up marker and drains without waiting for EOF.

## Technical Specifications

### Files to Modify
- `stt_server/snapshot.py` - the predicate, entry types and file-state classification.
- `stt_server/backends/_mlx_loader.py` - `resolve_checked` and `load_checked`.
- `stt_server/backends/_thread_util.py` - `BufferedDecodeStream`, `decode_slot`, `materialize_parameters`.
- `scripts/smoke_supervised.py` - bounded child-pipe reads.

### New Files to Create
- `stt_server/backends/cohere.py`, `stt_server/_hub.py`, `stt_server/backends/_mlx_audio.py` (shipped).

### Architecture Decisions

- **One snapshot predicate for the cache check and serving.** `prefetch --check` and the load of the four snapshot backends (MLX Whisper, Parakeet, Nemotron, Cohere) call `snapshot.missing_required` with the backend's own `SnapshotSpec.required`, through `resolve_checked`. The two cannot disagree. Kyutai and Moonshine fetch named files and never call the predicate. The predicate models the files each loader opens (its glob, its precedence, its optional files) at the level of names and JSON shape, never tensor contents.
- **One Hub seam and one local-or-Hub rule.** `stt_server/_hub.py` is the only `snapshot_download` call, and the snapshot backends use it. Kyutai's serving path calls `hf_hub_download` per file, and `prefetch.py` uses `HfApi` for its listing; neither goes through the seam. `backends.model_is_local` is the only decision between a local directory and a Hub id. A pinned default id never resolves to a same-named directory in the working directory; pass `./<dir>` for a local checkpoint.
- **One mlx-audio load path.** `load_checked` resolves and checks the snapshot, names the `model_type` to mlx-audio with no name hints, loads strictly, and refuses a loaded class from another mlx-audio package. A weight-load `ValueError` is a `ModelInvalidError`.
- **One decode-stream lifecycle.** All six streams subclass `BufferedDecodeStream`: one cancellation event, audio read only inside a granted decode slot, buffer dropped on cancel, the model loaded before the audio is copied.
- **Cohere audio stays in memory.** The utterance is a float32 array passed to mlx-audio and is never written to a temporary file.
- **Bounded reads in the smoke harness.** Every read of a child's stdout goes through one line reader with a line cap and a bounded drain.
- **The snapshot layer imports nothing from the backends.** `stt_server/snapshot.py` is stdlib-only and never imports `stt_server.backends`; a backend composes its own `required` tuple from the entry types. `snapshot.py` also holds the mlx-audio glob, `.npz` fallback and Phonon detection constants (`PHONON_CONFIG_SCHEMA`, `PACKED_MANIFEST`) that its entries need; moving them behind the entries is the deferred tidy-up under Findings. Mlx-audio facts shared by backends and the installer probe live in `backends/_mlx_audio.py`. A test pins the import rule.
- **The Nemotron extra's floor is the oldest mlx-audio that loads every format the backend serves.** `nemotron` requires `mlx-audio>=0.5.9`, the first release that maps `nemotron_asr_streaming` onto `nemotron_asr`. The check and the load use one `NEMOTRON_ARCHITECTURES` list, and Nemotron has no run-time version check; a test pins the floor in `pyproject.toml`. Cohere has the same kind of floor (`>=0.6.10`) and also keeps a run-time check (`cohere_floor_met`, used by `start()` and the installer probe). In a shared venv below 0.5.9, `prefetch --check` can accept a streaming Nemotron snapshot that serving cannot load; that gap is accepted. The floor comes from reading the 0.5.8 and 0.5.9 wheels; every recorded run used 0.6.10.
- **The snapshot check models names and JSON shape, never tensors.** With no weight index, a stale plain file in a hand-made local directory passes. A Hub snapshot holds one revision's files, and the strict load fails on a file that lacks a parameter. A future change must not read tensor contents in the check.

### Dependencies
- `mlx-audio>=0.6.10` for the `cohere` extra; `>=0.5.9` for `nemotron`.

### Integration Seams

| Seam | Writer (task) | Caller (task) | Contract |
|------|---------------|---------------|----------|
| Snapshot predicate | Phase 2 `snapshot.py` | `prefetch.check_spec`, `resolve_checked` | Same `required` tuple, same verdict. |
| Load path | Phase 2 `_mlx_loader.py` | Cohere and Nemotron `_get_model` | `architectures` matches the spec's `ConfigIn`. |
| Decode slot | Phase 3 `_thread_util.py` | every backend's stream | Audio is read only after the slot is granted. |
| Error tags | Phase 2 `mark_model_invalid`, `download_phase` | `stt_server/supervise.py` | The supervisor reads the tags to report `ModelInvalidError`; a config error wins, then a download phase, then model-invalid. |

## Testing Notes

### Test Approach
- State-space tables over the predicate, checked against a model of each loader.
- Whole-space cells for cancel, load and resolution contracts.
- `scripts/smoke_supervised.py` against every backend.

### Test Results
- Full suite at `e0a8888` minus one test added after the run started (`test_nemotron_extra_floor_loads_every_served_format`, run on its own and passing): 4183 passed, 23 skipped. Environment: a scratch venv with mlx-audio 0.6.10 and the nemotron, cohere and mlx extras; the repo `.venv` holds mlx-audio 0.4.4.
- Supervised smoke on 2026-12-11, before the S9 changes in `2f9f94e` to `9f23e36` and the Nemotron floor change: echo 14/14, mlx, parakeet, nemotron and cohere (2B and Nano) 19/19, moonshine 18/18, kyutai 18/18. A re-run on the final tree is pending. A 2026-12-12 run logged the same counts, but its log records no commit, so it does not count as a run on the final tree.

### Edge Cases Tested
- Glob characters in a model directory path; optional JSON files of the wrong shape; a symlink, FIFO or dangling link at every file the check reads.

## Acceptance Criteria

- `prefetch --check` and serving agree on every cell of the state-space tables, for the four snapshot backends.
- No decode reads audio after `cancel()` is seen before its slot is granted, and a cancelled decode emits no events.
- Full suite green at the commit recorded under Test Results; supervised smoke green on all eight runs (re-run pending on the final tree).
- Documentation updated: `docs/backends.md`, `docs/architecture.md`, `docs/contributing.md`, `docs/migration.md`, `CHANGELOG.md`.

<!-- reviewed: 2026-12-13 @ fa3345e93f10c394e9e403691f541dbcd026c5fb -->

<!-- /review-plan writes the marker line above. Everything below is the workspace: edits here do NOT invalidate the marker. -->

## Progress

- [x] Phase 1: Cohere backend
- [x] Phase 2: Snapshot check and load path
- [x] Phase 3: One decode-stream lifecycle
- [x] Phase 4: Smoke harness
- [x] Final-tree supervised smoke on `fcf6237` (2026-12-12, mlx-audio 0.6.10): echo 14/14, mlx, parakeet, nemotron, cohere 2B and cohere Nano 19/19, moonshine 18/18, kyutai 18/18.

## Findings

- Decided by grilling on 2026-12-12 and promoted above: the snapshot layer imports nothing from the backends; the Nemotron floor rises to 0.5.9 instead of a runtime version gate; the check models names and JSON shape only.
- Deferred, not decided: `SnapshotSpec.local_path` and the serving path re-derive local-versus-Hub separately (one resolve function keyed on `repo_id` would drop `local_path`); they agree today because every backend sets `repo_id` to the model.
- Deferred, not decided: eight required-entry kinds (plain string plus seven classes) are dispatched in three `isinstance` chains in `snapshot.py`. Give each class `validate`, `describe` and `met` methods in a follow-up; the state-space tests are the interim guard.
- Kept, with a caveat: the Cohere `transcript_mode` default `clean` was checked on synthetic speech only and needs a real-speech check. It can be switched with `PIPECAT_STT_COHERE_TRANSCRIPT_MODE`.
- Deferred, not decided: Phonon constants and the mlx-audio glob rules sit in `snapshot.py` rather than on the entries; Kyutai's per-file `hf_hub_download` path is a second Hub seam outside `_hub.py`; the shared-venv gap for Nemotron below 0.5.9 has no run-time check.
- Deferred: a shared language contract across backends (invalid codes, case sensitivity, mismatch behaviour). It changes client-visible behaviour and needs its own plan and the menu bar app's input.

## Promoted Decisions

- `docs/decisions/20261212-one-snapshot-predicate.md`: One snapshot predicate for the cache check and serving
- `docs/decisions/20261212-one-hub-seam-and-local-or-hub-rule.md`: One Hub download seam and one local-or-Hub rule
- `docs/decisions/20261212-one-mlx-audio-load-path.md`: One mlx-audio load path
- `docs/decisions/20261212-one-decode-stream-lifecycle.md`: One decode-stream lifecycle
- `docs/decisions/20261212-cohere-audio-stays-in-memory.md`: Cohere audio stays in memory
- `docs/decisions/20261212-bounded-smoke-reads.md`: Bounded reads in the smoke harness
- `docs/decisions/20261212-snapshot-layer-imports-no-backends.md`: The snapshot layer imports nothing from the backends
- `docs/decisions/20261212-nemotron-extra-floor.md`: The Nemotron extra's floor is the oldest mlx-audio that loads every format it serves
- `docs/decisions/20261212-snapshot-check-models-names-not-tensors.md`: The snapshot check models names and JSON shape, never tensors

## Issues & Solutions

### Issue 1: Snapshot check kept finding loader edge cases
- **Problem**: Eight gauntlet rounds each found a loader behaviour the predicate did not model.
- **Solution**: Table-driven tests against a model of each loader; the loop stopped on the seam tripwire and the last findings were fixed by hand (`097829f`).
- **Files affected**: `stt_server/snapshot.py`, `tests/test_snapshot_state_space.py`

## Final Results

### Summary
PR #28 merged to `main` at `1a5105e`; this plan records its decisions.

**2026-12-14:** PR #28 shipped in `v0.7.0`. The [snapshot follow-up plan](20261213-refactor-snapshot-followups.md#findings)
records the resolution of the deferred Hub, snapshot, and language work in PR
#29. Cohere recorded-speech validation remains open there.
