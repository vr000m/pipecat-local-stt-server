# Task: Snapshot follow-ups, a shared language contract and real-speech checks for 0.7.0

**Status**: In Progress
**Component**: ASR Backends
**Plan format**: 2
**Assigned to**: Varun Singh
**Priority**: High
**Branch**: feat/snapshot-followups
**Created**: 2026-12-13
**Completed**: YYYY-MM-DD (fill when done)

## Objective

Resolve every finding left open after PR #28 and ship the result in 0.7.0, which is not yet tagged. That covers three snapshot-layer refactors, a second Hub seam, a shared language contract with a per-backend options field, a manual real-speech gate,, and the documentation fixes. Decision records are written after the reviews. A full supervised smoke across all seven backends (eight runs: Cohere runs its 2B and Nano models) closes the plan.

## Context

PR #28 merged to `main` at `1a5105e` and left eleven follow-ups open. They come from the post-merge review of 2026-12-13 and are numbered below; the previous plan's `## Findings` holds only six bullets, so this list is the source of the numbering. 0.7.0 has not been tagged, so no release constraint separates these items from it. The user tags 0.7.0 after this plan's PR merges. Nine decision records from the previous plan are active in `docs/decisions/`. Two of them state something this plan changes; they are superseded by new records, never edited (see Architecture Decisions).

Items, numbered as in the review of 2026-12-13:

1. `SnapshotSpec.local_path` and the serving path each derive local-versus-Hub on their own.
2. Three `isinstance` chains over eight required-entry kinds in `stt_server/snapshot.py`.
3. Phonon constants and mlx-audio glob rules sit in `snapshot.py`, not on the entries.
4. Kyutai's per-file `hf_hub_download` is a second Hub seam outside `stt_server/_hub.py`.
5. No run-time check for mlx-audio below the Nemotron 0.5.9 floor. Checked on 2026-12-13 and dropped: the pinned default loads on 0.5.8, only the streaming format fails (as `ModelInvalidError`, "Model type nemotron_asr_streaming not supported for stt"), and old mlx-audio versions are not supported. See Findings.
6. Backends handle `language` differently (case, region tags, invalid codes, mismatch).
7. Cohere `transcript_mode` default `clean` and short non-English clips with `language=auto` were checked on synthetic speech only or not at all.
8. Docs: CHANGELOG link, installer/justfile/plist mention, plan index row.
9. The previous plan's review skipped the Contradiction Pass and the reconcile scripts.
10. The previous plan's Final Results still reads "PR #28 is open".
11. The CHANGELOG links to `docs/testing.md#nemotron-decode-timings`, a stub anchor that still resolves (`docs/testing.md:188`, required by `tests/test_docs_navigation.py`). The heading itself is in `docs/benchmarks.md`. Retarget the link and keep the stub.

## Requirements

- Items 1 to 4, 6 to 8, 10 and 11 are done on this branch (item 5 is dropped, see Context); item 9 is done by running `/review-plan` in full on this plan. Item 7 needs recordings only the user can supply: it is done, or the user records an explicit waiver under Findings at hand-off.
- `prefetch --check` and serving still agree: a snapshot one calls cached must load, and one it calls incomplete must not. The state-space tests stay green through Phases 1 and 2.
- A pinned default model id still never resolves to a same-named directory in the working directory.
- One shared step handles `language` for every backend. The value is trimmed; blank, missing or `auto` mean detect; a value that is not a string fails `session.update` with `INVALID_CONFIG`. The `session.updated` echo keeps the client's own value. Each backend that uses language then resolves the string against its own real code set (see Architecture Decisions). Parakeet and Kyutai keep ignoring language.
- A backend that uses language raises one typed unsupported-language error for a code outside its set, and the decode fails with `BACKEND_ERROR`. The message does not quote the client's string. Moonshine cannot detect a language: `auto`, blank and missing select `en` when served, else the first listed language, and this is documented. Moonshine stops falling back for an unserved explicit code unless `backend_options.language_fallback` is true.
- The session accepts one optional `backend_options` object. A backend that has options declares `option_schema` (key to type); a backend with none accepts no keys. An unknown key, a wrong type or a non-object fails with `INVALID_CONFIG` and changes no session state. An update replaces the previous object. `language` stays shared and strict. The only key is Moonshine's `language_fallback` (boolean, default false).
- A language that does not match the audio is backend-defined and documented per backend. The server does not try to detect it.
- A client that sends no `backend_options` sees two changes: Moonshine fails on an unserved explicit code instead of falling back, and Nemotron accepts a code in any case (`EN`), where it rejected it before. Nothing else changes.
- Records in `docs/decisions/` are written after the code, the smoke and the reviews, by `/update-docs`, one approved record at a time (see Phase 6 and Architecture Decisions). Existing records are superseded, not edited.
- The CHANGELOG changes go into the existing 0.7.0 entry. The user sets the release date and tags.
- A full supervised smoke passes on all seven backends (eight runs, Cohere twice) on the last commit that changes code. The plan records that commit in a later docs-only commit; any code change after it re-runs the smoke.
- Nothing is pushed, merged or tagged without the user asking.

## Review Focus

- The wire change: `backend_options`, the non-string `language` error and the stricter Moonshine behaviour are client-visible. The `session.updated` echo must stay identical for a client that sends no `backend_options`; Phase 4 adds the test that pins it.
- Each backend's language resolution against its real code set (see Architecture Decisions). The old plan to cut every region tag to its primary subtag breaks Nemotron.
- The snapshot refactors must not change a verdict. `tests/test_snapshot_state_space.py` is the guard; any verdict change is a defect.
- Any code that picks a local directory over a Hub snapshot.
- The two records this plan supersedes, and that no other record's `Applies to` files are changed without a record update. `check-decisions.sh` must pass after the records are written.

## Implementation Checklist

Phases run in order 1 to 4. Phases 1 and 2 share `snapshot.py`, Phases 2 and 4 share `backends/__init__.py`, Phases 1 and 4 share `nemotron.py`, and Phases 3 and 4 both edit `kyutai.py`, so none of them may run in parallel. Phase 5 is manual and waits for audio from the user. Phase 6 follows Phase 4. Phase 7 runs last.

### Phase 1: Required entries own their behaviour

**Impl files:** `stt_server/snapshot.py, stt_server/backends/nemotron.py`
**Test files:** `tests/test_snapshot_state_space.py, tests/test_nemotron_backend.py, tests/test_mlx_loader.py, tests/test_prefetch_cli.py`
**Test command:** `uv run --no-sync python -m pytest -q tests/test_snapshot_state_space.py tests/test_nemotron_backend.py tests/test_mlx_loader.py tests/test_prefetch_cli.py tests/test_cohere_backend.py tests/test_mlx_whisper_backend.py tests/test_parakeet_backend.py tests/test_backend_registry.py tests/test_supervised_cli.py`
**Validation cmd:** `! rg -n 'isinstance\(entry|^PHONON_CONFIG_SCHEMA|^PACKED_MANIFEST' stt_server/snapshot.py`
**Goal:** The verdict of `missing_required` for every table cell is unchanged; only where the code lives moves.

- Give each of the seven entry classes `validate`, `describe` and `met` methods and handle the plain string case in one place. Replace the isinstance chains in `_check_required`, `describe_required` and `missing_required`.
- Move `PHONON_CONFIG_SCHEMA`, `PACKED_MANIFEST` and the Phonon test onto `NotPhonon`.
- Move the mlx-audio glob, `.npz` fallback and `glob.has_magic` rules onto `SafetensorsWeights`.
- `_NEEDS_CONFIG_ENTRY` is a rule over the whole `required` tuple, not over one entry. Keep it as one tuple-level check in `_check_required`, written without `isinstance(entry, ...)` chains (for example a `needs_config` class attribute on each entry).
- Keep `snapshot.py` stdlib-only and free of backend imports (the import-rule test must pass).

### Phase 2: One resolve function keyed on repo_id

**Impl files:** `stt_server/snapshot.py, stt_server/prefetch.py, stt_server/backends/_mlx_loader.py, stt_server/backends/__init__.py`
**Test files:** `tests/test_backend_registry.py, tests/test_mlx_loader.py, tests/test_prefetch_cli.py, tests/test_snapshot_state_space.py`
**Test command:** `uv run --no-sync python -m pytest -q tests/test_backend_registry.py tests/test_mlx_loader.py tests/test_prefetch_cli.py tests/test_snapshot_state_space.py tests/test_mlx_whisper_backend.py tests/test_parakeet_backend.py tests/test_cohere_backend.py tests/test_nemotron_backend.py tests/test_kyutai_backend.py tests/test_moonshine_backend.py tests/test_supervised_cli.py tests/test_docs_navigation.py`
**Validation cmd:** `! rg -n '\blocal_path\b' stt_server/ tests/`
**Goal:** `prefetch --check` and serving reach the same local-or-Hub answer by calling one function, so the two cannot disagree.

- Add one resolve function in `stt_server/backends/_mlx_loader.py`, extending `resolve_snapshot` with a `local_files_only` flag. It takes the spec and the backend name, and returns a local directory (`model_is_local(spec.repo_id, backend)`, then `snapshot.local_model_path`) or a Hub snapshot (`_hub.snapshot_download`). `snapshot.py` stays stdlib-only and cannot import it.
- It serves the three Hub modes that exist today: the offline check in `check_spec` (`local_files_only=True`), the fetch under `download_phase` in `resolve_snapshot`, and the fetch with a progress thread in `fetch_spec`. A spec with `check`, `fetch` or `resolve` set (Moonshine) keeps its own path.
- `check_spec` and `fetch_spec` gain a `backend` parameter, because `model_is_local` needs it; `prefetch.main` passes it. Confirm `prefetch` still imports without mlx installed.
- Remove `SnapshotSpec.local_path` and the `replace(spec, local_path=...)` call in `local_specs_for`. `local_specs_for` keeps the `local_paths_refused` check and returns the same specs as `specs_for`, whose `repo_id` is already the model for a local directory.
- Point `resolve_snapshot`, `resolve_checked` and the prefetch readers at the new function.
- Update the call sites that name `local_path` or call `check_spec` and `fetch_spec`: `tests/test_mlx_loader.py` (the `check_spec` calls, lines 541, 542 and 632 to 642) and `tests/test_backend_registry.py:63`. Verdict assertions (`cached`, the missing names, the exception type) stay as they are.

### Phase 3: Kyutai on the Hub seam

**Impl files:** `stt_server/_hub.py, stt_server/backends/kyutai.py`
**Test files:** `tests/test_kyutai_backend.py`
**Test command:** `uv run --no-sync python -m pytest -q tests/test_kyutai_backend.py tests/test_backend_registry.py tests/test_mlx_loader.py tests/test_supervised_cli.py`
**Validation cmd:** `! rg -n 'hf_hub_download' stt_server/ --glob '!stt_server/_hub.py' && .venv-kyutai/bin/python -m pytest -q tests/test_kyutai_backend.py`
**Goal:** Every Hub download goes through `_hub.py`.

- Add a single-file download function to `_hub.py` and route Kyutai's four `hf_hub_download` calls through it. Keep `download_phase()` tagging.
- Reword the comments at `stt_server/backends/kyutai.py:91` and `stt_server/backends/__init__.py:109` and drop the `huggingface_hub` import at `kyutai.py:115`, so `hf_hub_download` appears only in `_hub.py`.
- Add two tests that fail without the change: one replaces the new `_hub` function with a fake and makes `huggingface_hub.hf_hub_download` raise, then loads through Kyutai; the other scans `stt_server/` for `hf_hub_download` outside `_hub.py`.
- Run `tests/test_kyutai_backend.py` once under `.venv-kyutai` (huggingface-hub 0.28.1) as well as `.venv` (1.17.0): serving uses the older one. The new function may only use `hf_hub_download(repo, filename, revision=...)`, which both have.
- Keep the Nemotron and Cohere tests that pin each extra's floor in `pyproject.toml`; nothing else about the floors changes.

### Phase 4: Shared language contract and `backend_options`

**Impl files:** `stt_server/backends/_language.py (new), stt_server/backends/_thread_util.py, stt_server/backends/__init__.py, stt_server/backends/mlx_whisper.py, stt_server/backends/nemotron.py, stt_server/backends/cohere.py, stt_server/backends/moonshine.py, stt_server/backends/parakeet.py, stt_server/backends/kyutai.py, stt_server/backend.py, stt_server/protocol.py, stt_server/server.py, CHANGELOG.md, docs/backends.md, docs/protocol.md, docs/migration.md`
**Test files:** `tests/test_language_contract.py (new), tests/test_stt_server.py, tests/test_wire_schema_compat.py, tests/test_backend_protocol.py, tests/test_decode_guard.py, tests/test_moonshine_backend.py, tests/test_nemotron_backend.py, tests/test_cohere_backend.py, tests/test_mlx_whisper_backend.py, tests/test_parakeet_backend.py, tests/test_kyutai_backend.py`
**Test command:** `uv run --no-sync python -m pytest -q tests/test_language_contract.py tests/test_stt_server.py tests/test_wire_schema_compat.py tests/test_backend_protocol.py tests/test_decode_guard.py tests/test_server_lifecycle.py tests/test_moonshine_backend.py tests/test_nemotron_backend.py tests/test_cohere_backend.py tests/test_mlx_whisper_backend.py tests/test_parakeet_backend.py tests/test_kyutai_backend.py tests/test_supervised_cli.py tests/test_docs_navigation.py`
**Goal:** A client sees one rule for `language` on every backend, and backend-specific behaviour is reachable only through a validated `backend_options` object.

The call flow is in `## Architecture & Call Flow`.

- Sync the extras without pruning and print the installed versions first (see Phase 7). The working `.venv` held mlx-audio 0.4.4 on 2026-12-13, which has no Cohere support and falls back silently on an unknown Nemotron key; the language tests need the versions the extras pin.
- `_language.py` (new) is the whole normaliser, in two stages. Stage 1 is a pure function with no backend knowledge: trim; blank or `auto` to `None`. Stage 2 is one shared matcher plus the typed `UnsupportedLanguageError`. A backend declares data only: a `LanguageSet` (its codes, its aliases such as mlx's names, and two flags, `cut_region` and `prefix_match`). The matcher's ladder is the same for every backend: exact; else the unique case-insensitive match; else, if `cut_region`, the primary subtag (cut at `-` or `_`); else, if `prefix_match`, the unique key with the prefix `<code>-`; no match, or more than one at a step, is unsupported. No backend carries matching code.
- `server.py`: reject a non-string `language` with `INVALID_CONFIG` wherever `state.config["language"]` is assigned (the `audio.input` and `transcription` paths, about lines 1593 and 1596). The echo keeps the client's value. At `open_stream`, pass the trimmed string or `None`. Map `UnsupportedLanguageError` in `_run_decode` to `BACKEND_ERROR` with a message that does not quote the client's string.
- Per backend (Decision, 2026-12-13): mlx declares mlx-whisper's codes with its names as aliases, `cut_region=True` (`english` and `EN` work today). Cohere declares its 14 codes, `cut_region=True` (as today). Moonshine declares the served languages, `cut_region=True`. Nemotron declares the keys of the config's `prompt_dictionary`, `cut_region=False`, `prefix_match=True`, and passes the resolved key to `generate()`; it is built when the model loads. Parakeet and Kyutai ignore language and declare nothing.
- `backend_options` (stage 1 checks structure and types in the server; stage 2 is the backend using the values): add an optional `OptionsBackend` hook to `stt_server/backend.py`, like `AbortableBackend` and `IdleAwareBackend`. A backend that has options declares `option_schema`; the server passes `options` to `open_stream` only for those backends, through `BufferedDecodeStream` in `_thread_util.py`. Each `session.update` replaces the object. Validate it before assigning anything from the same update. The `session.updated` echo includes `backend_options` only when the session set it.
- Moonshine: `language_fallback` (boolean, default false) restores the old fallback for an unserved explicit code. `auto`, blank and missing keep selecting the default served language.
- Write the 0.7.0 CHANGELOG entry and the migration note in this phase, so they ship with the behaviour they describe: the language contract, `backend_options`, the non-string error, the Moonshine change and the Nemotron case-insensitivity. Update `docs/protocol.md` and the language table and the "Language fallback" section in `docs/backends.md`.

### Phase 5: Real-speech checks (manual gate, waits for user audio)

This phase is not `/conduct`-driven: it needs recordings that only the user can supply. Phases 1 to 4 and 6 do not wait for it. At hand-off the user either supplies the audio or records an explicit waiver under `## Findings`, and 0.7.0 ships with the "synthetic speech only" caveats left in. A silent skip is not allowed.

- Cohere `transcript_mode=clean` against real English speech with fillers, on the 2B and Nano. Compare `clean` and `verbatim` and record whether `clean` drops words that carry meaning.
- Short non-English clips with `language=auto` on every backend that accepts the language, and record the detected text.
- Record results in `docs/benchmarks.md` or `docs/backends.md` and remove the "synthetic speech only" caveats from the CHANGELOG and `docs/backends.md`. The PR does not exist yet; its text is written when the user asks for the PR. If `clean` is wrong as a default, change it in `backends/__init__.py` and the plist renderer, with tests in `tests/test_cohere_backend.py`, `tests/test_render_stt_plist.py` and `tests/test_install_migration.py`, and re-run the smoke afterwards.

### Phase 6: Docs

**Impl files:** `CHANGELOG.md, docs/dev_plans/README.md, docs/dev_plans/20261212-feature-cohere-backend-snapshot-check.md`
**Test files:** `tests/test_docs_navigation.py, tests/test_docs_port_caveats.py`
**Test command:** `uv run --no-sync python -m pytest -q tests/test_docs_navigation.py tests/test_docs_port_caveats.py tests/test_install_script_header.py tests/test_justfile_recipes.py`
**Validation cmd:** `"/Users/vr000m/.claude/plugins/cache/skein/skein/0.16.1/skills/update-docs/scripts/check-decisions.sh"`
**Goal:** Every doc states what the final tree does.

- CHANGELOG: change line 90 to `docs/benchmarks.md#nemotron-decode-timings` and leave the `<a id>` stub at `docs/testing.md:188`; add the installer, justfile and plist cohere support. The language contract entries were written in Phase 4.
- Extend `tests/test_docs_navigation.py` to check the relative links and anchors in `CHANGELOG.md`; today it does not scan that file, so a wrong CHANGELOG anchor passes.
- Add the index row for `20261212-feature-cohere-backend-snapshot-check.md` (PR #28, Shipped) and for this plan.
- Replace "PR #28 is open; this plan records its decisions." in the previous plan's Final Results, which sits below its marker.
- This phase writes no decision records. See "Decision records" in Architecture Decisions: they are written in one manual step after the reviews.

### Phase 7: Full smoke and release readiness

**Impl files:** `docs/testing.md`
**Test files:** `tests/test_smoke_runner.py`
**Test command:** `uv run --no-sync python -m pytest -q`
**Validation cmd:** `uv run --no-sync python scripts/smoke_supervised.py --backend echo`
**Goal:** All seven backends (eight runs) pass the supervised smoke on the last commit that changes code, and the plan records that commit.

- Sync the extras without pruning (`uv sync --extra mlx --extra parakeet --extra nemotron --extra cohere --extra moonshine --inexact`; Kyutai uses `.venv-kyutai`) and print the installed `mlx`, `mlx-whisper`, `mlx-audio`, `parakeet-mlx` and `moshi_mlx` versions. Record them in Test Results. The working `.venv` held mlx-audio 0.4.4 on 2026-12-13, below both extras' floors.
- Run `ruff format --check .` and `ruff check .`, then the full suite.
- Run the supervised smoke loop in `docs/testing.md` for echo, mlx, parakeet, nemotron, cohere (2B and Nano), moonshine and Kyutai (`.venv-kyutai`).
- The smoke target is the last commit that changes code. Add the results and that commit's hash to this plan's Progress and Final Results in a docs-only commit after it. Any code change after the smoke re-runs it.
- Hand the branch to the user for review. The user runs `/code-review xhigh --fix` and the gauntlet, then `/update-docs` for the decision records. The user pushes or asks for a push, merges and tags.

## Technical Specifications

### Files to Modify
- `stt_server/snapshot.py` - entry methods, constants and glob rules onto the entries; drop `local_path` (Phases 1, 2).
- `stt_server/prefetch.py` - drop `local_specs_for`'s `local_path` copy; use the one resolve function (Phase 2).
- `stt_server/backends/_mlx_loader.py`, `stt_server/backends/__init__.py` - one resolve function (Phase 2); language code tables (Phase 4).
- `stt_server/_hub.py`, `stt_server/backends/kyutai.py` - single-file download through the seam (Phase 3).
- `stt_server/backends/nemotron.py` - entry methods use (Phase 1); key resolution from `prompt_dictionary` (Phase 4).
- `stt_server/backends/{mlx_whisper,cohere,moonshine,parakeet,kyutai}.py`, `stt_server/backends/_thread_util.py`, `stt_server/backend.py`, `stt_server/protocol.py`, `stt_server/server.py` - language resolution, the typed error and `backend_options` (Phase 4).
- `CHANGELOG.md`, `docs/backends.md`, `docs/protocol.md`, `docs/migration.md` (Phase 4); `CHANGELOG.md`, `docs/dev_plans/README.md` (Phase 6); `docs/benchmarks.md` or `docs/backends.md` (Phase 5); `docs/testing.md` (Phase 7).
- `docs/dev_plans/20261212-feature-cohere-backend-snapshot-check.md` - one line below its marker (Phase 6).

### New Files to Create
- `stt_server/backends/_language.py` (new) - the shared language step, `UnsupportedLanguageError` and the lowercase-and-cut helper.
- `tests/test_language_contract.py` (new) - one table of (backend, input, expected) cells.
- Decision records under `docs/decisions/`, written by `/update-docs` after the reviews.

### Architecture Decisions

Decided by grilling on 2026-12-13.

- **Two-stage language normaliser, in one module.** Stage 1 needs no backend knowledge: trim, map blank, missing or `auto` to detect, reject a non-string with `INVALID_CONFIG`. Stage 2 needs the backend's capability set, which the server cannot know (Nemotron's keys exist only after its model loads): one shared matcher in `_language.py` applies one ladder (exact, unique case-insensitive, region cut if the backend allows it, unique `<code>-` prefix if the backend allows it) to data each backend declares. The split is: whatever needs no backend knowledge is stage 1; whatever needs it is declared data for stage 2, never per-backend matching code. One rule for all backends does not work (checked 2026-12-13, below). The `session.updated` echo keeps the client's value, so clients change nothing. Stage 2 runs at decode time, so an unsupported code is a `BACKEND_ERROR`, as today.
- **Language code sets (checked 2026-12-13).** Nemotron's pinned snapshot has 121 `prompt_dictionary` keys in mixed case, including `ja-JP`, `ja-JA`, `zh-CN`, `zh-ZH`, `zh-TW` and odd ones such as `enGB`; `ja` and `zh` have no bare key. mlx-audio 0.6.10 resolves an exact key, then a bare code with exactly one `<code>-` key, and raises on an ambiguous or unknown one; 0.4.4 falls back to the default silently. Cutting a region tag would make `ja-JP` and `zh-CN` ambiguous and turn `en-GB`, `pt-BR` and `es-ES` into different prompts. mlx-whisper has 100 codes and 112 names and aliases (`english` works). Moonshine's set is the served languages. Backends own their sets as declared data; the matcher is in `_language.py`.
- **Unsupported codes fail loudly.** A backend that uses language raises `UnsupportedLanguageError`; `_run_decode` maps it to `BACKEND_ERROR` with a message that does not quote the client's string. Moonshine no longer falls back by default; this is client-visible. The reason Moonshine fell back is not recorded in the code or docs; `docs/backends.md` calls it the normal default.
- **Moonshine cannot detect.** `auto`, blank and missing select `en` when served, else the first listed language, and the docs say so. The supervised smoke's S2b sends `auto` to every backend and needs this.
- **Backend-specific behaviour goes through `backend_options`.** One optional session object. A backend that has options declares `option_schema` through an optional hook in `backend.py` (like `AbortableBackend` and `IdleAwareBackend`) and receives `options` in `open_stream`; other backends are untouched. An update replaces the object, is validated before anything in the same update is assigned, and fails with `INVALID_CONFIG` with no state change. The echo includes it only when set. Validation is strict, with no coercion (`"true"` is not `true`): there are no existing clients to keep working, and leniency would add ambiguity. The error lists the keys the active backend accepts. A client that sends an option to a backend that does not declare it gets `INVALID_CONFIG`, because the client chooses the backend. First key: Moonshine `language_fallback`. `raw_language` is dropped: Nemotron never cuts a region tag, so it does not need the raw string.
- **A mismatched language is backend-defined.** The server cannot detect a mismatch without a separate language-ID pass. The contract calls `language` a hint, and each backend's mismatch behaviour is documented in the per-backend table.
- **No Nemotron run-time version check.** Old mlx-audio versions are not supported. `20261212-nemotron-extra-floor` stays active and its accepted gap stays accepted. A `start()` fail-fast would also refuse the pinned default, which loads on 0.5.8.
- **Decision records are written after the reviews.** Promotion needs the user's approval per record and a valid review marker, so it cannot run inside `/conduct`, and a review can change a decision. After the code, the smoke and the reviews, the user runs `/update-docs`. Four records are expected: (1) one that supersedes `20261212-one-hub-seam-and-local-or-hub-rule` and covers items 1 and 4 together (that record names Kyutai's `hf_hub_download` as a known follow-up); (2) one that supersedes `20261212-snapshot-layer-imports-no-backends` for the sentence that the Phonon constants stay in `snapshot.py`; (3) the language contract; (4) `backend_options`. `check-decisions.sh` must pass after. Existing records are superseded, never edited.
- **Records not listed as superseded** (`20261212-one-snapshot-predicate`, `20261212-snapshot-check-models-names-not-tensors`, and the load-path, stream, audio and smoke records) stay active. The state-space tests are the check that Phases 1 and 2 leave their rules true.

### Dependencies
- `mlx-audio>=0.5.9` (nemotron extra) and `>=0.6.10` (cohere extra), both in `pyproject.toml`; no dependency changes.

### Integration Seams

| Seam | Writer (task) | Caller (task) | Contract |
|------|---------------|---------------|----------|
| Entry methods | Phase 1 `snapshot.py` | `missing_required`, `describe_required`, `_check_required` | Same verdict for every table cell as before the move. |
| Resolve function | Phase 2 `_mlx_loader.py` / `snapshot.py` | `prefetch.check_spec`, `resolve_checked`, `resolve_snapshot` | One local-or-Hub answer per model and `repo_id`. |
| Single-file Hub download | Phase 3 `_hub.py` | `kyutai.download_phase()` | Keeps the `download_phase` tag the supervisor reads. |
| Language stage 1 | Phase 4 `_language.py` | `server.py` (`session.update`, `open_stream`) | A non-string is `INVALID_CONFIG`. Streams receive a trimmed string or `None`. The echo keeps the client's value. |
| Language stage 2 | Phase 4 `_language.py` matcher; each backend's declared `LanguageSet` | each language-using backend's stream | One ladder for every backend. No match raises `UnsupportedLanguageError`, which `_run_decode` maps to `BACKEND_ERROR`. |
| `backend_options` | Phase 4 `protocol.py`, `server.py`, `backend.py` (`OptionsBackend`) | each declaring backend, through `BufferedDecodeStream` | Unknown key, wrong type or non-object: `INVALID_CONFIG`, no state change. Absent field: the echo and every backend's behaviour are unchanged. |
| Records | After the reviews, `/update-docs` | `docs/decisions/` validator | Each superseded record names its replacement and the replacement names it. |

## Architecture & Call Flow

Phase 4 crosses four execution contexts: the client, the server's event loop, the decode thread and the model library. Phases 1 to 3 are single-component and need no diagram.

```mermaid
graph LR
    C["Client"] -->|"session.update / audio.input"| S["server.py event loop"]
    S -->|"stage 1: trim, auto to None, reject non-string"| N["_language.py stage 1"]
    S -->|"validate backend_options against option_schema"| O["backend.py OptionsBackend"]
    S -->|"open_stream(language, options)"| B["backend stream, decode thread"]
    B -->|"stage 2: LanguageSet matcher"| M["_language.py matcher"]
    B -->|"generate(resolved code)"| L["model library"]
    M -.->|"UnsupportedLanguageError"| S
    N -.->|"INVALID_CONFIG"| C
    S -.->|"BACKEND_ERROR"| C
```

```mermaid
sequenceDiagram
    participant C as Client
    participant S as server.py
    participant B as Backend stream
    participant L as Model library
    C->>S: session.update (language, backend_options)
    S->>S: stage 1 and options validation (before any assignment)
    alt invalid
        S-->>C: error INVALID_CONFIG (no state change)
    else valid
        S-->>C: session.updated (client value; backend_options only if set)
    end
    C->>S: audio.input, then commit
    S->>B: open_stream(language=trimmed or None, options)
    B->>B: stage 2 match against the backend's LanguageSet
    alt no match
        B-->>S: UnsupportedLanguageError
        S-->>C: error BACKEND_ERROR (does not quote the client string)
    else match
        B->>L: generate(resolved code)
        L-->>B: text
        B-->>S: transcript events
    end
```

| Step | Trigger | Enters context | Cleared/persisted | Turn boundary |
|------|---------|----------------|-------------------|---------------|
| Stage 1 and options check | `session.update` | Client `language`, `backend_options` | Persisted in session state only if valid; replaces the previous `backend_options` | Before any field of the update is assigned |
| `open_stream` | Commit of buffered audio | Trimmed language or `None`, `options` | Held by the stream for one decode | Per utterance |
| Stage 2 match | First use in the stream's decode thread | The backend's `LanguageSet` | Not persisted; the resolved code is used for one `generate()` | Per utterance |
| Error mapping | `UnsupportedLanguageError` | Typed error, no client string | Not persisted | Ends that utterance only; the session stays open |

## Testing Notes

### Test Approach
- Phases 1 and 2 move code without changing verdicts. Every verdict assertion (`cached`, the missing names, the exception type) stays as written and no test is loosened. Phase 2 edits call sites only: the `check_spec` calls and the `local_path` reads in `tests/test_mlx_loader.py`, and `tests/test_backend_registry.py:63`. The Validation cmds in Phases 1 and 2 fail while the old structure is still there.
- Phase 3 checks that every Kyutai download goes through `_hub.py` and keeps its phase tag, with a test that fails if Kyutai calls `hf_hub_download` itself.
- Phase 4 adds one table of (backend, input, expected) cells in `tests/test_language_contract.py`. The expected values come from an independent source, not from the code under test: mlx-whisper's own `LANGUAGES` table, and Nemotron's real `prompt_dictionary` keys (a checked-in fixture copied from the pinned snapshot). Cells: `None`, blank, ` en ` (trimmed), `auto`, `en`, `EN`, `en-US`, `en_US`, `xx`, `english` (mlx); Nemotron `ja-JP`, `zh-CN`, `en-GB`, `pt-BR` and `es-ES` resolve to themselves, `EN` resolves, `ja` is a unique-prefix miss or hit as the fixture says, and an ambiguous code is unsupported; Moonshine `auto` selects `en`, an unserved code fails, and with `language_fallback` it falls back. `tests/test_nemotron_backend.py:464-471` (`es-ES` reaches `generate()` unchanged) stays valid.
- Wire tests: a non-string `language` is `INVALID_CONFIG` at `session.update`; an unsupported code reaches the client as `BACKEND_ERROR` through a stub backend, and the message does not contain the client's string; `backend_options` absent, valid, unknown key, wrong type, non-object, and sent to a backend that declares none; a failed update leaves the earlier `language` and `backend_options` unchanged; the `session.updated` echo is identical to today's for a client that sends no `backend_options` (extend `tests/test_wire_schema_compat.py`, which covers only `server.hello` and `server.status` now).
- Phase 5 is manual and uses recorded speech from the user.
- Phase 7 runs the full suite and the supervised smoke on all seven backends (eight runs).

### Test Results
- (fill in as phases complete)

### Edge Cases Tested
- A pinned default id with a same-named directory in the working directory.
- A region tag with an underscore (`en_US`), an empty string, surrounding whitespace, and a non-string (`5`, `["en"]`).
- A client that sends no `backend_options` and a client that sends an unknown key.

## Acceptance Criteria

- The three isinstance chains are gone, `SnapshotSpec.local_path` is gone, and the Phonon constants and glob rules sit on their entries.
- `rg -n 'hf_hub_download' stt_server/` matches only `stt_server/_hub.py`, comments included.
- The language table in `docs/backends.md` states one ladder for case, region, names and invalid codes, and each backend behaves as its row says.
- A client that sends no `backend_options` sees only two changes: Moonshine fails on an unserved explicit code, and Nemotron accepts a code in any case. The `session.updated` echo is unchanged, and a test pins it.
- The Cohere `clean` default and the non-English `auto` check are decided from real speech, or the plan records that the audio never arrived and the caveat stays.
- The CHANGELOG link points at `docs/benchmarks.md#nemotron-decode-timings`, and the plan index lists both plans.
- After the reviews, the four records are written with `/update-docs` and `docs/decisions/` validates. The two named records are superseded.
- `/review-plan` ran in full on this plan, with the Contradiction Pass and the reconcile scripts.
- The full suite and the supervised smoke on all seven backends (eight runs) pass on the last commit that changes code, and that commit is named in the plan.
- Code reviewed and approved; tests passing; documentation updated.

<!-- reviewed: 2026-12-13 @ 0c2864c41b076a3aef539dcbeaac5da5152da8f2 -->

<!-- /review-plan writes the marker line above. Everything below is the workspace: edits here do NOT invalidate the marker. -->

## Progress

- [x] Phase 1: Required entries own their behaviour (121026a)
- [x] Phase 2: One resolve function keyed on repo_id (e5104fa)
- [x] Phase 3: Kyutai on the Hub seam (66cf2d5)
- [x] Phase 4: Shared language contract and backend_options (a4d5409)
- [ ] Phase 5: Real-speech checks (manual gate, waits for user audio)
- [x] Phase 6: Docs (0cb7a0f)
- [x] Phase 7: Full smoke and release readiness (smoke re-run on `50d7748`, 2026-12-14; first run at `0cb7a0f`)
- [x] After the reviews: decision records written in `6c17ff4`

## Findings

- 2026-12-14 release record. PR #29 merged at `0a359e0`, which `v0.7.0` tags.
  The implementation and synthetic smoke checks shipped, and Phase 5 still
  awaits recorded speech. The [published benchmark](../benchmarks.md#070-snapshot-follow-up-comparison)
  reports medians for the two 0.7.0 revisions. Its run-to-run spread was not
  published, so the data cannot establish the significance of the differences.
- Open, needs the user: Phase 5 needs real recorded speech (English with fillers, and short non-English clips). No audio fixture exists in the repo; the smoke harness builds its clip with macOS `say`.
- 2026-12-14 Phase 5, English half checked on real speech. Two calls on Cohere (default `clean`, about 28,000 words) have no "um" or "uh" and 9 and 17 repeated words. One Moonshine call of similar length (about 16,000 words) keeps 10 "um" and 16 "uh" and has 30 repeated words. So `clean` strips fillers on live speech and stays the default. Not checked: the 2B and Nano models were not told apart, `verbatim` was not run on the same audio, and nobody read the calls for dropped meaning words. Still open: short non-English clips with `language=auto`, since all three calls were English. The "synthetic speech only" caveats stay in the CHANGELOG and `docs/backends.md` until that half is done or waived.
- Open, needs the user: the menu bar app's input on `backend_options`, the non-string `language` error and the stricter Moonshine behaviour. The plan assumes a client that sends no `backend_options` sees only Moonshine's change and Nemotron's new case-insensitivity.
- Unverified: the reason Moonshine fell back on an unserved code was not checked. Phase 4 should read `moonshine.py:140-171` and its docs before removing it.
- Resolved 2026-12-13: mlx and Nemotron validate nothing themselves; the library does (mlx-audio 0.6.10 raises, 0.4.4 falls back silently). The backends now declare their own code sets and the shared matcher applies one ladder (see Architecture Decisions). Spike facts are recorded there.
- Item 5 (Nemotron below 0.5.9), checked 2026-12-13 with scratch venvs: on mlx-audio 0.5.8 the pinned default (`nemotron_asr`) loads and a `nemotron_asr_streaming` checkpoint fails with `ValueError: Model type nemotron_asr_streaming not supported for stt.`, which `load_checked` tags `ModelInvalidError` with no hint to upgrade. On 0.5.9 the same checkpoint passes that check and dispatches to `nemotron_asr` (a renamed config is not a real streaming config, so this is not a full load). Dropped because old versions are unsupported; a load-time message for that one error is the cheap alternative if wanted.
- The CHANGELOG release date for 0.7.0 was 2026-12-11; the user changed it to 2026-12-14 on 2026-12-13, shortly before tagging.
- Phase 4 reviewer note, fixed in 72b0c49 (2026-12-13): `_run_decode` read `language` and `backend_options` when the decode task started, not at commit, so a `session.update` queued behind a commit could change them for audio committed before it. The language half predated this plan. `_on_commit` now captures both and passes them in; `tests/test_stt_server.py::test_a_decode_uses_the_language_and_options_in_force_at_commit` holds the decode until the update is applied and checks it used the commit-time values.
- Phase 4: the Moonshine fallback reason is still unverified. The implementer found no record of it in the code or docs, so the fallback is now opt-in (`language_fallback`) and nothing else depends on it.
- Phase 4: mlx-whisper's 100 codes and 112 names and aliases are copied into `backends/__init__.py` (the registry stays stdlib-only). `tests/test_language_contract.py` checks the copy against `mlx_whisper.tokenizer` (0.4.3); it can still drift on a library upgrade until that test runs.
- Phase 4 client-visible changes beyond the two listed: a non-string `language` is `INVALID_CONFIG`; mlx accepts a region tag (`en-US`) and a name (`english`). The CHANGELOG and migration note say so.
- Phase 6 note: the Phase 4 docstring edit to `stt_server/protocol.py` was reverted in the Phase 6 commit, because `test_branch_diff_does_not_touch_koda_surface` forbids touching the Koda-imported file. `docs/protocol.md` carries the text.
- Plan drift, 2026-12-13: a `session.update` that omits `language` keeps the last value, so "blank, missing or `auto` mean detect" (Phase 4, Architecture Decisions) describes the value the backend receives and a session that never set a language; the same holds for Moonshine's "missing means the default". The plan text above the marker is unchanged by design; `docs/backends.md`, `docs/protocol.md` and the CHANGELOG carry the shipped wording.
- Process notes: the Phase 1 and 2 boundary commits lack the `Conducted-By: claude` trailer. Syncing the extras upgraded the `.venv` ruff to the locked 0.17.6, whose default rules report 213 pre-existing findings; lint was checked with `uvx --from ruff==0.15.15`.
- Holistic follow-ups after the 8-round gauntlet (2026-12-13, grilled): (1) `local_specs_for` passes an explicit path (`./name` for a bare name) so a local request never resolves to a same-named Hub repo; a missing explicit directory still reports `cached: false` as before, so it does not raise. (2) `docs/backends.md` holds the one language examples table and a test checks each row against the code; protocol, migration and CHANGELOG only summarise and link. (3) Hand mutation sweep, 25 mutations over the guard tests this branch added (server update and commit paths, the matcher ladder, option validation, snapshot entries, the resolver, the Hub seam, Moonshine and Nemotron language rules): all 25 fail a test. A first run reported 6 false catches because a same-size edit restored in the same second reused a stale `.pyc`; the rerun used `PYTHONDONTWRITEBYTECODE=1` and a purged cache. (4) macOS CI installs the `nemotron` extra, passes the extras to `uv run` and sets `REQUIRE_MLX_AUDIO=1`; this is unverified until CI runs. (5) `TranscriptionClient.update_session` still has no `backend_options` argument; it needs a Koda pin bump and is a follow-up after 0.7.0.

## Promoted Decisions

Links to the `docs/decisions/` records `/update-docs` promoted from this plan, one line per approved record. This section sits below the marker, so adding a link does not invalidate the review.

- `docs/decisions/20261213-one-hub-seam-and-one-resolve-function.md`: One Hub download seam, one local-or-Hub rule and one resolve function
- `docs/decisions/20261213-snapshot-entries-own-their-behaviour.md`: Snapshot entries own their behaviour, and the snapshot layer imports no backends
- `docs/decisions/20261213-one-language-contract-for-every-backend.md`: One language contract for every backend
- `docs/decisions/20261213-backend-options-are-declared-and-strict.md`: Backend-specific settings go through declared, strict backend_options

## Issues & Solutions

- Phase 6 full-suite check failed `test_branch_diff_does_not_touch_koda_surface` after Phase 4 edited a docstring in `stt_server/protocol.py`. Reverted the docstring; the guard passes.
- The `.venv` held mlx-audio 0.4.4 at the start; `uv sync --extra ... --inexact` brought it to 0.6.10 before Phase 4's tests.

## Final Results

### Summary

Phases 1 to 4, 6 and 7 are committed on `feat/snapshot-followups` (`121026a`, `e5104fa`, `66cf2d5`, `a4d5409`, `0cb7a0f`). The review gauntlet ran 8 rounds (terminal `non-converge`), its fixes and the holistic follow-ups are committed (`6dfb9bc` to `163e751`, `19d4d8c`), and the four decision records are written (`6c17ff4`). Phase 5 (real-speech checks) waits for the user's audio or a recorded waiver.

Full suite at `7343a7b`: 4617 passed, 23 skipped (0cb7a0f: 4471 passed, 23 skipped). Benchmark of branch head against `main` (1a5105e) on all seven backends: no significant change, see `docs/benchmarks.md`. Ruff 0.15.15 check and format are clean.

Supervised smoke at `50d7748` (code unchanged since `7343a7b`, the last commit that changes code), 2026-12-14, all green, same counts as the first run at `0cb7a0f`: echo 14/14, mlx 19/19, parakeet 19/19, nemotron 19/19, cohere 2B 19/19, cohere Nano 19/19, moonshine 18/18, kyutai 18/18. Versions: mlx 0.32.5, mlx-whisper 0.4.3, mlx-audio 0.6.10, parakeet-mlx 0.8.0, moonshine-voice 0.1.6; `.venv-kyutai` has mlx 0.26.5, moshi_mlx 0.3.0, huggingface-hub 0.28.1.

### Outcomes

### Learnings

### Follow-up Work
