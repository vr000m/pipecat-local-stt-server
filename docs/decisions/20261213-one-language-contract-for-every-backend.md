# One language contract for every backend

**Status**: active
**Date**: 2026-12-13
**Applies to**: stt_server/server.py, stt_server/backends/_language.py, stt_server/backends/mlx_whisper.py, stt_server/backends/moonshine.py, stt_server/backends/nemotron.py, stt_server/backends/cohere.py, stt_server/backends/tinyasr.py, docs/backends.md
**Supersedes**: none
**Superseded by**: none
**Source plan**: docs/dev_plans/20261213-refactor-snapshot-followups.md

## Decision

Language is handled in two stages. Stage 1 (`backends/_language.py` `normalize_language`, called from `server.py`) needs no backend knowledge: it trims the value, treats blank, null or `auto` as detect, and fails `session.update` with `invalid_config` for a non-string. An update that omits `language` keeps the last value, a commit decodes with the language and options in force at that moment, and the `session.updated` echo returns the client's own value.

Stage 2 runs at decode time in each backend that uses language. One shared matcher, `match_language`, applies one ladder to a `LanguageSet` the backend declares as data: an exact key; the one key equal ignoring case, where two or more such keys are ambiguous and fail; a region cut if the backend allows it; a unique `<code>-` prefix if the backend allows it. A code with no match raises `UnsupportedLanguageError`, and the decode fails with `backend_error` and a message that never quotes the client's string.

Backends declare data, never their own matching code:

- mlx-whisper: its codes and names, region cut.
- Cohere: its 14 codes, region cut.
- Moonshine: the served languages, region cut. It cannot detect, so detect selects `en` when served, else the first listed language, and an unserved explicit code fails unless `backend_options.language_fallback` is true.
- Nemotron: the checkpoint's `prompt_dictionary` keys, unique-prefix match, no region cut. With no language it sends the exact `auto` key, else the one key equal to it ignoring case, else an empty string. A checkpoint with no prompt dictionary or no prompt kernel accepts and ignores any code.
- TinyASR: the loaded pack's languages, region cut, unique-prefix match. Detect selects `en` when the pack has it, else the first listed language.
- Parakeet and Kyutai ignore language.

A language that does not match the audio is backend-defined and documented per backend; the server does not detect it.

## Why

Backends disagreed on case, region tags, names and invalid codes, and the server cannot know Nemotron's keys until its model loads, so no single rule fits every backend. Declared data plus one matcher gives one ladder with a per-backend set.

## Alternatives rejected

One rule for all backends (Nemotron keys such as `ja-JP`, `zh-CN` and `en-GB` make a region cut change the prompt); per-backend matching code; silently falling back on an unknown code; a language-ID pass to detect a mismatch.

## Consequences

A new backend that uses language declares a `LanguageSet` and calls the matcher. An unsupported code is client-visible as `backend_error`. `tests/test_language_contract.py` pins a table of (backend, input, expected) cells built from independent sources, and `docs/backends.md` holds the table.
