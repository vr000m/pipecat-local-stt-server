# Backend-specific settings go through declared, strict backend_options

**Status**: active
**Date**: 2026-12-13
**Applies to**: stt_server/backend.py, stt_server/server.py, stt_server/backends/_thread_util.py, stt_server/backends/moonshine.py, docs/protocol.md
**Supersedes**: none
**Superseded by**: none
**Source plan**: docs/dev_plans/20261213-refactor-snapshot-followups.md

## Decision

A session carries one optional `backend_options` object for settings that belong to one backend. A backend that has options declares `option_schema` (key to exact JSON type) through the optional `OptionsBackend` hook in `stt_server/backend.py`, like `AbortableBackend` and `IdleAwareBackend`, and receives `options` in `open_stream` through `BufferedDecodeStream`. A backend that declares nothing accepts no keys and is untouched.

`check_backend_options` validates strictly with no coercion. A non-object, an unknown key, a wrong type (`"true"` is not `true`; a boolean is not an integer) or a non-finite float fails `session.update` with `invalid_config` and changes no state. Validation runs before anything else in the same update is assigned. An update that carries the object replaces the previous one, an update that omits it keeps it, the `session.updated` echo includes it only once set, and a commit uses the options in force at that moment.

Error messages name the accepted keys, or the offending key and its expected type, and never quote a client key or value. A client that sends an option to a backend that does not declare it gets `invalid_config`, because the client chooses the backend. The first key is Moonshine `language_fallback` (bool, default false).

## Why

Backend-specific behaviour needs a place on the wire that does not widen the shared session fields. Strict validation avoids ambiguity, and there were no existing clients to keep working.

## Alternatives rejected

A `raw_language` field that bypassed the language contract; lenient coercion of types; ignoring unknown keys; per-backend session fields.

## Consequences

A backend adds an option by adding a key and type to `option_schema` and reading `options` in its stream. `tests/test_stt_server.py` and `tests/test_wire_schema_compat.py` pin the rejected-update, replace and echo rules. `TranscriptionClient.update_session` has no `backend_options` parameter yet, so Python clients send it over the raw wire until a later release adds it together with a Koda pin bump.
