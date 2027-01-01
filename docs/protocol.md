# Protocol subset

> Wire protocol for [pipecat-local-stt-server](../README.md). See also the [client and integration guide](integration.md).

## Client-to-server events

- `session.update`
- `input_audio_buffer.append` (base64 compat mode; binary frames are the V1 default)
- `input_audio_buffer.commit` (the audio decodes with the `language` and
  `backend_options` in force at the commit; a later `session.update` does not
  change it)
- `server.status`
- `session.close`
- `session.cancel`

### Session language

`session.update` takes `language` at `session.input_audio_transcription.language`
or the legacy `session.audio.input.language`. The value must be a string or
null. Other JSON values fail with `invalid_config` and leave the session
unchanged. Blank, null, and `auto` select the backend's automatic behaviour.
A new session starts in that mode. An update that omits `language` keeps the
previous value. Send `null` to reset it. The `session.updated` echo returns the
value the client sent.

When the backend rejects a language code, the server emits
`conversation.item.input_audio_transcription.failed` with `backend_error` for
that decode. Some backends ignore the hint, and Moonshine can fall back when
the client enables `language_fallback`. See
[language handling by backend](backends.md#language-handling-by-backend).

### Backend options

`session.update` may carry `session.backend_options`, an object of
backend-specific settings. The active backend declares the keys it accepts and
each key's JSON type; validation is strict (`"true"` is not `true`). A
non-object, an unknown key or a wrong type fails with `invalid_config`, and
nothing in that update is applied. The non-object and unknown-key messages list
the accepted keys and their types; the wrong-type message names only the
offending key and its expected type. No message quotes a client key or value. A
backend that declares no options accepts only an empty object. A float must be
finite: `1e400` and `NaN` fail with `invalid_config`. An update that carries
`backend_options` replaces the previous object (send `{}` to clear it); one
that omits it keeps the last object. The `session.updated` echo includes
`backend_options` only once the session has set it, so a client that never
sends it sees the same echo as before.

| Backend | Key | Type | Default | Effect |
|---|---|---|---|---|
| `moonshine` | `language_fallback` | boolean | `false` | An unserved explicit `language` falls back to the default language (logged) instead of failing the decode. |

`TranscriptionClient.update_session` has no `backend_options` argument yet, so
a Python client sends the field in its own `session.update` message. A later
release adds the argument together with a bump of the client version that
downstream apps pin.

### Audio buffer limit

By default, a session can buffer up to 300 s of uncommitted 16 kHz mono PCM16
audio. The server rejects an append that would exceed that limit with
`buffer_overflow`. The limit applies to binary frames and base64 append events.

## Server-to-client events

- `server.hello`
- `session.created`
- `session.updated`
- `input_audio_buffer.committed`
- `conversation.item.input_audio_transcription.delta`
- `conversation.item.input_audio_transcription.completed`
- `session.closed`
- `server.status`
- `error`

## Differences from OpenAI Realtime

Compared with the transcription snapshot used by this implementation (2026-04-20):

- no conversation graph, no output audio, no tools/assistant responses
- `item_id` and server `event_id` are server-minted; `previous_item_id`
  omitted
- deltas collapse to a single final-sized `delta` + `completed` on the MLX
  backend
- `speech_started` / `speech_stopped` are never emitted in V1 (server VAD
  disabled)
- custom events: `server.hello`, `server.status`, `session.close`,
  `session.cancel`, `session.closed`
- custom session field: `backend_options`

## Connection rejection (pre-handshake)

This document pins the **presence** of wire events, not their field schema; the
field shape of `server.hello`/`server.status` is defined by the server source
(`stt_server/server.py`) and the table under
[Checking server health](operations.md#checking-server-health).

The `backend` object in both events carries the backend name and model.
For TinyASR it also carries an optional `pack` string, the filename stem
of the loaded recognizer. Other backends omit that field.

Connection-level rejections happen **before** the WebSocket handshake and are
returned as plain HTTP responses, not protocol JSON envelopes (there is no
`error` event for these):

| Condition | Status | Body |
|---|---|---|
| Disallowed browser `Origin` | `403` | `origin not permitted` |
| UDS peer uid `!=` server uid, or peer-cred fails closed | `403` | `peer not permitted` |
| TCP bearer token missing/incorrect | `401` | `unauthorized` |

The UDS peer-credential check (`403 peer not permitted`) is server-side only and
requires no client change — see
[Trust model and socket security](security.md#trust-model-and-socket-security-same-host-uds).

