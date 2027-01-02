# Client and integration

Connect to a running [server](../README.md) from Python or a Pipecat pipeline.

- [Python client](#client-usage)
- [Pipecat service](#pipecat-integration)
- [Koda reference consumer](#reference-consumer-koda)

## Client usage

Only `TranscriptionClient` (plus `protocol`, `backend` interfaces, and
`EchoBackend`) is re-exported from the package root — server runtime
(`TranscriptionServer`, `ServerConfig`, `serve`) lives under
`stt_server.server`. This lets a client-only install (`client` extra)
avoid importing the server runtime. The client and server both depend on
`websockets`; the client extra does not install an ASR engine.

The function below accepts raw 16 kHz mono PCM16 audio. Call it with your
utterance bytes; WAV headers must not be included.

```python
from stt_server import TranscriptionClient


async def transcribe(pcm_bytes: bytes) -> str:
    async with TranscriptionClient(
        socket_path="~/Library/Caches/pipecat-stt/stt.sock"
    ) as client:
        await client.update_session(turn_detection=None)
        await client.send_audio(pcm_bytes)
        await client.commit()
        async for event in client.events():
            if event["type"] == "error":
                raise RuntimeError(event)
            if event["type"] == "conversation.item.input_audio_transcription.completed":
                await client.close_session()
                return event["transcript"]
    raise ConnectionError("Session ended before a transcript arrived")
```

For loopback TCP, replace `socket_path=...` with `host="127.0.0.1", port=9565`.
Pass `auth_token=...` when the server requires a bearer token. The client strips
surrounding whitespace and raises `ValueError` if the token contains anything
other than visible ASCII characters.

For an end-to-end WAV example against a running TCP server without token auth:

```bash
uv run --no-sync python -m stt_server.examples.file_stream \
  --host 127.0.0.1 --port 9565 path/to/file.wav
```

The file must be 16 kHz mono PCM16. See
[`file_stream.py`](../stt_server/examples/file_stream.py) for the complete code.


## Pipecat integration

`stt_server/examples/pipecat_stt_service.py` provides a
`SegmentedSTTService` subclass (`LocalWebSocketSTTService`) that wires
`TranscriptionClient` into a Pipecat pipeline. It is an integration example;
Pipecat is not a dependency of this project. Install
both to use it:

```bash
uv pip install "pipecat-ai" "pipecat-local-stt-server[client]"
```

Then point the service at a running server's endpoint and add it to a
pipeline:

```python
from stt_server.examples.pipecat_stt_service import LocalWebSocketSTTService

stt = LocalWebSocketSTTService(
    socket_path="~/Library/Caches/pipecat-stt/stt.sock",
    # or: host="127.0.0.1", port=9565, auth_token="..."
    sample_rate=16000,  # the server's wire format is pinned to 16 kHz mono
)
# pipeline = Pipeline([transport.input(), stt, llm, tts, transport.output()])
```

Two requirements follow from how the server works:

- **VAD is supplied by your pipeline, not this service.** `SegmentedSTTService`
  transcribes one utterance per VAD segment, so the transport/pipeline must
  emit `VADUserStartedSpeakingFrame` / `VADUserStoppedSpeakingFrame` (e.g. a
  Silero VAD analyzer on the transport). The service buffers between those and
  calls the server once per segment — which matches this server's
  commit-oriented protocol (append → commit → one final transcript).
- **Run at 16 kHz mono.** The wire format is pinned to 16 kHz mono PCM16, so
  configure the transport/pipeline `sample_rate=16000`; the example emits an
  `ErrorFrame` rather than silently mis-transcribing a mismatched rate.

To switch Whisper ↔ Parakeet, change *which server* the service connects to
(its `socket_path`/`host`+`port`), not the service code. The
[backend guide](backends.md) lists the available ASRs and models.
`server.hello` carries the backend identity, so the example logs which ASR it
connected to and can optionally hard-assert it (see `_log_backend`).


## Reference consumer (Koda)

This section documents how one consumer — the Koda bot, for which this
server was originally built — integrates the client. It is included as a
worked example of the client contract, not a dependency: nothing in this
package imports or requires Koda. `bot/stt/websocket_stt_service.py`
(in the consumer repo) is a Pipecat `SegmentedSTTService` subclass that:

- owns the WebSocket session across `start(StartFrame)` / `stop(EndFrame)` /
  `cancel(CancelFrame)` / `cleanup()`
- drives `commit` from Koda's branch-local VAD (server-side VAD stays
  disabled via `turn_detection: null`)
- translates `conversation.item.input_audio_transcription.completed` into
  a single final `TranscriptionFrame` per segment
- awaits `session.updated` via a one-shot future before returning from
  `_ensure_connected`, so the first commit cannot race the language
  config
- on decode timeout, tears down the socket (V1 has no `item_id`
  correlation on the client side, so a late `completed` from an
  abandoned decode would otherwise resolve the next segment's future
  with stale text)
- on server crash, fails the in-flight segment fast via a reader that
  sets `ConnectionError` on unexpected socket close, then reconnects
  on the next `run_stt` with up to 6 attempts on an exponential
  schedule (0.5 → 8s, ~15.5s total budget) before surfacing an
  `ErrorFrame`

Enable via `STT_SERVICE=websocket` in `.env`. Client env vars:

| Variable | Default | Description |
|---|---|---|
| `STT_WS_SOCKET` | *(unset)* | UDS path. Koda's `./koda stt` wrapper exports a `STT_WS_DEFAULT_SOCKET` fallback that still points at the old (v0.1.x) Caches socket path; after the 0.2.0 rename, re-point that wrapper default at `~/Library/Caches/pipecat-stt/stt.sock` (or set `STT_WS_SOCKET` directly). See the [migration guide](migration.md). |
| `STT_WS_HOST` / `STT_WS_PORT` | *(unset)* | Loopback TCP target. Use these for the 0.5.0 default LaunchAgents (e.g. `127.0.0.1` / `9565` for whisper; ports in the [operations table](operations.md#per-backend-port-convention)). A bare `just stt-install` binds TCP and the library has no built-in default, so an env-less client resolves nothing: set both. |
| `STT_WS_URI` | *(unset)* | Full `ws://` or `wss://` URI. Pairing `STT_WS_TOKEN` with `ws://` to a non-loopback host emits a cleartext-token WARNING. |
| `STT_WS_TOKEN` | *(unset)* | Bearer token; only enforced when the server was started with a matching token. Configure one for any TCP deployment. |
| `STT_WS_DEFAULT_SOCKET` | *(unset)* | Consumer-supplied fallback UDS path when no other target is configured — the library ships no built-in default. |

Precedence (`STT_WS_URI > STT_WS_SOCKET > STT_WS_HOST+PORT`) is enforced by
`stt_server.client.resolve_endpoint_from_env`. Consumers (Koda's `bot/runtime`
and `python -m stt_server status`) both call it so the resolution rules
cannot drift. `stt_server.client.is_cleartext_remote(uri)` is the helper
the Koda bot uses to detect cleartext-token misconfigurations.

Each `WebSocketSTTService` instance owns exactly one websocket session,
so Koda's dual bot gets two independent sessions (`me` / `them`) against
a single shared server. `BranchVADUserStartedSpeakingFrame` /
`BranchVADUserStoppedSpeakingFrame` stay inside Koda; the server
intentionally has no notion of branches or speakers.

For persistent operation, `./koda stt install` (which shells into
`scripts/install_stt_agent.sh`) renders a LaunchAgent (`pipecat.stt-server`)
via `scripts/render_stt_plist.py` (stdlib `plistlib` + allowlist
validation — do not reintroduce `sed` templating). Overrides (canonical
`PIPECAT_STT_*` names; legacy `KODA_STT_*` names still honoured as
deprecated aliases): `PIPECAT_STT_SOCKET`, `PIPECAT_STT_BACKEND`,
`PIPECAT_STT_MODEL`, `PIPECAT_STT_LOG_DIR`, `PIPECAT_STT_HOST`,
`PIPECAT_STT_PORT`, `PIPECAT_STT_AUTH_TOKEN_FILE` (a token file path;
`PIPECAT_STT_AUTH_TOKEN` / `KODA_STT_AUTH_TOKEN` are refused),
`PIPECAT_STT_PYTHON` (interpreter; default `.venv/bin/python`,
`.venv-kyutai/bin/python` for kyutai, or `.venv-tinyasr/bin/python` for
tinyasr), `PIPECAT_STT_UNLOAD_WAIT` (seconds to wait
for launchd to unload the old job before bootstrap and before socket cleanup;
decimal integer from 0 to 86400, default 30; "08" is 8; larger values are refused). Agents default to loopback TCP;
`PIPECAT_STT_SOCKET` opts into a Unix socket.

**Breaking change in 0.5.0.** A reinstall through `./koda stt install` on a
0.5.0 checkout creates a **TCP** agent and removes the old socket (once launchd
shows the old job unloaded, up to `PIPECAT_STT_UNLOAD_WAIT` seconds; otherwise it
is left in place with a warning, see [migration](migration.md)), unless the
wrapper sets `PIPECAT_STT_SOCKET` (or `KODA_STT_SOCKET`). Koda's client falls
back to its socket default, which then no longer exists. Either set the socket
env on the wrapper to keep a socket agent, or point Koda's client at
`STT_WS_HOST`/`STT_WS_PORT`. The wrapper (checked against `koda` in the consumer repo,
2026-10-26) exports neither `PIPECAT_STT_SOCKET` nor `KODA_STT_SOCKET`, so a bare
`./koda stt install` flips to TCP; it does export `STT_WS_DEFAULT_SOCKET` (the old
`stt.sock`), and an `STT_WS_SOCKET` line in Koda's `.env` outranks `STT_WS_HOST`/`PORT`,
so remove or replace that line after a TCP reinstall. See the
[migration guide](migration.md#upgrading-from-04x-to-050).
Use `./koda stt status` for a wire-level health check.

