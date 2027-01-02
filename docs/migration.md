# Migration guide

Choose the version transition that applies to your installation. Consumer
examples record the versions inspected at the time; check your wrapper before
reusing their settings.

- [0.1.x to 0.2.0: renamed paths and labels](#upgrading-from-01x-to-020)
- [0.4.x to 0.5.0: loopback TCP agents](#upgrading-from-04x-to-050)
- [0.6.0: optional Moonshine backend](#upgrading-to-060)
- [0.7.0: optional Cohere backend and a Parakeet fix](#upgrading-to-070)
- [0.7.1: mlx-audio 0.6.11 floor](#upgrading-to-071)
- [0.7.2: mlx-audio 0.6.12 floor](#upgrading-to-072)
- [0.8.0: mlx-audio 0.6.13 floor and client token validation](#upgrading-to-080)

## Upgrading from 0.1.x to 0.2.0

> Migration guide for [pipecat-local-stt-server](../README.md).

0.2.0 renames the default runtime surface from the legacy `koda`-prefixed
namespace to a `pipecat`-namespaced default. Nothing changes for the wire
protocol or the Python import name (`stt_server`); only the LaunchAgent
label, default socket path, and default log dir/basenames move:

| | v0.1.x default | 0.2.0 default |
|---|---|---|
| LaunchAgent label | (legacy `koda`-prefixed) | `pipecat.stt-server` |
| Socket | `~/Library/Caches/`…`/stt.sock` (legacy dir) | `~/Library/Caches/pipecat-stt/stt.sock` |
| Log dir | `~/Library/Logs/`… (legacy dir) | `~/Library/Logs/pipecat-stt/` |
| Log basenames | (legacy `*-stt.{log,err}`) | `pipecat-stt.{log,err}` |

The deprecated `KODA_STT_*` environment-variable **names** are unaffected —
they remain honoured aliases (`KODA_STT_LABEL` / `KODA_STT_SOCKET` /
`KODA_STT_LOG_DIR` still override the new defaults). Only the default
*values* changed.

To upgrade an existing v0.1.x install:

1. **Re-run the installer.** `scripts/install_stt_agent.sh install` (with the
   default env) bootstraps the renamed `pipecat.stt-server` agent and
   automatically retires the legacy `koda`-prefixed agents — both the v0.1.x
   whisper and parakeet LaunchAgents — by booting them out of launchd and
   removing their `*.plist` files. This migration is idempotent: it is a no-op
   on a fresh machine and never retires the new agent. It only fires for the
   default `pipecat.stt-server` install; custom-label installs manage only
   their own selected label.

2. **Re-point pinned socket consumers.** Anything hard-coded to the old socket
   path must move to the new one. Set `STT_WS_SOCKET` to
   `~/Library/Caches/pipecat-stt/stt.sock` (or re-point a wrapper's
   `STT_WS_DEFAULT_SOCKET` fallback at the same path). The rename does **not**
   reach across to the external koda-pipecat `./koda stt` wrapper — its
   `STT_WS_DEFAULT_SOCKET` default still points at the old (v0.1.x) Caches
   socket, so re-point it or set `STT_WS_SOCKET` directly.

3. **Old dirs are left in place.** The previous socket and log directories are
   not deleted — they are simply orphaned and harmless once the new agent is
   running. Remove them by hand if you want to reclaim the space.

---

## Upgrading from 0.4.x to 0.5.0

0.5.0 changes the default LaunchAgent transport from a Unix socket to loopback
TCP, on the ports in the [per-backend table](operations.md#per-backend-port-convention)
(whisper 9565, kyutai 9665, parakeet 9765, nemotron 9865; the menu bar app side
confirmed the Parakeet and Nemotron numbers on 2026-10-26). Nothing changes
for the wire protocol, the import name or the Python client.

1. **Check downstream installer invocations first.** A reinstall without
   `PIPECAT_STT_SOCKET` flips that agent to TCP and removes its old socket (once the old job has unloaded; see step 2), so
   check how any consumer (Koda, onoats) invokes the installer before
   upgrading. onoats never runs it (it only runs `launchctl kickstart` when
   `[stt].launchd_label` is set); Koda's wrapper does (below).
   - **Breaking for Koda:** `./koda stt install` shells into
     `scripts/install_stt_agent.sh` (per [integration](integration.md#reference-consumer-koda)).
     After a 0.5.0 checkout, running it creates a TCP agent and removes the old
     socket unless the wrapper sets `PIPECAT_STT_SOCKET`/`KODA_STT_SOCKET`. Koda's
     client falls back to its socket default, which then no longer exists. Either
     set the socket env on the wrapper, or point Koda's client at
     `STT_WS_HOST`/`STT_WS_PORT`. The wrapper (checked against `koda` in the
     consumer repo, 2026-10-26; see [integration](integration.md#reference-consumer-koda))
     exports neither `PIPECAT_STT_SOCKET` nor `KODA_STT_SOCKET`, so a bare
     `./koda stt install` flips to TCP. It does export `STT_WS_DEFAULT_SOCKET`
     (the old `stt.sock`), and an `STT_WS_SOCKET` line in Koda's `.env` outranks
     `STT_WS_HOST`/`PORT`, so remove or replace that line after a TCP reinstall.

2. **Reinstall the agent.** `just stt-install <backend>` writes the TCP plist,
   removes the old socket it was replacing, and prints a note. Its
   `<socket>.lock` is never removed (every server must lock the same file;
   leaving it is harmless). The socket is removed only once the old job is seen
   unloaded (up to `PIPECAT_STT_UNLOAD_WAIT` seconds) and no process holds its
   lock; otherwise a warning is printed and the socket is left in place. For a TCP agent the recipe uses the
   canonical host and port; for a custom one run the
   installer directly, with the label and backend set so it does not replace the
   default whisper agent, e.g. `PIPECAT_STT_LABEL=pipecat.stt-server.alt
   PIPECAT_STT_BACKEND=mlx PIPECAT_STT_PORT=9570 scripts/install_stt_agent.sh
   install` (see [operations](operations.md#per-backend-port-convention)).
   Until an agent is reinstalled, `just stt-list` and `just stt-status <backend>`
   still show and probe its old socket (they read the endpoint from the installed
   plist).

3. **Update client config** to the TCP endpoint: `STT_WS_HOST=127.0.0.1` and
   `STT_WS_PORT=<port>` instead of `STT_WS_SOCKET`. `STT_WS_URI` and
   `STT_WS_SOCKET` outrank `STT_WS_HOST`/`STT_WS_PORT`, so unset them or the
   client keeps using the old socket.
   - **onoats** (verified against onoats-bot `1a7b8c7`): the endpoint comes from
     env `STT_WS_SOCKET`/`STT_WS_HOST`/`STT_WS_PORT`/`STT_WS_URI`, else
     `config.toml` `[stt] ws_socket`/`ws_host`/`ws_port`/`ws_uri` (env wins), and
     is resolved with this repo's `resolve_endpoint_from_env`. Set `ws_host` and
     `ws_port` under `[stt]` and remove `ws_socket`, which would otherwise take
     precedence.
   - **Do not re-run `onoats init` afterwards without checking.** It rewrites
     `[stt]` and carries over only `ws_socket` (`src/onoats/init.py:443`,
     `:758-760`); it never writes `ws_host`/`ws_port`, so re-running it drops the
     TCP keys. With no endpoint configured, onoats falls back to its built-in
     `_DEFAULT_STT_WS_SOCKET` (`~/Library/Caches/pipecat-stt/stt.sock`,
     `src/onoats/runtime.py:288`, applied at `:319-322` unless
     `STT_WS_DEFAULT_SOCKET` is set), which a socket-to-TCP reinstall has
     removed. Re-add `ws_host`/`ws_port` (or set the `STT_WS_*`
     env) after any `onoats init`.

4. **Env tokens are refused.** `PIPECAT_STT_AUTH_TOKEN` and
   `KODA_STT_AUTH_TOKEN` in the installer's environment now fail the install
   (they would be written into the plist). Write the token to a file and set
   `PIPECAT_STT_AUTH_TOKEN_FILE=<absolute path>`. Loopback agents run without a
   token by default, as the TTS agents do.

   **Reinstalling an agent that carried a token is refused.** If the installed
   plist has a token (an env token from before 0.5.0, or
   `--auth-token-file`), a TCP reinstall without `PIPECAT_STT_AUTH_TOKEN_FILE`
   exits 1 rather than replace it with an unauthenticated listener. Set
   `PIPECAT_STT_AUTH_TOKEN_FILE`, or run `uninstall` first to install without a
   token. A socket reinstall is not refused (it warns that the socket agent
   carries no token).

**Keeping a socket agent (the 0.4.x transport):**

```bash
PIPECAT_STT_SOCKET=<path> just stt-install <backend>
```

The socket plist is byte-identical to the 0.4.x one. Loopback TCP has no
peer-uid check; the socket keeps it.

---

## Upgrading to 0.6.0

0.6.0 adds an optional `moonshine` backend on port 9965. Existing installs need no change.

---

## Upgrading to 0.7.0

0.7.0 adds an optional `cohere` backend on port 10065 (LaunchAgent label
`pipecat.stt-server.cohere`). To try it, run
`uv sync --extra cohere --inexact` and install the agent; the extra needs
`mlx-audio` 0.6.10 or later and conflicts with `kyutai`, like the other
mlx-audio extras. The model is chosen when the agent starts, so use
`PIPECAT_STT_MODEL=CohereLabs/cohere-transcribe-2.0-nano` with the installer to
run the smaller model.

If you run Parakeet through `serve --supervised`, as a menu bar app does,
upgrade: every decode failed there with `There is no Stream(cpu, 1) in current
thread`. LaunchAgents started without `--supervised` were not affected.

0.7.0 also changes what the server accepts when it loads a model. An existing
install may need a prefetch before it starts again:

- The `mlx`, `parakeet`, `nemotron` and `cohere` backends refuse a model
  snapshot that is incomplete or unusable, with `ModelInvalidError`, before
  anything loads. Before, a partial download or a missing shard could load
  with random weights. A cache that was interrupted mid-download now fails at
  start instead.
- `nemotron` and `cohere` load only their own architecture: `config.json` must
  be a JSON object whose `model_type` is one the backend serves
  (`nemotron_asr` or `nemotron_asr_streaming`; `cohere_asr_v2`). A Nemotron
  override whose config names no `model_type` is refused. The `nemotron` extra
  now requires `mlx-audio>=0.5.9`, the first release that loads the streaming
  format; run `uv sync --extra nemotron --inexact` to upgrade.
- Both also load strictly: a checkpoint missing a parameter fails to load
  instead of running with that parameter at its random initial value.
- `config.json` must be a JSON object for every backend that reads it.
- `kyutai` refuses a local `--model` path; give it a Hub id.
- A pinned default model id (for example `CohereLabs/cohere-transcribe-2.0`)
  always loads the Hub snapshot at its pin, even when a directory of the same
  name exists in the working directory.

0.7.0 also adds one `language` contract for every backend and an optional
`session.backend_options` object (see
[language handling](backends.md#language-handling-by-backend) and
[backend options](protocol.md#backend-options)). A client that sends no
`backend_options` sees these changes:

- A `language` that is not a string or null (for example `5` or `["en"]`) now
  fails `session.update` with `invalid_config`. Before, the server stored it and
  the backend decided.
- Moonshine fails the decode with `backend_error` for an explicit language
  outside its served set. Before, it logged an error and fell back to `en` (or
  the first listed language). To keep the fallback, send
  `"backend_options": {"language_fallback": true}` in `session.update`.
- For Nemotron checkpoints with a prompt dictionary and a prompt kernel, an
  unrecognised code now fails with `backend_error` on every supported mlx-audio
  version. Older versions could use the checkpoint's default language silently.
  The matcher also accepts a code in any letter case and a bare code with one
  regional key (`af` is `af-ZA`). Checkpoints without prompting ignore the code.
- MLX Whisper accepts a region tag (`en-US` is `en`); before, it failed.

The matching rules are in
[language handling](backends.md#language-handling-by-backend).

The `session.updated` echo is unchanged for such a client: it still returns the
`language` the client sent and has no `backend_options` field.

Python code that imports `stt_server.prefetch` must now pass the backend name:
`check_spec(spec, backend)` and `fetch_spec(spec, emit, backend)`. The check
needs it to apply that backend's file rules, so a call without it raises
`TypeError`.

Before restarting an agent, check the snapshot with `prefetch --check --json`.
Use the backend and model from the agent's configuration. Omitting `--model`
checks the backend default. This example checks the Cohere Nano snapshot.

```bash
uv run --no-sync python -m stt_server prefetch --backend cohere \
  --model CohereLabs/cohere-transcribe-2.0-nano --check --json
```

Use `.venv-kyutai/bin/python` in place of `uv run --no-sync python` for Kyutai.
Read `cached` in the `summary` event, since exit zero means the check ran.
If a Hub model is missing, run the same command without `--check` to fetch it.
For a local checkpoint, repair or replace the files in the model directory.
The cache check verifies snapshot structure. Use a
[supervised smoke test](testing.md#supervised-smoke-test) with the same model to
verify loading and transcription. The [CHANGELOG](../CHANGELOG.md) lists each
change.

---

## Upgrading to 0.7.1

0.7.1 raises the `nemotron` and `cohere` extras to `mlx-audio>=0.6.11`, so this
server and the TTS server can share one mlx-audio release. Nothing else
changes, and the wire protocol is as before.

Running agents keep the mlx-audio they loaded until they restart. Reinstalling
with `just stt-install nemotron` or `just stt-install cohere` syncs the default
venv to 0.6.11; otherwise run `uv sync --extra <backend> --inexact`, which keeps
the other extras. Nemotron does not check the version at start, so an old venv
keeps running it, but `just stt-install` and `just stt-enable` refuse a Nemotron
agent whose interpreter is not the default venv and holds an older mlx-audio.
Cohere checks at start: an agent that starts on mlx-audio below 0.6.11 exits
with an error naming the fix, and launchd restarts it every 10 seconds until you
upgrade.

## Upgrading to 0.7.2

0.7.2 raises the `nemotron` and `cohere` extras to `mlx-audio>=0.6.12`. Nothing
else changes, and the wire protocol is as before.

Upgrade as for [0.7.1](#upgrading-to-071): `just stt-install nemotron` or
`just stt-install cohere` syncs the default venv to 0.6.12, and
`uv sync --extra <backend> --inexact` does the same while keeping the other
extras. Running agents keep the mlx-audio they loaded until they restart.
Cohere checks at start: an agent that starts on mlx-audio below 0.6.12 exits
with an error naming the fix, and launchd restarts it every 10 seconds until you
upgrade. Nemotron does not check at start, but `just stt-install` and
`just stt-enable` refuse a Nemotron agent whose interpreter is not the default
venv and holds an older mlx-audio.

## Upgrading to 0.8.0

0.8.0 also adds the optional [TinyASR backend](backends.md#tinyasr). Existing
agents keep their backend.

### mlx-audio 0.6.13 floor

The `nemotron` and `cohere` extras now require `mlx-audio>=0.6.13`. Run
`just stt-install nemotron` or `just stt-install cohere` for the default
environment, or run `uv sync --extra <backend> --inexact` in your checkout.
Restart running agents so they load the updated dependency. If you use a
custom interpreter, upgrade mlx-audio in that interpreter before enabling
the agent. Cohere checks the minimum version at startup.

### Client token validation

`TranscriptionClient(auth_token=...)` now raises `ValueError` if the token
contains internal whitespace, control characters, or non-ASCII characters. It
strips surrounding whitespace first. `serve` already refuses these tokens. If
you embed the server and pass such a token to `ServerConfig` directly, replace
it on both sides before upgrading the client.
