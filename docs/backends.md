# Backends and models

> Backend selection, model management, prefetching, and decode tuning for
> [pipecat-local-stt-server](../README.md). For persistent multi-backend
> deployment, see [Operations](operations.md#multi-backend-operation).

- [Choose and install a backend](#choosing-a-backend)
- Configure [Nemotron](#nemotron), [Cohere](#cohere), [Moonshine](#moonshine), or [TinyASR](#tinyasr)
- [Select a model or revision](#models-and-revisions)
- [Prefetch and check the cache](#prefetching-and-cache-checks)
- [Tune Whisper](#whisper-hallucination-suppression)

## Choosing a backend

The server loads exactly one ASR backend at launch. Clients select an endpoint,
not a backend: to compare Whisper and Parakeet, run two servers on different
endpoints and point the client at the one you want.

| `--backend` | Install | Default model | Selection notes |
|---|---|---|---|
| `echo` | base package | none | Test and smoke-check backend; returns deterministic output. |
| `mlx` | `uv sync --extra mlx --inexact` | `mlx-community/whisper-large-v3-turbo` | MLX Whisper on Apple silicon. |
| `parakeet` | `uv sync --extra parakeet --inexact` | `mlx-community/parakeet-tdt-0.6b-v3` | Writes raw utterance audio (PII) to a private per-process `0700` temporary directory and removes it on close. |
| `nemotron` | `uv sync --extra nemotron --inexact` | `mlx-community/nemotron-3.5-asr-streaming-0.6b` | [One-shot decode](#nemotron) for eligible utterances up to 60 s. |
| `cohere` | `uv sync --extra cohere --inexact` | `CohereLabs/cohere-transcribe-2.0` | [2B and Nano models](#choosing-the-2b-or-nano-model), 14 languages, clean or verbatim output. |
| `kyutai` | [Separate Python 3.12 environment](operations.md#kyutai-agent-and-its-own-venv) | `kyutai/stt-1b-en_fr-mlx` | Streaming English and French (CC-BY-4.0). |
| `moonshine` | `uv sync --extra moonshine --inexact` | `medium-streaming@en` | [CPU decoding](#moonshine) via ONNX Runtime, with an explicit set of languages. |
| `tinyasr` | [TinyASR extra for macOS 15+ arm64](#tinyasr) | `TelegramMessenger/TinyASR` | CPU decoding with one quantized language pack and Silero VAD. |

Missing extras fail with an actionable `uv sync --extra <name> --inexact`
message. `just stt-install kyutai` creates the separate Python 3.12 environment
automatically. The canonical LaunchAgent labels and ports are in the
[operations table](operations.md#per-backend-port-convention).

Start backends directly over Unix sockets:

```bash
# Whisper
uv sync --extra mlx --inexact
uv run --no-sync python -m stt_server serve --backend mlx \
  --socket-path ~/Library/Caches/pipecat-stt/stt.sock

# Parakeet
uv sync --extra parakeet --inexact
uv run --no-sync python -m stt_server serve --backend parakeet \
  --socket-path ~/Library/Caches/pipecat-stt/parakeet.sock

# Nemotron
uv sync --extra nemotron --inexact
uv run --no-sync python -m stt_server serve --backend nemotron \
  --socket-path ~/Library/Caches/pipecat-stt/nemotron.sock

# Cohere
uv sync --extra cohere --inexact
uv run --no-sync python -m stt_server serve --backend cohere \
  --socket-path ~/Library/Caches/pipecat-stt/cohere.sock
```

Kyutai decodes in memory through `moshi_mlx`. Its extra pins an older MLX stack
and uses its own `.venv-kyutai`.

The model backends drop buffered audio on cancellation. A decode waiting for
another decode to finish leaves the queue without copying its audio. A worker
waiting for the decode slot checks for cancellation about every 50 ms. A cancel
during initial model preparation also skips inference. MLX Whisper resolves the
snapshot and loads the weights before copying audio, so this covers both the
first download and the first weight load. Once inference is running, Kyutai
checks for cancellation at its next 80 ms frame boundary. An in-progress model
call in the other backends runs to completion.

### Language handling by backend

Every backend follows one contract for `language`, in two steps.

1. **The server.** `language` must be a string or null; any other JSON value
   fails `session.update` with `invalid_config` and changes nothing. Blank,
   null, and `auto` (any case) select the backend's automatic behaviour, as
   does a session that never set a language. An update that omits `language`
   keeps the last value. Send `null` to reset it. The `session.updated` echo
   keeps the value the client sent.
2. **The backend.** A backend that uses an explicit language matches the
   trimmed value against its own code set. It tries an exact code or name,
   then a unique case-insensitive match. If the backend cuts regions, it tries
   the primary subtag before the first `-` or `_`. If the backend allows
   prefixes, it looks for one code that starts `<value>-`. A missing or ambiguous
   match fails that decode with `backend_error` unless the backend has a
   fallback enabled. The error names the backend and its codes, and the session
   stays open. Echo, Parakeet, and Kyutai ignore the language hint.

`language` is a hint: the server does not check it against the audio, and what
a backend does with a code that does not match the audio is backend-defined
(last column). Observed with synthetic English and French clips on mlx 0.32.5
and mlx-audio 0.6.10 (2026-12-11):

| Backend | Code set | Region cut | Prefix match | Mismatched language |
|---|---|---|---|---|
| `mlx` | mlx-whisper's 100 codes, plus its language names (`english`) | Yes (`en-US` is `en`) | No | Forces that language: `en` on French audio returns an English translation. |
| `parakeet` | Ignores `language` | | | Always detects; French audio decodes with any value. |
| `nemotron` | The model's `prompt_dictionary` keys (121 on the pinned default) | No: `en-GB` and `en-US` are different prompts | Yes, only when no exact or case-insensitive key matches (`af` is `af-ZA`; `ja` matches `ja-JA` and `ja-JP`, so it fails; `de` is an exact key on the pinned default, so it is `de`) | Used as a prompt: `fr` on English audio returns an empty transcript, not an error. |
| `cohere` | The 14 codes [below](#cohere) | Yes (`zh-TW` is `zh`) | No | A hint: a wrong one still decoded French audio correctly on Nano. |
| `kyutai` | Ignores `language` | | | The model handles English and French itself. |
| `moonshine` | The served languages | Yes | No | Selects that language's model: an English model turns French audio into plausible but wrong English. |
| `tinyasr` | Languages advertised by the selected pack | Yes | Yes, for a unique match | Runs recognition in the selected language. |

Matching ignores case when exactly one spelling exists (`EN` selects `en`).
When a checkpoint has two spellings that differ only in case and neither is an
exact match, the code fails as ambiguous. The code must still be one the
backend serves.

Examples, each checked against the code by `tests/test_language_contract.py`
(Nemotron rows use the pinned default checkpoint; Moonshine rows assume a
server started with `--model medium-streaming@en,es`):

| Backend | `language` | Result |
|---|---|---|
| `mlx` | `en-US` | `en` |
| `mlx` | `EN` | `en` |
| `mlx` | `english` | `en` |
| `mlx` | `xx` | fails |
| `cohere` | `zh-TW` | `zh` |
| `cohere` | `pt-BR` | `pt` |
| `cohere` | `hi-IN` | fails |
| `nemotron` | `de` | `de` |
| `nemotron` | `EN` | `en` |
| `nemotron` | `af` | `af-ZA` |
| `nemotron` | `en-GB` | `en-GB` |
| `nemotron` | `ja` | fails |
| `nemotron` | `en_US` | fails |
| `moonshine` | `ES-mx` | `es` |
| `moonshine` | `fr` | fails |

For a blank or `auto` language Nemotron sends the checkpoint's exact `auto` key
if it has one; else the one key equal to `auto` ignoring case (for example
`AUTO`); else `""` (the checkpoint's default language), which is also what it
sends when there is no such key or when two or more case spellings exist and
none is exactly `auto` (for example `AUTO` and `Auto`). When mlx-audio
ignores the language (no prompt dictionary, or no prompt kernel), a blank or
`auto` language is sent as `auto`, and an explicit code is sent trimmed and
otherwise unchanged; the library ignores either.
Moonshine cannot detect a language; see [Language fallback](#language-fallback).

Backend-specific behaviour is set through `session.backend_options`, an object
validated against the keys the active backend declares; see
[the protocol](protocol.md#backend-options). Only Moonshine declares one
(`language_fallback`).

### Nemotron

Nemotron requires `mlx-audio>=0.6.13` and delegates each utterance to
`generate()`. For the default Nemotron 3.5 checkpoint, mlx-audio uses a single
encoder pass through 60 s and streams internally above 60 s. Clients still
receive the transcript after the utterance ends.

For a 16 kHz checkpoint, the server passes the waveform in memory. When the
checkpoint declares another rate or the rate is unavailable, the server puts
raw utterance audio (PII) in a private temporary WAV so mlx-audio can resample.
The WAV uses the same storage and cleanup boundary as Parakeet. See the
[decode diagnostics](operations.md#nemotron-decode-path-and-memory).

#### Nemotron checkpoint requirements

Use a `config.json` with `model_type` set to `nemotron_asr` or
`nemotron_asr_streaming`. The streaming format also needs `tokenizer.json` and
`processor_config.json`. The backend checks top-level
`*.safetensors` or falls back to `*.npz` when there are no safetensors files.
Shard sets must be complete in either format. mlx-audio reads the model
directory as a glob, so rename directories whose paths contain `*`, `?`, or
`[`. See [the shared snapshot checks](#prefetching-and-cache-checks).

### Cohere

Cohere Transcribe 2 (Apache-2.0) requires `mlx-audio>=0.6.13`. The backend
decodes once per commit and keeps the utterance in memory throughout: the
audio is a float32 array and is never written to a temporary file. mlx-audio splits audio longer than 35 s into windows. The server's
[default uncommitted audio limit](protocol.md#audio-buffer-limit) is 300 s.

- **Languages:** `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`,
  `pt`, `vi`, `zh`, matched by the shared
  [language contract](#language-handling-by-backend). mlx-audio returns no
  detected-language label. Cohere recommends passing the language for clips
  under 4 s. On both models, `auto` decoded the 2.2 s English test clip
  correctly.
- **Snapshot check.** Cohere requires `config.json` with
  `model_type: cohere_asr_v2`, `tokenizer.json`, and top-level
  `model*.safetensors` weights. The weight pattern excludes
  `fp8_scales.safetensors`. The loader merges the matching files, so when
  `model.safetensors.index.json` exists, its `weight_map` must name exactly those
  files. An unlisted file could overwrite tensors. With no index, the check
  catches incomplete shard sets but cannot identify stale files without shard
  names. See [the shared snapshot checks](#prefetching-and-cache-checks) for
  optional JSON files and the limits of cache validation.
- **`transcript_mode`:** `clean` (the default) drops fillers such as "um", "uh"
  and "you know" and most stutters; `verbatim` keeps them. Set
  `PIPECAT_STT_COHERE_TRANSCRIPT_MODE=verbatim` to change it. For a LaunchAgent,
  export it before `just stt-install cohere`: the installer writes it into the
  plist, because launchd gives the agent no other environment. A direct installer
  run must name the Cohere agent itself, or it reinstalls the default Whisper
  agent: `PIPECAT_STT_LABEL=pipecat.stt-server.cohere PIPECAT_STT_BACKEND=cohere
  scripts/install_stt_agent.sh install` (it skips the extra check
  `just stt-install` runs). Only `clean` and `verbatim` are accepted (case and
  surrounding spaces are ignored); anything else fails the install, and a server
  started with it exits with a configuration error. Export it on
  every reinstall, since an install without it renders the default. The two modes
  were checked on both models with synthetic speech only.

#### Choosing the 2B or Nano model

| | 2B (default) | Nano |
|---|---|---|
| Repo | `CohereLabs/cohere-transcribe-2.0` | `CohereLabs/cohere-transcribe-2.0-nano` |
| Size | 2.15B parameters | 0.45B parameters |

Both models take the same languages and settings. Use 2B by default and Nano
when memory or latency matters more. See the
[Cohere decode timings and memory measurements](benchmarks.md#cohere-decode-timings).

- **Switch the canonical agent to Nano.** Run
  `PIPECAT_STT_MODEL=CohereLabs/cohere-transcribe-2.0-nano just stt-install cohere`.
  This replaces `pipecat.stt-server.cohere` on port 10065.
- **Run both models.** Use the [installer directly](operations.md#per-backend-port-convention)
  for a second agent with its own label and endpoint. Set `PIPECAT_STT_BACKEND=cohere`
  and `PIPECAT_STT_MODEL` to that agent's model.
- **Check the running model.** [`server.status`](operations.md#checking-server-health)
  returns `backend: {name, model}`.
- **Configure a session.** Set `language` on the session. The agent fixes the
  model and `transcript_mode`. A nonempty result emits one final-sized `delta`
  followed by `completed`. An empty result emits `completed` alone.

### Moonshine

Moonshine Voice (`moonshine-voice`) runs on CPU and shares the default
environment. It buffers audio until `end()`, then decodes once and emits one
`delta` equal to `completed`; the wire protocol is unchanged. The first install
is `just stt-install moonshine` (port 9965). The `moonshine-voice==0.1.6` macOS
wheel is `macosx_15_0_arm64` only: macOS 14 or earlier, and Intel Macs, have no
matching wheel, so `uv sync --extra moonshine --inexact` fails there. The server
requires exactly `moonshine-voice==0.1.6` at start; any other installed
version fails with an `ImportError` that names the fix.

#### Model and language selection

`--model` is a spec, `[<arch>][@<lang>[,<lang>...]]`, default
`medium-streaming@en`. Examples: `medium-streaming@en`, `tiny-streaming@en,es`,
`@en,es` (first MIT model for each language). The served set is fixed at
startup; memory is the sum of the listed models, and nothing is downloaded for
a language outside it. Spec errors fail at start with a `ConfigError`.

#### Model licences

Licence guard: only MIT models are served, which means streaming archs for any
language and non-streaming archs for `en` only. A non-streaming non-`en` arch
is refused. Models are never shipped or bundled by this project; they come from
the package's own CDN (`download.moonshine.ai`), not the Hugging Face Hub. The
`moonshine-voice` package (not this project) prints a notice on stderr whenever
it downloads a model for a non-`en` language, naming its non-commercial
Moonshine Community License for some models. Whether a model's licence suits
your use is your call.

#### Language fallback

Moonshine chooses `en` for an automatic request if the agent serves `en`, or
the first listed language otherwise. An explicit language outside the served
set fails the decode. With `backend_options: {"language_fallback": true}`,
Moonshine logs the fallback and uses its default language, as it did
before 0.7.0. Moonshine downloads models only for languages it serves. See the
[language matching rules](#language-handling-by-backend).

`ja` and `zh` models are downloadable and servable with
`--model <arch>@ja`, but carry no verified-support claim, and line texts are
joined with a space, so their output reads with spaces (known limitation).

#### Cache and pinning

`prefetch --backend moonshine` (and `--check`) uses the
package's own manifest and verifies each file's CRC32C; it does not use
`HF_HOME`. The pinned wheel supplies the expected sizes and CRC32C values,
and `download.moonshine.ai` supplies the weights. CRC32C detects corruption
and a swapped download, but it is not a cryptographic digest, so it does not
defend against a deliberately crafted file. If a CRC32C cannot be computed (`google-crc32c` not importable),
`--check` and the repair fail instead of passing. A cached file that vanishes
during a repair (another prefetch removed it) counts as a cache miss and is
downloaded again. The files live under the
package's cache directory. If you set `MOONSHINE_VOICE_CACHE`, it must be an
absolute path; a relative one is refused with a `ConfigError`. There is no
Hugging Face revision: the exact `moonshine-voice==0.1.6` pin in
`pyproject.toml` fixes the model URLs, so moving it moves the models. Models
download from a CDN, so a CDN outage blocks a cold start; warm the cache with
`prefetch` before installing an agent. Local model paths are not supported.

#### Removing models

The server never deletes a healthy model. A same-size cached
file whose CRC32C does not match is the one exception: `prefetch` removes it
and downloads it once more. A model you no longer serve stays in the cache,
including after a `--model` change to another architecture. `prefetch --backend
moonshine --model <spec> --check --json` reports each model's directory
(`path`) and size (`size_bytes`) without using the network, so a deployment
tool can remove that directory. The optional `spelling-<lang>` model sits
beside it, outside the check. The cache is shared with any other program that
uses `moonshine-voice` (on macOS, `~/Library/Caches/moonshine_voice`), so
removing models is the operator's or the supervising tool's job.

#### Latency benchmark

See the [Moonshine latency benchmark](benchmarks.md#moonshine-latency) for the
command and measured intervals.

### TinyASR

TinyASR runs on CPU and decodes the buffered utterance on commit. It uses
Telegram's INT4 recognizer pack and Silero voice activity detection through
the official native runtime.

The Apple Silicon release wheel includes the ABI 10 runtime on macOS 15
or later. The `tinyasr` extra requires a release after 0.7.2. Install the
published extra in a Python 3.12 environment, then prefetch the English pack
before starting the server.

```bash
uv venv --python 3.12 .venv-tinyasr
uv pip install --python .venv-tinyasr/bin/python --no-build 'pipecat-local-stt-server[tinyasr]'
.venv-tinyasr/bin/python -E -P -m stt_server prefetch --backend tinyasr --json
HF_HUB_OFFLINE=1 .venv-tinyasr/bin/python -E -P -m stt_server serve --backend tinyasr \
  --host 127.0.0.1 --port 10165
```

The Toolbar pins the STT-server version and the hash of its platform wheel.
The wheel includes the dylib, the upstream Apache-2.0 license, and
`stt_server/_native/tinyasr/runtime.json` with the source revision, minimum
macOS version, ABI, and dylib SHA-256. The model files come from Hugging Face.

For a development checkout, custom runtime, or another platform, set
`PIPECAT_STT_TINYASR_LIBRARY` to an ABI 10 shared library built from the
official source. Its value takes precedence over the bundled runtime.
From the STT server checkout, with `uv` and Rust 1.101.0 installed:

```bash
git clone https://github.com/dkaraush/tinyasr.git ../tinyasr
git -C ../tinyasr checkout c2e03f26442ab2e4b9e14c3919a85eede2f86d84
(cd ../tinyasr && cargo +1.101.0 rustc --release --features c-api --lib --crate-type cdylib)
uv sync --extra tinyasr --inexact
export PIPECAT_STT_TINYASR_LIBRARY="$(cd ../tinyasr && pwd)/target/release/libtinyasr.dylib"
.venv/bin/python -E -P -m stt_server prefetch --backend tinyasr --json
HF_HUB_OFFLINE=1 .venv/bin/python -E -P -m stt_server serve --backend tinyasr \
  --host 127.0.0.1 --port 10165
```

On Linux use `libtinyasr.so` in the override.
For a persistent service, see [LaunchAgent installation](operations.md#installing-agents).

Set `PIPECAT_STT_TINYASR_PACK` to a [published pack's filename stem](https://huggingface.co/TelegramMessenger/TinyASR/tree/444b8ff30da9237f4b0e9532bf483d158dde40cb/models)
such as `fr-de` before running both prefetch and serve. The default, also used
for a blank value, is `en-es-it-pt`. Prefetch downloads two files from the pinned snapshot: the pack
(`<pack>.tzf.gz`) and `silero_vad.onnx.gz`. To use local files, pass
`--model /path/to/artifacts` with these files directly in that directory.
`prefetch --check` checks that both files are readable regular files. Startup
decompresses and validates them, with limits of 256 MiB for the decompressed
recognizer and 16 MiB for the decompressed VAD.

Send a session language supported by the selected pack. The default pack
accepts `en`, `es`, `it`, and `pt`. For Russian or Ukrainian, select
`en-ru-uk`. An omitted language or `auto` selects English
when available, or the pack's first advertised language. An unsupported
explicit language fails the utterance with `backend_error`.

## Models and revisions

`--model` is passed to the selected backend. When it is unset, the backend uses
the default in the table above. A mismatched repository fails at model load or
decode.

```bash
uv run --no-sync python -m stt_server serve --backend mlx \
  --model mlx-community/whisper-small \
  --socket-path ~/Library/Caches/pipecat-stt/stt.sock
```

For Hugging Face models, `serve` and `prefetch` look up the exact repository ID
in [`PINNED_REVISIONS`](../stt_server/backends/__init__.py). The registry pins the
Hugging Face defaults and Cohere Nano to commits. Other Hub repository IDs
follow their `main` branch. Supported local model paths follow the files on
disk. Kyutai accepts Hub repository IDs only. Both `prefetch` and `serve`
reject a local path with the same `ConfigError`. Moonshine uses its
[package version and model manifest](#cache-and-pinning).

To move a pin, update `PINNED_REVISIONS`, run live decode tests against the new
revision, and prefetch it before restarting agents.

Common Whisper choices:

| Model | Trade-off |
|---|---|
| `mlx-community/whisper-large-v3-turbo` | Default; strong accuracy/speed balance. |
| `mlx-community/whisper-large-v3` | Highest accuracy, slowest, most RAM. |
| `mlx-community/whisper-medium` | Middle accuracy and resource use. |
| `mlx-community/whisper-small` | Faster and lighter. |
| `mlx-community/whisper-base` | Fast with lower accuracy. |
| `mlx-community/whisper-tiny` | Fastest and least accurate. |

Compatible `mlx-community` forks and quantised variants can also be passed as
`--model`; this list is not an allowlist. Use `python -m stt_server status` to
confirm the backend and model loaded by a running server.

## Prefetching and cache checks

Production backends download their checkpoints on first use. `prefetch` warms
the cache before a server starts; `--check` inspects the cache without network
access.

```bash
uv run --no-sync python -m stt_server prefetch --backend parakeet
uv run --no-sync python -m stt_server prefetch --backend parakeet --check
uv run --no-sync python -m stt_server prefetch --backend mlx \
  --model mlx-community/whisper-small --json
```

Hugging Face models are stored in the standard cache (`HF_HOME` /
`HF_HUB_CACHE`). Moonshine uses its [own cache](#cache-and-pinning).
For backends that support local models, a value beginning with `/`, `./`,
`../`, or `~`, or an existing relative path, is treated as a model directory,
except that a pinned repository ID always resolves to the Hub repository (MLX
Whisper, Parakeet, Nemotron, Cohere, and TinyASR apply the same rule and
completeness check, when serving). Local models are never
downloaded. Kyutai accepts Hub repository IDs only and rejects local paths in
`prefetch` and `serve`. To select a local directory named like a pinned
repository, pass an explicit path such as `./<dir>`.

`--check` reports `cached: true` when a local or cached Hub snapshot passes the
backend's file and configuration checks. Fetch and serve both apply the checks
for MLX Whisper, Parakeet, Nemotron, Cohere, and TinyASR. A failed snapshot
check during fetch or serve raises a `FileNotFoundError` tagged as an invalid
model. Supervised startup reports it as `ModelInvalidError`. Checks look at
the top level of the snapshot directory, or its `models/` subdirectory for a
TinyASR Hub snapshot:

- Every file the loader opens is a usable file: a regular file, or a link to
  one, that this user can read. A directory, a FIFO, a broken link or an
  unreadable file at that name fails the check, even for a file the loader
  opens only when it is present (Cohere's `processor_config.json`, the
  `hf_quant_config.json` sidecar), which must also parse to a JSON object.
- Weights: when the loader merges several files, a set of Hugging Face shards
  (`model-00001-of-00002.safetensors` and so on) must be complete, and a
  weight index, when present, must name exactly the weight files on disk.
  MLX Whisper opens `weights.safetensors` whenever it exists, and
  `weights.npz` only when it does not, so a broken `weights.safetensors`
  fails the check even beside a good `weights.npz`.
- MLX Whisper, Parakeet, Nemotron, and Cohere require `config.json` to parse
  to a JSON object. For Nemotron and Cohere its
  `model_type` must be one the backend serves, and the snapshot must not
  carry what makes mlx-audio load it as Phonon instead (a Phonon
  `config_schema` or a `packed_manifest.json`).
- TinyASR checks the selected recognizer pack and Silero VAD gzip files.

The check leaves weight contents unverified. A snapshot can pass and still
fail to load. Run a [supervised smoke test](testing.md#supervised-smoke-test)
with that backend and model to verify loading and transcription. Nemotron and
Cohere pass the configured architecture to mlx-audio, load in strict mode,
and verify the resulting model class. A missing parameter fails the strict
load (verified with both pinned checkpoints on mlx-audio 0.6.10). MLX Whisper
and Parakeet leave tensor failures to the model loader or decoder.

```bash
uv run --no-sync python -m stt_server prefetch --backend parakeet \
  --model ~/models/parakeet --check
```

`--check` exits zero when the probe itself succeeds; read `cached` for the
answer. With `--json`, stdout contains one event per line:

| Event | Fields |
|---|---|
| `start` | `repo`, `revision`, `kind` |
| `progress` | `repo`, `downloaded_bytes`, `total_bytes`, `files_done`, `files_total` |
| `done` | `repo`, `path`, `size_bytes` |
| `complete` | `backend`, `model`, `cached`, `size_bytes` |
| `check` | `repo`, `revision`, `kind`, `required`, `cached`, `path`, `size_bytes` |
| `summary` | `backend`, `model`, `cached`, `size_bytes` |
| `error` | `code`, `message`, `repo` |

For TinyASR, `check`, `summary`, and `complete` also carry `pack`, the selected
language pack. TinyASR `size_bytes` counts the selected model pack and Silero VAD at their
stored sizes. Other packs in the same cache directory are excluded.

For a moonshine multi-language spec that `serve` refuses, `prefetch` fails
before any model downloads, and the `error` event's
`repo` names the first listed language that fails, as
`moonshine-voice/<arch>-<lang>` (`default` for an omitted arch), such as
`moonshine-voice/medium-streaming-es` for `medium-streaming@en,es`.

Progress counts only files this run must download. Cached files are excluded
from `total_bytes` and `files_total`; resumed partial bytes count toward
`downloaded_bytes`. The final progress event equals its totals, including an
all-zero event when everything was cached. The schema matches the sibling
`pipecat-local-tts-server` prefetch channel. Stable error codes are documented
under [Supervised process errors](architecture.md#stable-process-error-codes).

## Whisper hallucination suppression

The MLX Whisper backend forwards four decode options to
`mlx_whisper.transcribe()`. Defaults match reference Whisper except
`condition_on_previous_text`, which is disabled to prevent hallucinated text
from reinforcing itself across chunks.

Canonical `PIPECAT_STT_*` variables win over deprecated `KODA_STT_*` aliases.
For numeric and boolean knobs, a present but empty canonical value resolves to
the default instead of falling through to the alias.
The boolean parser accepts `1`/`true`/`yes`/`on` case-insensitively. Every other
value, including `False`, `0`, empty, or unset, resolves to `False`.

| Variable | Default | Purpose |
|---|---:|---|
| `PIPECAT_STT_WHISPER_CONDITION_ON_PREVIOUS_TEXT` | `False` | Keep previous output out of the next decoder prompt. Leave this `False`. |
| `PIPECAT_STT_WHISPER_COMPRESSION_RATIO_THRESHOLD` | `2.4` | Re-decode highly compressible, repetitive output. |
| `PIPECAT_STT_WHISPER_LOGPROB_THRESHOLD` | `-1.0` | Reject low-confidence segments. |
| `PIPECAT_STT_WHISPER_NO_SPEECH_THRESHOLD` | `0.6` | Drop likely-silence segments. |

After decoding, `stt_server.text_quality.is_degenerate` drops a segment when
its dominant case-folded unigram exceeds the configured ratio and it contains
enough tokens. Defaults are calibrated above the original corpus p99.5 so short
backchannels are not rejected.

| Variable | Default | Purpose |
|---|---:|---|
| `PIPECAT_STT_WHISPER_DEGENERATE_TOKEN_RATIO` | `0.40` | Dominant-token share above which a segment is dropped. Raise toward `0.45` first if monitoring shows excessive drops. |
| `PIPECAT_STT_WHISPER_DEGENERATE_MIN_TOKENS` | `10` | Minimum segment length before the ratio check applies. |

The older `KODA_TEXT_QUALITY_DEGENERATE_*` and
`KODA_STT_WHISPER_DEGENERATE_*` names remain deprecated compatibility aliases.
New deployments should use `PIPECAT_STT_WHISPER_DEGENERATE_*`.
