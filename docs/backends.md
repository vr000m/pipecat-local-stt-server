# Backends and models

> Backend selection, model management, prefetching, and decode tuning for
> [pipecat-local-stt-server](../README.md). For persistent multi-backend
> deployment, see [Operations](operations.md#multi-backend-operation).

- [Choose and install a backend](#choosing-a-backend)
- Configure [Nemotron](#nemotron), [Cohere](#cohere), or [Moonshine](#moonshine)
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
and uses its own `.venv-kyutai`. On cancellation, Kyutai stops at the next 80 ms
frame. The other backends finish a decode once the model call has started. Every
backend skips a cancelled decode that is still queued behind another one: it
leaves the queue within about 50 ms, copies none of its audio and frees its
buffer. Cohere, Nemotron, Parakeet, Moonshine and Kyutai also skip the decode
when the cancel lands during the first model load (Kyutai checks before its first
frame). MLX Whisper skips it only when the cancel lands during the first model
download: `mlx_whisper.transcribe` loads the weights itself, inside the decode.

### Language handling by backend

A client `language` of `auto`, blank or missing is accepted by every backend.
Other values differ, as seen with synthetic English and French clips on mlx
0.32.5 and mlx-audio 0.6.10 (2026-12-11):

| Backend | A valid code | An invalid code (`xx`) | Notes |
|---|---|---|---|
| `mlx` | Forces that language | `BACKEND_ERROR` | `EN` is accepted. `en` on French audio returns an English translation. |
| `parakeet` | Ignored | Ignored | Always detects; French audio decodes with any value. |
| `nemotron` | Used as a prompt | `BACKEND_ERROR` | Codes are case-sensitive: `EN` fails. A code that does not match the audio (`fr` on English) returns an empty transcript, not an error. |
| `cohere` | A hint | `BACKEND_ERROR` | `EN` is accepted, and a region tag is reduced to its language (`en-US` is `en`). A wrong hint still decoded French audio correctly on Nano. |
| `kyutai` | Ignored | Ignored | The model handles English and French itself. |
| `moonshine` | Selects that language's model | Falls back, logged | With `--model medium-streaming@en,es`, `es` selects the Spanish model. `auto`, blank and an unserved code select `en` if served, else the first listed language; see [Language fallback](#language-fallback). An English model turns French audio into plausible but wrong English. |

Offer clients only the codes the active backend supports, and use `auto` when
the language is unknown. The inconsistency is known; a shared language contract
is a follow-up.

### Nemotron

Nemotron requires `mlx-audio>=0.4.4`. When mlx-audio's `generate()` encodes in
streaming chunks, the backend can decode a 50 ms to 60 s utterance in a single
encoder pass. A load-time check disables that path for the process if
`generate()` already decodes in one pass, the attention window would differ,
the audio front end uses a sample rate other than 16 kHz, or the installed
mlx-audio is incompatible. Utterances outside that duration range and failed
one-shot decodes fall back to `generate()`.

The `generate()` path writes raw utterance audio (PII) to a private temporary
WAV with the same storage and cleanup boundary as Parakeet. The one-shot path
uses more memory as clip length grows, which is why it has a 60 s limit. See the
[measured timings and memory](benchmarks.md#nemotron-decode-timings) and
[decode diagnostics](operations.md#nemotron-decode-path-and-memory).

### Cohere

Cohere Transcribe 2 (Apache-2.0) requires `mlx-audio>=0.6.10`. The backend
decodes once per commit and keeps the utterance in memory throughout: the
audio is a float32 array and is never written to a temporary file. mlx-audio splits audio longer than 35 s into windows. The server's
[default uncommitted audio limit](protocol.md#audio-buffer-limit) is 300 s.

- **Languages:** `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`,
  `pt`, `vi`, `zh`. A client `auto`, blank or missing `language` means detect.
  mlx-audio returns no detected-language label. A BCP-47 tag is reduced to its
  primary language, case-insensitively, with `-` or `_` as the separator:
  `en-US` is `en`, `pt-BR` is `pt`, and `zh-CN`, `zh-TW` and `zh-Hant` are all
  `zh`, the model's only Chinese code. An unsupported language, with or without a
  region (`hi`, `hi-IN`), fails the decode with `BACKEND_ERROR`. Cohere recommends passing the language for clips
  under 4 s. On both models, `auto` decoded the 2.2 s English test clip correctly.
- **Snapshot check:** before loading, the backend checks the snapshot with the
  rule `prefetch --check` uses: a `config.json` with `model_type: cohere_asr_v2`,
  `tokenizer.json` and the weights its loader reads, top-level
  `model*.safetensors` (so never the calibration-only `fp8_scales.safetensors`).
  mlx-audio picks the model from `config.json`, so a checkpoint of another
  architecture, or a config that does not parse, fails here instead of serving
  as Cohere. The loader ignores the index and merges every such
  file, so with `model.safetensors.index.json` the names in its `weight_map`
  must be exactly those files: a listed file missing from disk fails, and so does
  an unlisted one, which would overwrite tensors. Every shard set
  (`model-00001-of-00002.safetensors`) must be complete, with or without an index:
  a lone shard fails. With no index, a stale plain file (not shard-named) cannot
  be detected. A snapshot that fails is reported as `ModelInvalidError` and
  nothing loads. Every file the check reads must be a regular file, or a
  symlink to one, that the server can read. A directory, a FIFO, a dangling
  symlink or an unreadable file fails the check, and is never opened. That
  includes `processor_config.json` and `hf_quant_config.json` when present: the
  loader reads them only if they exist, so they may be absent, but a present one
  must be a JSON object (`[]` loads and then fails). Nemotron
  applies the same rule to any top-level `*.safetensors`, with a `config.json`
  whose `model_type` is `nemotron_asr` or `nemotron_asr_streaming`, the two
  formats its decode paths serve (the streaming format needs `mlx-audio` 0.5.9
  or later; the extra's floor, 0.4.4, cannot load it, so the check refuses it
  there). Any other `model_type`, or none, fails the
  check: mlx-audio would otherwise load whatever architecture the config names,
  including ones that run code from the model repository, under the Nemotron
  backend. It accepts top-level `*.npz` weights when there
  is no safetensors file, as mlx-audio's loader does, and their shard sets must
  be complete too. That loader treats the directory's own path as a glob, so a
  Nemotron model directory whose path contains `*`, `?` or `[` fails the check
  (`/models/run[1]` would be read as `/models/run1`); rename it. A Nemotron checkpoint whose
  `config.json` has `model_type: nemotron_asr_streaming` also needs
  `tokenizer.json` and `processor_config.json`, which mlx-audio reads for that
  format only. For both backends the server then tells mlx-audio which
  architecture to load, rather than letting it guess from the directory name,
  loads strictly, and refuses a loaded model of any other class. A pinned default always loads its
  pinned Hub snapshot, even if the working directory has a directory of that
  name; pass `./<dir>` for a local checkpoint.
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

Moonshine has no language identification, so a client `auto`, blank
or missing `language` silently means `en` if served, else the first listed
language. This departs from the uniform "auto means detect" contract of the
other backends. A region suffix is stripped (`en-US` is `en`). An unserved
language is logged as an error and falls back the same way; it never fails the
request. `ja` and `zh` models are downloadable and servable with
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
except that a pinned default repository ID is always the Hub repository (MLX
Whisper, Parakeet, Nemotron and Cohere apply the same rule, and the same
completeness check, when serving). Local models are never
downloaded. Kyutai accepts Hub repository IDs only and rejects local paths in
`prefetch` and `serve`.

`--check` reports a snapshot, local or cached from the Hub, as cached only when
the backend's completeness rules pass. These are the same rules the server
applies before it loads, so a model `--check` calls cached is one the server
will start; fetch mode raises `ModelInvalidError` when they fail. Only the top
level of the snapshot directory counts:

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
- `config.json` parses to a JSON object. For Nemotron and Cohere its
  `model_type` must be one the backend serves, and the snapshot must not
  carry what makes mlx-audio load it as Phonon instead (a Phonon
  `config_schema` or a `packed_manifest.json`).

The check works at the level of file names and file types; it never opens a
weight file to see which tensors it holds. That is left to loading. Nemotron
and Cohere load in mlx-audio's strict mode, so a weight file that is present
but lacks a parameter makes the load fail rather than leave that parameter at
its random initial value (verified with both pinned checkpoints on mlx-audio
0.6.10). MLX Whisper and Parakeet have no strict option, so for them a weight
file with the right name but missing tensors is found only when the model
loads or decodes.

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
