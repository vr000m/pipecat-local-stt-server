# Benchmarks

Use the runnable comparisons to measure your own setup. The recorded Cohere and
Nemotron results describe specific environments and clips.

- [Dependency update regression check](#dependency-update-regression-check)
  compares repeated ASR decodes across lockfiles.
- [2026 year-end ASR comparison](#2026-year-end-asr-comparison) reports
  corpus WER, commit-to-first-text latency, and model artifact size.
- [Whisper versus Parakeet](#ab-benchmark-whisper-vs-parakeet) measures word
  error rate and commit-to-result latency across two live servers.
- [Moonshine latency](#moonshine-latency) measures paced commit-to-result
  latency on one live server and library flush time in-process.
- [0.7.0 snapshot follow-up comparison](#070-snapshot-follow-up-comparison)
  records seven model configurations before and after the PR #29 code changes.
- [Recorded decode timings](#recorded-decode-timings) cover warm in-process
  decode and memory for Cohere and Nemotron.

## Dependency update regression check

Run [the dependency benchmark](../scripts/benchmark_dependency_updates.py)
from each checkout's locked virtual environment on the same Apple Silicon
machine. Prefetch the backend's default model and use the same synthetic or
consented mono PCM16 WAVs at 16 kHz in both runs. Kyutai needs its own Python
3.12 environment. The tool checks that each decode completes with text and
saves times and audio hashes without saving the transcript.

```bash
# Run from the candidate checkout. Point each interpreter at its own environment.
BASE=/path/to/baseline
SCRIPT=scripts/benchmark_dependency_updates.py
HF_HUB_OFFLINE=1 "$BASE/.venv/bin/python" "$SCRIPT" measure \
    --backend nemotron --wav /tmp/speech-5s.wav /tmp/speech-61s.wav \
    --build "$(git -C "$BASE" rev-parse HEAD)" --out /tmp/stt-baseline.json
HF_HUB_OFFLINE=1 .venv/bin/python "$SCRIPT" measure \
    --backend nemotron --wav /tmp/speech-5s.wav /tmp/speech-61s.wav \
    --build "$(git rev-parse HEAD)" --out /tmp/stt-candidate.json
python3 "$SCRIPT" compare /tmp/stt-baseline.json /tmp/stt-candidate.json
```

Each clip gets one warm-up and five timed decodes by default. Timing starts
at the end-of-utterance commit and stops at the completed transcript. The
comparison reports the median and range, plus one first transcript measured
from backend startup and peak process RSS. The first-transcript result is a
diagnostic. By default, a clip fails the check when its warm median rises by
more than both 10% and 20 ms. RSS fails when it rises by more than both 10%
and 64 MiB. Compare exits 1 for a regression and 2 for invalid inputs.
Repeat flagged cases in alternating order on an idle machine to check that a
slowdown persists. Keep the JSON reports with the source WAVs.

## 2026 year-end ASR comparison

Use [the year-end benchmark](../scripts/benchmark_asr_year_end.py) to compare
local WebSocket servers one at a time on the same 16 kHz mono PCM16 WAVs and
same-stem text references. Start each server with the backend, model, and
runtime you intend to measure. For Kyutai, use its separate locked Python
3.12 environment. The example assumes [TinyASR](backends.md#tinyasr) is
running on port 10165 with the default pack. Use a server build that reports
the loaded TinyASR pack. Set `MODEL_DIR` from the `path`
in the JSON `check` event with `cached: true`.

```bash
MODEL_DIR=$(.venv-tinyasr/bin/python -E -P -m stt_server prefetch --backend tinyasr --check --json |
  jq -er 'select(.event == "check" and .cached == true) | .path')
SERVER_BUILD=$(.venv-tinyasr/bin/python -E -P -c \
  'from importlib.metadata import version; print("pipecat-local-stt-server==" + version("pipecat-local-stt-server"))')
```

If this produces no path, prefetch the TinyASR pack and repeat the check.
Prefetch's `--check` can exit successfully even when the pack is missing.
Before comparing, set `PARAKEET_REPORT` to an existing Parakeet report
produced with this script on the same machine, server build, corpus, and
measurement settings. Set `BENCH_MACHINE` to a label for the hardware you used.

```bash
BENCH=scripts/benchmark_asr_year_end.py
REPORT_DIR=$(mktemp -d "${TMPDIR:-/tmp}/stt-year-end.XXXXXX")
.venv-tinyasr/bin/python "$BENCH" measure \
  --backend tinyasr --model TelegramMessenger/TinyASR --label "TinyASR INT4" \
  --tinyasr-pack en-es-it-pt \
  --uri ws://127.0.0.1:10165 --corpus /path/to/corpus --out "$REPORT_DIR/tinyasr.json" \
  --build "$SERVER_BUILD" --machine "${BENCH_MACHINE:?Set BENCH_MACHINE to your hardware label}" \
  --model-revision 444b8ff30da9237f4b0e9532bf483d158dde40cb \
  --runtime tinyasr=c2e03f26442ab2e4b9e14c3919a85eede2f86d84 \
  --artifact "$MODEL_DIR/en-es-it-pt.tzf.gz" \
  --artifact "$MODEL_DIR/silero_vad.onnx.gz"

.venv-tinyasr/bin/python "$BENCH" compare "$REPORT_DIR/tinyasr.json" "${PARAKEET_REPORT:?Set PARAKEET_REPORT to a matching Parakeet report}"
```

Use a numeric loopback address such as `127.0.0.1` or `[::1]`. The runner
connects directly, rejects redirects and URI userinfo, and reads an optional
bearer token from `STT_WS_TOKEN`. It checks server identity, including the
loaded TinyASR pack, before it requests English. To benchmark another pack,
choose one that supports English. Set `PIPECAT_STT_TINYASR_PACK` to its
filename stem when configuring the server and checking the cache. Pass the
same stem to `--tinyasr-pack` and list its artifact in place of `en-es-it-pt.tzf.gz`.
For TinyASR, the artifacts must be exactly that pack and `silero_vad.onnx.gz`.
The runner sends each file without real-time pacing.
It repeats the first clip for warm-up (`--warmups`, default 2), then measures
each clip once. `--timeout` (default 60) limits the seconds for connecting and
for each utterance. Exceeding it fails the run.
TTFT is elapsed wall-clock time from sending commit
to receiving the first nonempty text event. These backends currently send
their first text after the decode finishes. Use p50 and nearest-rank p95 to
describe the distribution of the observed warm requests. Corpus WER divides
total word edits by total reference words. It lowercases both texts and splits
them at runs of characters other than word characters and straight apostrophes.
For example, `one-two` counts as two words. Empty final transcripts contribute
all their reference words as deletions and have no TTFT sample. `compare`
accepts only a complete report that `measure` could have written. It rejects
missing or extra fields, duplicate clip IDs, counts above the scoring limits
below, and a summary that differs from its samples.

List the model files the server uses, including required auxiliary models
and tokenizer files. The runner counts logical file bytes, follows cache
symlinks, and keeps compressed artifacts at their stored size. Omit runtime
libraries, documentation, and weights for other configurations. Record the
exact revisions and runtime versions of the process you start. For a server
installed from a release, set `--build` to its package pin,
`pipecat-local-stt-server==<version>`, as `SERVER_BUILD` does above. For a
source-built server, use the commit ID of its checkout. `compare` requires the
same `--build` text in every report.

Reports contain timings, counts, and input hashes. Use a dedicated output
path separate from all corpus and model inputs. Keep `.wav` report names out
of the corpus directory. The guard rejects case and Unicode variants of missing
input names in the same directory. The destination must be absent or contain a
year-end benchmark report. A new measurement reserves the destination before
reading corpus contents. Only the latest reservation can publish there, and
comparison rejects reports from running, interrupted, and failed measurements.
The runner checks the destination again just before it writes, but it can still
replace a file that another program moves there at that same moment.
WAVs must contain at most 300 seconds of PCM16 mono audio at 16 kHz. A WAV that
ffmpeg wrote to a pipe records no length, so the runner cannot detect that it was
cut short. Each reference and
server text event is limited to 16 KiB of UTF-8 text. Each reference and final
transcript is limited to 2,048 normalized words for scoring. Invalid inputs or
transport failures produce a failed report once the destination is reserved.

For equivalent hardware measurements, run each configuration on the same
machine. `compare` requires every report to have the same `--machine` text and
`platform.platform()` string. It also requires matching build labels,
measurement settings, and ordered PCM and reference hashes.

### Recorded year-end results

The 2026 comparison used macOS 27.2.1 on a 16-core Apple M4 Max with 128 GB
of unified memory, Python 3.12.7, and WebSockets 16.1.1. Each configuration
ran on its own supervised loopback server. Both Cohere models used clean
mode. TinyASR used the `en-ru-uk` INT4 pack, which is no longer the
default (see [TinyASR language packs](#tinyasr-language-packs)), one CPU thread, and the native
file API's default beam of four.

The corpus was 80 utterances from LibriSpeech test-clean,
with two clips from each of its 40 speakers. We picked the two lowest SHA-256
digests of `stt-2026:<clip-id>` per speaker, then sorted by clip ID. FFmpeg 9.1
converted each FLAC to 16 kHz mono PCM16. The reference for each utterance came
from the corresponding line of its chapter's transcript. The selected corpus
contains 1,790 reference words across 668.86 seconds of read English. [OpenSLR LibriSpeech corpus](https://openslr.org/12/).
The corpus was prepared outside this repository, which has no script for it. To
rebuild the corpus, follow the source archive, selection rule, and conversion
described here.

The OpenSLR archive checksum was `32fa31d27d2e1cad72775fee3f4849a9`.
The ordered corpus digest was `1312afaba0969293bf52c4a3725a79b06e7d7c239a30e826c077c525345d6a9d`.
It hashes a compact UTF-8 JSON array of `[clip ID, PCM SHA-256, reference SHA-256]`
rows. Reference hashes use the stripped transcript text.

These results came from the benchmark runner at `3470b0f`. Later commits changed
its input, report, and token checks, along with LaunchAgent setup and snapshot
validation. Whisper used mlx-whisper 0.4.3, Parakeet used
parakeet-mlx 0.8.2, and Nemotron and Cohere used mlx-audio 0.6.13. These ran on
MLX 0.33.0. Kyutai used moshi-mlx 0.3.0 and MLX 0.26.5. Moonshine used
moonshine-voice 0.1.6. TinyASR used native revision
`c2e03f26442ab2e4b9e14c3919a85eede2f86d84` built with Rust 1.101.0.

Each pass returned text for all 80 clips per model. WER and measured model
bytes matched across passes. The table shows the second pass on December 31.
Spot CPU-idle checks immediately before startup ranged from 29% to 87%, and
CPU load also changed during the pass. For example, Moonshine's median TTFT
was 1,586.9 ms on the first pass and 582.8 ms on the second. These are
point-in-time latencies on this Mac.

| Model | Artifact revision | WER | TTFT p50 (ms) | TTFT p95 (ms) | Model (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| TinyASR INT4 (`en-ru-uk`) | `444b8ff` | 4.13% | 107.6 | 375.6 | 33.70 |
| Moonshine medium-streaming | `quantized_26_11_02` | 3.24% | 582.8 | 2759.3 | 256.83 |
| Cohere Transcribe 2 Nano | `bb5db01` | 1.56% | 79.8 | 137.5 | 871.64 |
| Nemotron 3.5 ASR 0.6B | `e550040` | 3.07% | 110.9 | 263.2 | 1217.56 |
| Whisper large-v3-turbo | `a4aaeec` | 2.18% | 534.5 | 1024.9 | 1539.21 |
| Kyutai STT 1B | `2b99572` | 3.74% | 2010.5 | 5399.4 | 2253.71 |
| Parakeet TDT 0.6B v3 | `ed2b7e8` | 1.84% | 210.6 | 311.0 | 2392.32 |
| Cohere Transcribe 2 | `e317dfd` | 1.51% | 249.7 | 432.9 | 4097.61 |

TinyASR used 35,337,796 bytes across its recognizer and VAD. It was the smallest
configuration on this corpus. Cohere Transcribe 2 had the fewest word edits
(27 of 1,790 reference words), and Cohere Nano had the lowest observed median
TTFT in the second pass.

### TinyASR language packs

On 2027-01-01 we compared the two TinyASR packs in English on the same
80-clip corpus and Mac. Both servers ran the wheel CI built from `b1387f9`.
We ran two passes per pack in alternating order. WER was identical in both
passes, and the table shows the range for latency.

| Pack | WER | Word edits | TTFT p50 (ms) | TTFT p95 (ms) | Model (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `en-es-it-pt` (default) | 4.58% | 82 of 1,790 | 90.5-90.6 | 332.2-334.7 | 32.56 |
| `en-ru-uk` | 4.13% | 74 of 1,790 | 107.5-108.0 | 383.2-384.8 | 33.70 |

The corpus is too small to separate the packs on accuracy: the 95% interval for
the WER difference is -0.22 to +1.09 points (bootstrap over speakers). We did
not measure accuracy in the other languages. One synthetic clip in each of
Spanish, Italian, and Portuguese transcribed correctly with `en-es-it-pt`.

## A/B benchmark: Whisper vs Parakeet

Start live Whisper and Parakeet servers. [The benchmark script](../scripts/benchmark_asr_ab.py)
sends the same corpus to both endpoints without real-time pacing. It reports
per-utterance and aggregate word error rate (WER) and latency from commit to the
terminal transcription event. It checks that each endpoint answers and reports
the expected backend before benchmarking.

The mean and median WER for each backend use its successful decodes with a
`.txt` reference. Clips without a reference contribute latency only. A `.txt`
entry that is not a regular file, such as a directory, counts as missing. Failed
decodes count towards `failures` and are excluded from both aggregates, so the
two summaries can cover different clips. Check the failure counts and compare
per-utterance results for clips both backends completed. The command can exit
zero even if every decode failed. Check the report before using the results.

If the endpoints require authentication, set `STT_WS_TOKEN`. The script uses
that one token for both endpoints.

```bash
# Default agents use loopback TCP. The URI flags override the socket flags.
uv run --no-sync python scripts/benchmark_asr_ab.py --corpus path/to/corpus \
    --whisper-uri ws://127.0.0.1:9565 --parakeet-uri ws://127.0.0.1:9765

# Socket agents: with no endpoint flags the script defaults to
# ~/Library/Caches/pipecat-stt/stt.sock and .../parakeet.sock
# (override with --whisper-socket / --parakeet-socket).
uv run --no-sync python scripts/benchmark_asr_ab.py --corpus path/to/corpus

# Write a full JSON report alongside the console summary.
uv run --no-sync python scripts/benchmark_asr_ab.py --corpus path/to/corpus \
    --whisper-uri ws://127.0.0.1:9565 --parakeet-uri ws://127.0.0.1:9765 \
    --json-out path/to/corpus/asr_ab.json
```

The corpus is a directory of `.wav` files (16 kHz mono PCM16) with optional
same-stem `.txt` reference transcripts. Use synthetic or consented recordings
and keep the corpus outside the repo. The script refuses corpus directories,
clips, and paired references that resolve under `docs/benchmarks` or
`~/koda-data` unless `--allow-pii-corpus` is passed. Both benchmark runners
check protected directory identities when opening each input. The corpus
directory must be readable for listing, and its ancestors need search access.
Symlinks to allowed inputs work when their resolved paths stay stable during
the open.
The year-end runner always applies the protected-directory check. The A/B
JSON report includes per-utterance text, so keep it with the corpus.

## Moonshine latency

[The benchmark script](../scripts/benchmark_moonshine_latency.py) uses a running
Moonshine server and the local Moonshine extra. It reports p50 from commit to
`transcription.completed` for 3, 5, and 10 s clips sent in real time. It also
measures the Moonshine library's `stop()` flush after a streamed feed. It
uses audio from the package's `two_cities.wav` by default, takes ten samples
per length, and drops the first sample from each set.

```bash
uv sync --extra moonshine --inexact
uv run --no-sync python scripts/benchmark_moonshine_latency.py \
    --uri ws://127.0.0.1:9965/
```

Use `--socket <path>` for a Unix socket endpoint, `--auth-token-file` or
`STT_WS_TOKEN` for authentication, and `--json-out <path>` to save results
(wire latency is `one_shot_p50_s`). Pass comma-separated positive integers to
`--lengths` or select a source file with `--wav`.
The script verifies the reported backend before sending audio and fails on a
server error or a 60 s wait for a terminal event.

The wire result uses the model served by the agent. The flush test loads a
separate English `medium-streaming` model by default. When comparing against an
English agent that serves a different streaming architecture, pass that
architecture with `--arch` to match it in the flush test. Use `--skip-flush`
to measure only the wire path. A custom PCM16 WAV must cover the longest
requested length.

<a id="regression-check-against-main-070"></a>

## 0.7.0 snapshot follow-up comparison

On 2026-12-14, the harness started supervised-style servers for six ASR
backends at the PR #28 merge (`1a5105e`) and at the last code commit in PR #29
(`7343a7b`), with two models for Cohere. Both revisions are part of 0.7.0. It
sent three synthetic macOS `say` clips
(4.8 s, 14.4 s, and 73.2 s, 16 kHz mono) through the Unix-socket client. Each
latency is the median of five warm commit-to-completed decodes after one
discarded decode. The 4.8 s column uses `language` unset. Both revisions ran on
the same Apple silicon machine. The recorded versions were mlx 0.32.5,
mlx-audio 0.6.10, and parakeet-mlx 0.8.0.

Each cell shows `1a5105e` / `7343a7b`. Latency is in seconds. For RSS, the
harness took one process reading per configuration at each revision.

| Backend and model | 4.8 s clip | 14.4 s clip | 73.2 s clip | RSS |
|---|---|---|---|---|
| `mlx` | 1.00 / 0.75 | 3.22 / 3.07 | 1.95 / 2.06 | 1792 / 1790 MB |
| `parakeet` | 0.20 / 0.19 | 0.26 / 0.27 | 1.00 / 0.99 | 822 / 1020 MB |
| `nemotron` | 0.11 / 0.14 | 0.32 / 0.34 | 5.46 / 5.83 | 1379 / 1377 MB |
| `cohere` (2B) | 0.17 / 0.19 | 0.38 / 0.37 | 1.67 / 1.64 | 4256 / 4256 MB |
| `cohere` (Nano) | 0.12 / 0.10 | 0.15 / 0.17 | 0.66 / 0.62 | 1013 / 1012 MB |
| `moonshine` | 0.33 / 0.31 | 0.92 / 0.90 | 4.91 / 4.76 | 1012 / 1052 MB |
| `kyutai` | 1.59 / 1.41 | 3.96 / 3.62 | 16.7 / 16.3 | 2404 / 2398 MB |

On the 73.2 s clip, Nemotron's median rose from 5.46 s to 5.83 s. On the 4.8 s
clip, Whisper's median fell from 1.00 s to 0.75 s. Parakeet's RSS rose from
822 MB to 1020 MB with the same mlx-audio and parakeet-mlx versions. The table
records point-in-time results. Assessing whether the differences persist would
require repeated runs with saved samples. The harness and individual timings
are absent from the repository.

The transcripts matched across revisions except for Whisper on the 14.4 s clip.
Whisper's temperature fallback produced four variants in five runs at
`1a5105e` and three at `7343a7b`.

## Recorded decode timings

These are point-in-time measurements. The timing tables have no committed
reproduction script. Re-measure in the target environment after an mlx-audio
upgrade if you use the results for capacity or latency estimates.

### Cohere decode timings

Warm decode time for one utterance through the Cohere backend, measured
in-process with synthetic English clips (mlx 0.32.5, mlx-audio 0.6.10, Apple
silicon). Each figure is one warm decode after a first decode in the same
process. `auto` and `en` gave identical text on every clip. The peak column
reports MLX allocation from `mx.get_peak_memory()`. Use process RSS separately
when estimating the full server footprint.

| Clip | 2B decode | 2B peak | Nano decode | Nano peak |
|---|---|---|---|---|
| 2.2 s | 0.07 s | 4.05 GB | 0.03 s | 0.89 GB |
| 8.4 s | 0.13 s | 4.09 GB | 0.06 s | 0.91 GB |
| 36 s | 0.50 s | 4.19 GB | 0.22 s | 1.02 GB |
| 120 s | 1.5 s | 4.23 GB | 0.66 s | 1.04 GB |
| 300 s | 3.8 s | 4.24 GB | 1.7 s | 1.06 GB |

The 2B is `CohereLabs/cohere-transcribe-2.0` and Nano is
`CohereLabs/cohere-transcribe-2.0-nano`. The weights alone take 4.04 GB (2B) and
0.87 GB (Nano). At 300 s, the measured peak is about 0.2 GB above the weights
alone for each model.

The first decode in a fresh process includes loading the weights: 42.6 s for the
2B and 13.9 s for Nano on the 36 s clip. The 36 s clip crosses mlx-audio's 35 s
window. On the 120 s and 300 s clips, Nano's text differed from the 2B's by a
few characters. See [Cohere model selection](backends.md#choosing-the-2b-or-nano-model)
for deployment guidance.

### Nemotron decode timings

These historical measurements compare the former server workaround with
mlx-audio 0.6.10. Current versions use mlx-audio's own encoder routing.

Warm decode time for one utterance through the Nemotron backend, measured
in-process with synthetic English clips (mlx 0.32.5, mlx-audio 0.6.10, Apple
silicon).

| Clip | `generate()` | one-shot (50 ms to 60 s) |
|---|---|---|
| 2.2 s | 0.12 s | 0.06 s |
| 8.4 s | 0.45 s | 0.13 s |
| 36 s | 2.0 s | 0.41 s |

The one-shot text matches mlx-audio 0.4.4. Peak RSS is about 2.8 GB at 30 s
and 3.0 GB at 60 s on the one-shot path, against 2.2 GB for `generate()`. To
inspect which path a running server took, see
[Nemotron diagnostics](operations.md#nemotron-decode-path-and-memory). After an
mlx-audio bump, run the [live Nemotron check](testing.md#automated-checks) to
verify transcription on both sides of the current encoder threshold.
