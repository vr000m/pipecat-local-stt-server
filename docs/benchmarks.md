# Benchmarks

Use the runnable comparisons to measure your own setup. The recorded Cohere and
Nemotron results describe specific environments and clips.

- [Whisper versus Parakeet](#ab-benchmark-whisper-vs-parakeet) measures word
  error rate and commit-to-result latency across two live servers.
- [Moonshine latency](#moonshine-latency) measures paced commit-to-result
  latency on one live server and library flush time in-process.
- [Recorded decode timings](#recorded-decode-timings) cover warm in-process
  decode and memory for Cohere and Nemotron.

## A/B benchmark: Whisper vs Parakeet

Start live Whisper and Parakeet servers. [The benchmark script](../scripts/benchmark_asr_ab.py)
sends the same corpus to both endpoints without real-time pacing. It reports
per-utterance and aggregate word error rate (WER) and latency from commit to the
terminal transcription event. It checks that each endpoint answers and reports
the expected backend before benchmarking.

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

The corpus is a directory of same-stem `.wav` (16 kHz mono PCM16) and `.txt`
reference-transcript pairs. Use synthetic or consented recordings and keep the
corpus outside the repo. The script refuses corpora under `docs/benchmarks` and
`~/koda-data` unless `--allow-pii-corpus` is passed. The JSON report includes
per-utterance text, so keep it with the corpus.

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
mlx-audio bump, run the [live Nemotron check](testing.md#automated-checks) for
transcript and speed regressions on its test clip.
