# Resolve the dependency backlog and check ASR performance

**Status**: In progress
**Component**: Install & Packaging
**Branch**: `chore/dependency-refresh-39`
**Issue**: [#39](https://github.com/vr000m/pipecat-local-stt-server/issues/39)

Resolve the weekly report after Ruff PR #41 lands. Keep the Kyutai fork's
MLX and Hugging Face Hub constraints and the exact model and runtime pins.
The live scan after #41 identified twenty version changes across the shared
Python packages, MLX/MLX Metal, Torch/CUDA, and Kyutai's `sphn`.

1. Capture a baseline from #41 with the locked Apple Silicon environments.
2. Resolve each group separately, compare affected backends before proceeding,
   and isolate any repeatable latency or memory regression.
3. Recheck the final lock with both weekly scanners. Run the model smoke tests,
   full suite, and CI before closing the issue through the resulting PR.

Use matching Apple Silicon hardware, Python versions, model snapshots, and
PCM across environments. Keep per-clip samples beside the corpus. The
[benchmark guide](../benchmarks.md#dependency-update-regression-check)
documents the warm latency, peak process RSS, and first-transcript readouts.
CUDA packages are transitive dependencies. The performance comparison runs
the server's ASR backends on Apple Silicon.

## Performance evidence

The post-#41 baseline is `93edc20`. The checked candidate lock blob is
`001c64b25b39e236581c3126fa2fda77df810cdd`. The runs used an Apple M4 Max with 128 GiB and
CPython 3.12.7. The source was synthetic Samantha speech generated with
macOS `say`, converted to mono PCM16 at 16 kHz, then repeated and cut to
5, 15, and 61 s as applicable. Both environments ran the same PCM and
default checkpoint revisions, plus the pinned Cohere Nano checkpoint.
Moonshine used `medium-streaming@en` from `moonshine-voice==0.1.6`.

Each entry is the median and range of warm commit-to-completed times
in milliseconds. The initial pass used five samples per clip after a warm-up.
The Whisper and Nano rows below use the alternating confirmation runs
with ten and eighteen samples per environment, respectively. The
benchmark also recorded first-transcript time and peak process RSS.

| Backend and input | Baseline p50 [range] | Candidate p50 [range] |
| --- | ---: | ---: |
| Whisper, 5 s | 1261 [1151–1344] | 1355 [1267–1418] |
| Parakeet, 15 s | 512 [411–835] | 233 [212–1233] |
| Nemotron, 61 s | 5469 [5402–5761] | 5572 [4733–5677] |
| Cohere 2B, 61 s | 2007 [1819–2199] | 1545 [1480–1830] |
| Cohere Nano, 15 s | 267 [183–338] | 236 [177–363] |
| Moonshine, 15 s | 1949 [1453–2524] | 1482 [1459–1723] |
| Kyutai, 15 s | 7169 [7005–9991] | 5914 [5356–6214] |

The Python-only batch repeatedly slowed the 5 s Cohere 2B case. The MLX
0.33.0 pair reversed that in the final lock, from 167 to 127 ms against
the original baseline. The final first pass flagged short Whisper and
15 s Cohere Nano. Whisper stayed within the default gate on both the
repeated 5 s input and the complete 6.54 s source. The Nano retest ran
without the preceding Whisper workload, alternating the baseline, the
pre-Torch stack, Torch alone, kernels alone, and the final lock.
The flagged Nano slowdown did not reproduce in that isolated comparison.
No final peak RSS measurement exceeded the benchmark gate.

The dependency report found 20 resolvable updates after Ruff landed.
The final scratch resolve reported zero drift. Both exact pins
(`moonshine-voice==0.1.6` and `moshi_mlx==0.3.0`) were current.
The Kyutai fork retained mlx and mlx-metal 0.26.5, huggingface-hub 0.28.1,
NumPy 2.2.6, and sentencepiece 0.2.0.

## Local checks

The supervised smoke harness passed all 145 scenarios across echo, Whisper,
Parakeet, Nemotron, Cohere 2B, Cohere Nano, Moonshine, and Kyutai. The
harness used its default synthetic audio and cached model checkpoints.
The separate locked Kyutai environment passed its imports and all 233
tests in the hosted job's test selection. The lock check, exact-pin scan,
and Dependabot allow-list check passed.
